/*
 * VRAM eviction on allocation failure.
 *
 * When a video memory allocation fails in PMA, move other processes' video
 * memory objects to system memory so the allocation can be retried.
 *
 * Per victim: disable (preempt) every channel whose VA space maps it, copy it
 * to system memory with the copy engine, rewrite each GPU mapping at the same
 * VA to the system memory copy with the uncompressed PTE kind, invalidate the
 * TLBs, free the PMA pages, re-enable the channels.
 *
 * First version: only plain, unshared, GPU-only objects are moved (no CPU
 * mappings, no dups/exports, not registered with GSP, PMA-backed), victims stay
 * in system memory, and objects of the requesting process and of kernel clients
 * are never chosen.
 *
 * Caller must hold the RM API lock for writing and the device GPU lock.
 */

#include "core/core.h"
#include "core/locks.h"
#include "gpu/gpu.h"
#include "os/os.h"
#include "mem_mgr/video_mem.h"
#include "mem_mgr/memacct.h"
#include "mem_mgr/virtual_mem.h"
#include "mem_mgr/gpu_vaspace.h"
#include "gpu/mem_mgr/mem_mgr.h"
#include "gpu/mem_mgr/mem_desc.h"
#include "gpu/mem_mgr/heap.h"
#include "gpu/mem_mgr/virt_mem_allocator.h"
#include "gpu/mem_mgr/ce_utils.h"
#include "gpu/mem_sys/kern_mem_sys.h"
#include "gpu/bus/kern_bus.h"
#include "gpu/device/device.h"
#include "gpu/mmu/kern_gmmu.h"
#include "gpu/nvlink/kernel_nvlink.h"
#include "published/maxwell/gm107/dev_mmu.h"
#include "kernel/gpu/fifo/kernel_fifo.h"
#include "kernel/gpu/fifo/kernel_channel.h"
#include "rmapi/rs_utils.h"
#include "rmapi/client.h"
#include "rmapi/mapping_list.h"
#include "rmapi/rmapi.h"
#include "ctrl/ctrl2080/ctrl2080fifo.h"
#include "gpu/timer/objtmr.h"
#include "gpu/bus/third_party_p2p.h"
#include "os/workitem.h"
#include "gpu/mem_mgr/phys_mem_allocator/phys_mem_allocator.h"
#include "gpu/mem_mgr/channel_utils.h"
#include "class/cl0050.h"      // NV0050_ALLOCATION_PARAMETERS
#include "class/cl50a0.h"      // NV50_MEMORY_VIRTUAL
#include "class/cl00c2.h"      // NV01_MEMORY_LOCAL_PHYSICAL

#define VE_MAX_MAPS        64
#define VE_MAX_CANDIDATES  1024
#define VE_MAX_CHANNELS    NV2080_CTRL_FIFO_DISABLE_CHANNELS_MAX_ENTRIES
#define VE_MIB             (1024ULL * 1024ULL)

typedef struct
{
    VirtualMemory        *pVirtMem;
    CLI_DMA_MAPPING_INFO *pDmi;
    OBJVASPACE           *pVAS;
    NvU64                 rootOff;
} VE_MAP;

typedef struct
{
    Memory       *pMemory;
    MemoryCharge *pProtCharge;
    void         *pProtPool;      // referenced; valid after pProtCharge is released
    NvBool        bProtCharged;
    NvBool        bActive;
    NvU64   size;
    NvBool  bDeferredLow;
} VE_CAND;

typedef struct
{
    const char        *skipReason;
    VE_MAP             maps[VE_MAX_MAPS];
    MEMORY_DESCRIPTOR *oldSubs[VE_MAX_MAPS];
    GMMU_APERTURE      oldApertures[VE_MAX_MAPS];
    NvBool             oldNeedL2Inval[VE_MAX_MAPS];
    NvU32    numMaps;
    NvU64    pageSize;
    NvU64    tAllocNs;
    NvU64    tQuiesceNs;
    NvU64    tCopyNs;
    NvU64    tRemapNs;
    NvU32    srcRuns;
    NvU32    dstRuns;
    NvBool   bHugeSysmem;
    NvBool   bDecompressed;
    NvU32    oldKind;
    NvU64    tFlushNs;
    NvU64    tInvalNs;
    NvHandle hClients[VE_MAX_CHANNELS];
    NvHandle hChannels[VE_MAX_CHANNELS];
    NvU32    numChannels;
} VE_VICTIM;

#define VE_PROMOTE_PERIOD_NS     (500ULL * 1000ULL * 1000ULL)
#define VE_PROMOTE_COOLDOWN_NS   (5ULL * 1000ULL * 1000ULL * 1000ULL)
#define VE_ACTIVE_WINDOW_NS      (2ULL * 1000ULL * 1000ULL * 1000ULL)
#define VE_PROMOTE_RESERVE       (512ULL * VE_MIB)
#define VE_PROMOTE_BUDGET        (64ULL * VE_MIB)
#define VE_PROMOTE_FAST_NS       (100ULL * 1000ULL * 1000ULL)
#define VE_SEC_NS                (1000ULL * 1000ULL * 1000ULL)
#define VE_TRIM_START_PCT        40
#define VE_TRIM_TIGHT_PCT        10
#define VE_TRIM_PERIOD_NS        (90ULL * VE_SEC_NS)
#define VE_TRIM_TIGHT_PERIOD_NS  (5ULL * VE_SEC_NS)
#define VE_PROMOTE_MAX_OBJECTS   64
#define VE_MAX_TRACKED_CHANNELS  256
#define VE_MAX_TRACKED_PIDS      64
// Trim leaves a process alone this long after any of its memory was promoted
// back (VidMm's resume protection), so a process that wakes up periodically
// does not ping-pong between trim and promotion.
#define VE_TRIM_RESUME_PROTECT_NS (120ULL * VE_SEC_NS)

typedef struct
{
    KernelChannel *pKC;
    NvU32          pid;
    NvU32          gpPut;
    NvU64          lastActiveNs;
    NvU64          firstSeenNs;
    NvBool         bSeen;
} VE_CHAN_ACT;

typedef struct
{
    NvU32 pid;
    NvU64 bytes;
} VE_PID_EVICTED;

typedef struct
{
    NvU32 pid;
    NvU64 lastNs;
} VE_PID_RESUMED;

#define VE_QUAR_MAX        256
#define VE_NUM_WINDOWS     3   // 4 KiB, 64 KiB, 2 MiB pages
#define VE_QUAR_CAP_BYTES  (1024ULL * VE_MIB)
#define VE_QUAR_CANARY     0xA7A7A7A7u   // the CE memset repeats the low byte

// Video memory released by an eviction, held with a canary (vram_quarantine).
typedef struct
{
    MEMORY_DESCRIPTOR *pMd;
    Heap              *pHeap;
    NvHandle           hClient;
    NvHandle           hParent;
    NvU32              owner;
    NvU32              pid;
    NvU32              kind;
    NvU64              size;
    NvU64              tNs;
} VE_QUAR;

typedef struct
{
    TMR_EVENT     *pTmrEvent;
    NvBool         bTimerArmed;
    NvBool         bRootPoolCaptured;
    NvBool         bSuspended;
    NvBool         bFastTick;
    NvU64          lastTrimNs;
    volatile NvU32 trimPending;
    NvU64          lastBudgetNs;
    volatile NvU32 budgetPending;
    volatile NvU32 passPending;
    NvU64          evictedBytes;
    NvU64          lastEvictNs;
    NvU64          needFree;
    NvU32          numChans;
    VE_CHAN_ACT    chans[VE_MAX_TRACKED_CHANNELS];
    NvU32          numPids;
    VE_PID_EVICTED pids[VE_MAX_TRACKED_PIDS];
    VE_PID_RESUMED resumed[VE_MAX_TRACKED_PIDS];
    // Virtual-mode copy engine with FB aliases per compressible kind (vram_reclaim_compressed).
    CeUtils       *pCeUtilsV;
    NvU64          winVA[VE_NUM_WINDOWS];
    NvU64          dstWinVA[VE_NUM_WINDOWS];
    NvU64          winSize[VE_NUM_WINDOWS];
    NvHandle       hKindPhys;
    NvBool         bCeSetupDone;
    volatile NvU32 ceSetupPending;
    NvU32          numQuar;
    NvU64          quarBytes;
    NvU64          quarChecked;
    NvU64          quarHits;
    VE_QUAR        quar[VE_QUAR_MAX];
} VE_GPU_STATE;

static VE_GPU_STATE s_veState[NV_MAX_DEVICES];

static NvU64
_veNowNs(void)
{
    NvU64 t = 0;

    osGetPerformanceCounter(&t);
    return t;
}

//
// Promoted objects whose dmem charge was dropped at eviction. dmem charges the
// cgroup of the calling task, so the charge is re-taken from the owner's own
// context (its next poll on the device fd, see rm_vidmem_recharge_current).
// Modified under the API write lock; the pid array is also read lock-free as
// a hint by vidmemRechargePendingForCurrent.
//
#define VE_MAX_RECHARGE 512

typedef struct
{
    Memory *pMemory;
    NvU32   gpuId;
} VE_RECHARGE;

static VE_RECHARGE    s_veRecharge[VE_MAX_RECHARGE];
static volatile NvU32 s_veRechargePid[VE_MAX_RECHARGE];
static volatile NvU32 s_veNumRecharge;

static void
_veRechargeRemoveAt(NvU32 i)
{
    NvU32 last = s_veNumRecharge - 1;

    s_veRecharge[i]    = s_veRecharge[last];
    s_veRechargePid[i] = s_veRechargePid[last];
    s_veNumRecharge    = last;
}

static void
_veRechargeForget(Memory *pMemory)
{
    NvU32 i;

    for (i = 0; i < s_veNumRecharge; i++)
    {
        if (s_veRecharge[i].pMemory == pMemory)
        {
            _veRechargeRemoveAt(i);
            return;
        }
    }
}

static void
_veRechargeAdd(OBJGPU *pGpu, Memory *pMemory, NvU32 pid)
{
    static NvBool bWarned;

    if (s_veNumRecharge == VE_MAX_RECHARGE)
    {
        if (!bWarned)
        {
            bWarned = NV_TRUE;
            NV_PRINTF(LEVEL_ERROR, "vramevict: recharge table full, promoted memory stays uncharged\n");
        }
        return;
    }
    s_veRecharge[s_veNumRecharge].pMemory = pMemory;
    s_veRecharge[s_veNumRecharge].gpuId   = pGpu->gpuId;
    s_veRechargePid[s_veNumRecharge]      = pid;
    s_veNumRecharge++;
}

NvBool
vidmemRechargePendingForCurrent(void)
{
    NvU32 n = s_veNumRecharge;
    NvU32 pid;
    NvU32 i;

    if (n == 0)
        return NV_FALSE;
    pid = osGetCurrentProcess();
    for (i = 0; i < n && i < VE_MAX_RECHARGE; i++)
    {
        if (s_veRechargePid[i] == pid)
            return NV_TRUE;
    }
    return NV_FALSE;
}

// Called with the API write lock held, in the context of the owning process.
void
vidmemRechargeCurrent(void)
{
    NvU32 pid = osGetCurrentProcess();
    NvU32 charged = 0;
    NvU32 failed = 0;
    NvU64 bytes = 0;
    NvU32 i = 0;

    while (i < s_veNumRecharge)
    {
        Memory    *pMemory;
        RmClient  *pRmClient;
        NV_STATUS  status;

        if (s_veRechargePid[i] != pid)
        {
            i++;
            continue;
        }

        pMemory   = s_veRecharge[i].pMemory;
        pRmClient = dynamicCast(RES_GET_CLIENT(pMemory), RmClient);
        if (pRmClient != NULL && pMemory->pCharge == NULL &&
            memdescGetAddressSpace(pMemory->pMemDesc) == ADDR_FBMEM)
        {
            status = memacctTryCharge(pRmClient, s_veRecharge[i].gpuId, pMemory->Length, &pMemory->pCharge);
            if (status == NV_OK || status == NV_WARN_RESOURCE_ACCOUNTING_SOFT_LIMIT_EXCEEDED)
            {
                charged++;
                bytes += pMemory->Length;
            }
            else
            {
                failed++;
                pMemory->pCharge = NULL;
            }
        }
        _veRechargeRemoveAt(i);
    }

    if (charged != 0 || failed != 0)
        NV_PRINTF(LEVEL_ERROR, "vramevict: recharged %u object(s), %llu MiB to pid %u's cgroup (%u over limit, left uncharged)\n",
                  charged, bytes / VE_MIB, pid, failed);
}

void
vidmemEvictForgetMemory(Memory *pMemory)
{
    if (s_veNumRecharge != 0)
        _veRechargeForget(pMemory);
}

static void _veArmPromotion(OBJGPU *pGpu);
static NvBool _vePidActive(VE_GPU_STATE *pS, NvU32 pid, NvU64 now);
static void _veCompareCopies(OBJGPU *pGpu, Memory *pMemory, MEMORY_DESCRIPTOR *pVram, MEMORY_DESCRIPTOR *pSys, const char *what);

//
// Third-party P2P (CUDA RDMA / GPUDirect) registrations cache pMemory->pMemDesc
// without a reference (CliAddThirdPartyP2PVidmemInfo). Never move memory of a
// client that has any ThirdPartyP2P object.
//
//
// Protection of a victim whose client may have no charged object at all. With
// the OS (dmem) implementation active, missing charge information means the
// cgroup is unknown, not unprotected: treat it as min-protected. Seen on the
// host: Xwayland in KWin's (min-protected) service cgroup had uncharged objects
// and was trimmed.
//
//
// Same rule for a candidate whose charge was turned into a referenced pool
// before the pass started evicting. Evicting an object releases its charge,
// and other candidates of the same client may have borrowed that charge, so
// the pass must not dereference charges once it has evicted anything.
//
static MEMACCT_EVICT_PROT
_veProtectionPool(OBJGPU *pGpu, void *pReqPool, VE_CAND *pCand)
{
    if (memacctActiveImplementation() != CGROUP_IMPL_OS || (pCand->bProtCharged && pCand->pProtPool == NULL))
        return MEMACCT_EVICT_ALLOWED;
    if (pCand->pProtPool == NULL)
        return MEMACCT_EVICT_MIN;
    return memacctEvictProtectionPools(pGpu->gpuId, pReqPool, pCand->pProtPool);
}

static MEMACCT_EVICT_PROT
_veProtection(void *pReqPool, MemoryCharge *pCharge)
{
    if (pCharge == NULL && memacctActiveImplementation() == CGROUP_IMPL_OS)
        return MEMACCT_EVICT_MIN;
    return memacctEvictProtection(pReqPool, pCharge);
}

// First dmem charge found on any VideoMemory of the client, or NULL.
static MemoryCharge *
_veClientCharge(RsClient *pRsClient)
{
    RS_ITERATOR it = clientRefIter(pRsClient, NULL, classId(VideoMemory), RS_ITERATE_DESCENDANTS, NV_TRUE);

    while (clientRefIterNext(pRsClient, &it))
    {
        Memory *pMemory = dynamicCast(it.pResourceRef->pResource, Memory);

        if (pMemory != NULL && pMemory->pCharge != NULL)
            return pMemory->pCharge;
    }
    return NULL;
}

static NvBool
_veClientHasThirdPartyP2P(RsClient *pRsClient)
{
    RS_ITERATOR it = clientRefIter(pRsClient, NULL, classId(ThirdPartyP2P), RS_ITERATE_DESCENDANTS, NV_TRUE);

    return clientRefIterNext(pRsClient, &it);
}
static void _veNoteEvicted(OBJGPU *pGpu, Memory *pMemory, NvU32 ownerPid, NvU64 size);
static void _veMaybeQueueTrim(OBJGPU *pGpu, VE_GPU_STATE *pS, NvU64 now);
static void _veMaybeQueueBudget(OBJGPU *pGpu, VE_GPU_STATE *pS, NvU64 now);

//
// Per-process evicted byte counts. Updated under the API write lock (eviction,
// promotion, free). The promotion tick only reads it to decide whether a pass
// is worth queueing; a stale read just delays or wastes one pass.
// When the table is full the overflow is attributed to pid 0, which matches
// every active process.
//
static void
_vePidAdjust(VE_GPU_STATE *pS, NvU32 pid, NvU64 bytes, NvBool bAdd)
{
    NvU32 i;

    for (i = 0; i < pS->numPids; i++)
    {
        if (pS->pids[i].pid == pid)
            break;
    }
    if (i == pS->numPids)
    {
        if (!bAdd)
        {
            for (i = 0; i < pS->numPids && pS->pids[i].pid != 0; i++)
                ;
            if (i == pS->numPids)
                return;
        }
        else if (pS->numPids == VE_MAX_TRACKED_PIDS)
        {
            for (i = 0; i < pS->numPids && pS->pids[i].pid != 0; i++)
                ;
            if (i == pS->numPids)
            {
                i = pS->numPids - 1;
                pS->pids[i].pid = 0;
            }
        }
        else
        {
            pS->pids[i].pid   = pid;
            pS->pids[i].bytes = 0;
            pS->numPids++;
        }
    }

    if (bAdd)
        pS->pids[i].bytes += bytes;
    else
        pS->pids[i].bytes -= NV_MIN(pS->pids[i].bytes, bytes);

    if (pS->pids[i].bytes == 0)
        pS->pids[i] = pS->pids[--pS->numPids];
}

static NvBool
_veClientIsKernel(RsClient *pRsClient)
{
    RmClient *pRmClient = dynamicCast(pRsClient, RmClient);

    if (pRsClient->type == CLIENT_TYPE_KERNEL || pRmClient == NULL)
        return NV_TRUE;

    return rmclientGetCachedPrivilege(pRmClient) >= RS_PRIV_LEVEL_KERNEL;
}

enum
{
    VE_INEL_NOT_FB,
    VE_INEL_NOT_PMA,
    VE_INEL_DUP,
    VE_INEL_GSP,
    VE_INEL_KMAP,
    VE_INEL_CPUMAP,
    VE_INEL_DEPREF,
    VE_INEL_HEAP,
    VE_INEL_LOCAL,
    VE_INEL_BAR1,
    VE_INEL_HWRES,
    VE_INEL_MAPPABLE,
    VE_INEL_COMPRESSED,
    VE_INEL_COUNT
};

static const char *s_veInelNames[VE_INEL_COUNT] =
{
    "not-fb", "not-pma", "dup", "gsp", "kmap", "cpumap", "depref", "heap", "local", "bar1", "hwres", "mappable", "compressed"
};

//
// Compressed surfaces can only be read back as data through a mapping with
// their own kind; a physical copy-engine read returns the stored bytes. They
// are moved only with vram_reclaim_compressed set and an FB alias for their
// kind on the virtual-mode copy engine.
//
static NvBool
_veCanMoveKind(OBJGPU *pGpu, NvU32 kind, NvU32 pid)
{
    VE_GPU_STATE *pS = &s_veState[pGpu->gpuInstance];
    NvU32         onlyPid;

    if (!memmgrIsKind_HAL(GPU_GET_MEMORY_MANAGER(pGpu), FB_IS_KIND_COMPRESSIBLE, kind))
        return NV_TRUE;
    onlyPid = osVramReclaimCompressedPid();
    if (osVramReclaimCompressed() < (memmgrIsKind_HAL(GPU_GET_MEMORY_MANAGER(pGpu), FB_IS_KIND_Z, kind) ? 2 : 1))
        return NV_FALSE;
    return pS->pCeUtilsV != NULL && (onlyPid == 0 || onlyPid == pid);
}

// Returns VE_INEL_COUNT if pMemory may be evicted, else the first reason it may not.
static NvU32
_veIneligibleReason(OBJGPU *pGpu, Memory *pMemory)
{
    MEMORY_DESCRIPTOR *pMd  = pMemory->pMemDesc;
    RsResourceRef     *pRef = RES_GET_REF(pMemory);

    if (pMemory->pGpu != pGpu || pMd == NULL || memdescGetAddressSpace(pMd) != ADDR_FBMEM)
        return VE_INEL_NOT_FB;
    if (pMd->pPmaAllocInfo == NULL || pMd->pGpu != pGpu)
        return VE_INEL_NOT_PMA;
    if (pMd->DupCount != 1)
        return VE_INEL_DUP;
    if (pMemory->bRegisteredWithGsp || pMemory->bRpcAlloc)
        return VE_INEL_GSP;
    if (pMemory->KernelVAddr != NvP64_NULL || pMemory->pPmuMappingList != NULL)
        return VE_INEL_KMAP;
    if (listCount(&pRef->cpuMappings) != 0)
        return VE_INEL_CPUMAP;
    if (listCount(&pRef->depRefList) != 0)
        return VE_INEL_DEPREF;
    if (memdescGetCustomHeap(pMd) != MEMDESC_CUSTOM_HEAP_NONE)
        return VE_INEL_HEAP;
    if (memdescGetFlag(pMd, MEMDESC_FLAGS_ALLOC_AS_LOCALIZED))
        return VE_INEL_LOCAL;
    {
        RmClient *pOwner = dynamicCast(RES_GET_CLIENT(pMemory), RmClient);

        if (!_veCanMoveKind(pGpu, memdescGetPteKind(pMd), pOwner ? pOwner->ProcID : 0))
            return VE_INEL_COMPRESSED;
    }
    // vidmemConstruct takes one static BAR1 reference for default-kind memory; anything more is a BAR1 mapping.
    if (pMd->staticBar1MappingRefCount > 1 ||
        (pMd->staticBar1MappingRefCount == 1 &&
         !kbusShouldRefcountConstruct_HAL(pGpu, GPU_GET_KERNEL_BUS(pGpu), pMd)))
        return VE_INEL_BAR1;
    if (pMemory->pHwResource != NULL && pMemory->pHwResource->refCount > 1)
        return VE_INEL_HWRES;
    //
    // Host-visible memory may be CPU-mapped at any time; a sysmem-backed
    // object cannot be mapped through the device node (RmMapMemory takes the
    // sysmem path, nv-mmap on /dev/nvidiaN expects BAR ranges). Keep it in
    // VRAM until CPU mappings can follow the backing.
    //
    if (pMemory->bVeMappable)
        return VE_INEL_MAPPABLE;
    return VE_INEL_COUNT;
}

static NV_STATUS
_veCollectMaps(OBJGPU *pGpu, Memory *pMemory, VE_VICTIM *pV)
{
    RsResourceRef     *pMemRef = RES_GET_REF(pMemory);
    MEMORY_DESCRIPTOR *pOld    = pMemory->pMemDesc;
    VirtualMemory     *seen[VE_MAX_MAPS];
    NvU32              numSeen = 0;
    RsInterMapping    *pM;

    pV->numMaps  = 0;
    pV->pageSize = 0;

    for (pM = listHead(&pMemRef->interBackRefsMappable);
         pM != NULL;
         pM = listNext(&pMemRef->interBackRefsMappable, pM))
    {
        VirtualMemory *pVirtMem;
        OBJVASPACE    *pVAS  = NULL;
        PNODE          pNode = NULL;
        NvU32          i;

        if (pM->pMapperRef == NULL || pM->pMapperRef->pResource == NULL)
        {
            pV->skipReason = "mapping without mapper";
            return NV_ERR_NOT_SUPPORTED;
        }

        pVirtMem = dynamicCast(pM->pMapperRef->pResource, VirtualMemory);
        if (pVirtMem == NULL)
        {
            pV->skipReason = "mapped by non-VirtualMemory";
            return NV_ERR_NOT_SUPPORTED;
        }

        for (i = 0; i < numSeen; i++)
        {
            if (seen[i] == pVirtMem)
                break;
        }
        if (i < numSeen)
            continue;
        if (numSeen == VE_MAX_MAPS)
            return NV_ERR_NOT_SUPPORTED;
        seen[numSeen++] = pVirtMem;

        if (vaspaceGetByHandleOrDeviceDefault(pM->pMapperRef->pClient,
                                              RES_GET_HANDLE(staticCast(pVirtMem, Memory)->pDevice),
                                              pVirtMem->hVASpace, &pVAS) != NV_OK ||
            pVAS == NULL || dynamicCast(pVAS, OBJGVASPACE) == NULL)
        {
            pV->skipReason = "no GPU VA space";
            return NV_ERR_NOT_SUPPORTED;
        }

        btreeEnumStart(0, &pNode, pVirtMem->pDmaMappingList);
        while (pNode != NULL)
        {
            CLI_DMA_MAPPING_INFO *pDmi    = pNode->Data;
            NvU64                 rootOff = 0;

            if (pDmi != NULL && pDmi->pMemDesc != NULL &&
                memdescGetRootMemDesc(pDmi->pMemDesc, &rootOff) == pOld)
            {
                if (pV->numMaps == VE_MAX_MAPS)
                    return NV_ERR_NOT_SUPPORTED;
                if (pDmi->KernelVAddr != NULL || pDmi->bP2P ||
                    pDmi->pBar1P2PVirtMemDesc != NULL || pDmi->mapPageSize == 0)
                {
                    pV->skipReason = "kernel/P2P mapping";
                    return NV_ERR_NOT_SUPPORTED;
                }
                if (pDmi->pMemDesc->PteAdjust != 0 || (rootOff & (pDmi->mapPageSize - 1)) != 0)
                {
                    pV->skipReason = "unaligned mapping";
                    return NV_ERR_NOT_SUPPORTED;
                }
                if (pV->pageSize == 0)
                    pV->pageSize = pDmi->mapPageSize;
                else if (pV->pageSize != pDmi->mapPageSize)
                {
                    pV->skipReason = "mixed mapping page sizes";
                    return NV_ERR_NOT_SUPPORTED;
                }

                pV->maps[pV->numMaps].pVirtMem = pVirtMem;
                pV->maps[pV->numMaps].pDmi     = pDmi;
                pV->maps[pV->numMaps].pVAS     = pVAS;
                pV->maps[pV->numMaps].rootOff  = rootOff;
                pV->numMaps++;
            }
            btreeEnumNext(&pNode, pVirtMem->pDmaMappingList);
        }
    }

    if (pV->pageSize == 0)
        pV->pageSize = RM_PAGE_SIZE_64K;

    return NV_OK;
}

static NV_STATUS
_veCollectChannels(OBJGPU *pGpu, VE_VICTIM *pV)
{
    KernelFifo      *pKernelFifo = GPU_GET_KERNEL_FIFO(pGpu);
    CHANNEL_ITERATOR it;
    KernelChannel   *pKC = NULL;

    pV->numChannels = 0;
    kfifoGetChannelIterator(pGpu, pKernelFifo, &it, INVALID_RUNLIST_ID);
    while (kfifoGetNextKernelChannel(pGpu, pKernelFifo, &it, &pKC) == NV_OK)
    {
        NvU32 i;

        if (pKC == NULL)
            continue;
        for (i = 0; i < pV->numMaps; i++)
        {
            if (pKC->pVAS == pV->maps[i].pVAS)
                break;
        }
        if (i == pV->numMaps)
            continue;
        if (pKC->bGspOwned || pKC->bUvmOwned)
        {
            pV->skipReason = "GSP/UVM-owned channel";
            return NV_ERR_NOT_SUPPORTED;
        }
        if (_veClientIsKernel(RES_GET_CLIENT(pKC)))
        {
            pV->skipReason = "kernel-client channel";
            return NV_ERR_NOT_SUPPORTED;
        }
        if (pV->numChannels == VE_MAX_CHANNELS)
        {
            pV->skipReason = "too many channels";
            return NV_ERR_NOT_SUPPORTED;
        }

        pV->hClients[pV->numChannels]  = RES_GET_CLIENT_HANDLE(pKC);
        pV->hChannels[pV->numChannels] = RES_GET_HANDLE(pKC);
        pV->numChannels++;
    }

    return NV_OK;
}

static NV_STATUS
_veDisableChannelList(OBJGPU *pGpu, const NvHandle *hClients, const NvHandle *hChannels, NvU32 num, NvBool bDisable)
{
    RM_API                                   *pRmApi = GPU_GET_PHYSICAL_RMAPI(pGpu);
    NV2080_CTRL_FIFO_DISABLE_CHANNELS_PARAMS *pParams;
    NV_STATUS                                 status = NV_OK;
    NvU32                                     done;
    NvU32                                     i;

    if (num == 0)
        return NV_OK;

    pParams = portMemAllocNonPaged(sizeof(*pParams));
    if (pParams == NULL)
        return NV_ERR_NO_MEMORY;

    for (done = 0; done < num && status == NV_OK; done += pParams->numChannels)
    {
        portMemSet(pParams, 0, sizeof(*pParams));
        pParams->bDisable               = bDisable ? NV2080_CTRL_FIFO_DISABLE_CHANNEL_TRUE
                                                   : NV2080_CTRL_FIFO_DISABLE_CHANNEL_FALSE;
        pParams->numChannels            = NV_MIN(num - done, (NvU32)VE_MAX_CHANNELS);
        pParams->bOnlyDisableScheduling = NV_FALSE;
        pParams->bRewindGpPut           = NV_FALSE;
        pParams->pRunlistPreemptEvent   = NvP64_NULL;
        for (i = 0; i < pParams->numChannels; i++)
        {
            pParams->hClientList[i]  = hClients[done + i];
            pParams->hChannelList[i] = hChannels[done + i];
        }
        status = pRmApi->Control(pRmApi, pGpu->hInternalClient, pGpu->hInternalSubdevice,
                                 NV2080_CTRL_CMD_FIFO_DISABLE_CHANNELS, pParams, sizeof(*pParams));
    }
    portMemFree(pParams);
    return status;
}

//
// Channels stopped for the duration of an eviction request or a promotion
// batch. Each object only stops the channels that are not stopped yet, so a
// process whose objects move together is preempted once rather than once per
// object. The caller holds the API write lock (no channel can be freed) and
// the GPU lock from the first add until the release.
//
#define VE_MAX_QUIESCE (4 * VE_MAX_CHANNELS)

typedef struct
{
    NvHandle hClients[VE_MAX_QUIESCE];
    NvHandle hChannels[VE_MAX_QUIESCE];
    NvU32    num;
    NvU32    numRpcs;
    NvU64    tNs;
    NvBool   bL2Dirty;      // GPU L2 may hold dirty sysmem lines written by not-yet-flushed channels
} VE_QUIESCE;

static NV_STATUS
_veQuiesceAdd(OBJGPU *pGpu, VE_QUIESCE *pQ, VE_VICTIM *pV)
{
    NvU32     first = pQ->num;
    NvU64     t0;
    NV_STATUS status;
    NvU32     i;
    NvU32     j;

    for (i = 0; i < pV->numChannels; i++)
    {
        for (j = 0; j < pQ->num; j++)
        {
            if (pQ->hClients[j] == pV->hClients[i] && pQ->hChannels[j] == pV->hChannels[i])
                break;
        }
        if (j < pQ->num)
            continue;
        if (pQ->num == VE_MAX_QUIESCE)
        {
            pQ->num = first;
            pV->skipReason = "quiesce set full";
            return NV_ERR_INSUFFICIENT_RESOURCES;
        }
        pQ->hClients[pQ->num]  = pV->hClients[i];
        pQ->hChannels[pQ->num] = pV->hChannels[i];
        pQ->num++;
    }
    if (pQ->num == first)
        return NV_OK;

    pQ->bL2Dirty = NV_TRUE;
    t0 = _veNowNs();
    status = _veDisableChannelList(pGpu, &pQ->hClients[first], &pQ->hChannels[first], pQ->num - first, NV_TRUE);
    pQ->tNs += _veNowNs() - t0;
    pQ->numRpcs++;
    if (status != NV_OK)
    {
        NV_PRINTF(LEVEL_ERROR, "vramevict: disabling %u channel(s) failed: 0x%x\n", pQ->num - first, status);
        (void)_veDisableChannelList(pGpu, &pQ->hClients[first], &pQ->hChannels[first], pQ->num - first, NV_FALSE);
        pQ->num = first;
    }
    return status;
}

static void
_veQuiesceRelease(OBJGPU *pGpu, VE_QUIESCE *pQ)
{
    NV_STATUS status = _veDisableChannelList(pGpu, pQ->hClients, pQ->hChannels, pQ->num, NV_FALSE);

    if (status != NV_OK)
        NV_PRINTF(LEVEL_ERROR, "vramevict: re-enabling %u channel(s) failed: 0x%x\n", pQ->num, status);
    pQ->num = 0;
}

//
// Write the PTEs of an existing mapping so they point at pSub (a sub-memdesc of
// either the system memory copy or the original VRAM), keeping the VA, page
// size and access flags. Does not touch the mapping record.
//
static NV_STATUS
_veWritePtes(OBJGPU *pGpu, VE_MAP *pMap, MEMORY_DESCRIPTOR *pSub,
             GMMU_APERTURE *pAperture, NvBool *pbVolatile)
{
    MemoryManager        *pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    VirtMemAllocator     *pDma           = GPU_GET_DMA(pGpu);
    CLI_DMA_MAPPING_INFO *pDmi           = pMap->pDmi;
    NvU32                 flags          = pDmi->Flags;
    NvU64                 pageSize       = pDmi->mapPageSize;
    NvBool                bSysmem        = memdescGetAddressSpace(pSub) == ADDR_SYSMEM;
    NvU32                 readOnly       = 0;
    NvU32                 shaderFlags    = 0;
    NvBool                bWriteOnly;
    NvBool                bVolatile;
    GMMU_APERTURE         aperture;
    COMPR_INFO            comprInfo;
    NvU32                 kind;
    DMA_PAGE_ARRAY        pageArray;
    NvU64                 vaLo;
    NvU64                 vaHi;
    NV_STATUS             status;

    status = memmgrGetKindComprFromMemDesc(pMemoryManager, pSub, 0, &kind, &comprInfo);
    if (status != NV_OK)
        return status;

    if (bSysmem)
    {
        NvBool bCpuSnoop;

        switch (memdescGetCpuCacheSnoop(pSub))
        {
            case MEMDESC_CACHE_SNOOP_ENABLE:
                bCpuSnoop = NV_TRUE;
                break;
            case MEMDESC_CACHE_SNOOP_DISABLE:
                bCpuSnoop = NV_FALSE;
                break;
            default:
                bCpuSnoop = FLD_TEST_DRF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE, flags);
                break;
        }
        aperture = bCpuSnoop ? GMMU_APERTURE_SYS_COH : GMMU_APERTURE_SYS_NONCOH;
    }
    else
    {
        aperture = GMMU_APERTURE_VIDEO;
    }

    bVolatile = dmaIsDefaultGpuUncached_HAL(pDma, pSub, aperture, NV_FALSE);
    switch (DRF_VAL(OS46, _FLAGS, _GPU_CACHEABLE, flags))
    {
        case NVOS46_FLAGS_GPU_CACHEABLE_NO:
            bVolatile = NV_TRUE;
            break;
        case NVOS46_FLAGS_GPU_CACHEABLE_YES:
            bVolatile = NV_FALSE;
            break;
        default:
            break;
    }

    if (DRF_VAL(OS46, _FLAGS, _ACCESS, flags) == NVOS46_FLAGS_ACCESS_READ_ONLY)
        readOnly = DMA_UPDATE_VASPACE_FLAGS_READ_ONLY;
    bWriteOnly = (DRF_VAL(OS46, _FLAGS, _ACCESS, flags) == NVOS46_FLAGS_ACCESS_WRITE_ONLY);
    switch (DRF_VAL(OS46, _FLAGS, _SHADER_ACCESS, flags))
    {
        case NVOS46_FLAGS_SHADER_ACCESS_READ_WRITE:
            shaderFlags = 0;
            break;
        case NVOS46_FLAGS_SHADER_ACCESS_READ_ONLY:
            shaderFlags = DMA_UPDATE_VASPACE_FLAGS_SHADER_READ_ONLY;
            break;
        case NVOS46_FLAGS_SHADER_ACCESS_WRITE_ONLY:
            shaderFlags = DMA_UPDATE_VASPACE_FLAGS_SHADER_WRITE_ONLY;
            break;
        default:
            if (readOnly)
                shaderFlags |= DMA_UPDATE_VASPACE_FLAGS_SHADER_READ_ONLY;
            if (bWriteOnly)
                shaderFlags |= DMA_UPDATE_VASPACE_FLAGS_SHADER_WRITE_ONLY;
            break;
    }

    dmaPageArrayInitWithFlags(&pageArray, memdescGetPteArray(pSub, AT_GPU),
                              memdescGetContiguity(pSub, AT_GPU) ? 1 : pSub->PageCount, 0, 0);
    pageArray.PteAdjust = pSub->PteAdjust;

    vaLo = NV_ALIGN_DOWN64(pDmi->DmaOffset, pageSize);
    vaHi = vaLo + NV_ALIGN_UP64((pDmi->DmaOffset - vaLo) + memdescGetSize(pSub), pageSize) - 1;

    status = dmaUpdateVASpace_HAL(pGpu, pDma, pMap->pVAS, pSub, NULL, vaLo, vaHi,
                                  DMA_UPDATE_VASPACE_FLAGS_UPDATE_ALL |
                                  DMA_UPDATE_VASPACE_FLAGS_ALLOW_REMAP |
                                  readOnly | shaderFlags,
                                  &pageArray, &comprInfo, 0, NV_MMU_PTE_VALID_TRUE,
                                  aperture, bVolatile, BUS_INVALID_PEER,
                                  NVLINK_INVALID_FABRIC_ADDR, DMA_DEFER_TLB_INVALIDATE,
                                  NV_FALSE, pageSize);
    if (status == NV_OK)
    {
        *pAperture  = aperture;
        *pbVolatile = bVolatile;
    }
    return status;
}

static void
_veSetMappingRecord(OBJGPU *pGpu, VE_MAP *pMap, MEMORY_DESCRIPTOR *pSub,
                    GMMU_APERTURE aperture, NvBool bVolatile)
{
    KernelMemorySystem *pKms = GPU_GET_KERNEL_MEMORY_SYSTEM(pGpu);

    pMap->pDmi->pMemDesc                 = pSub;
    pMap->pDmi->aperture                 = aperture;
    pMap->pDmi->bNeedL2InvalidateAtUnmap = kmemsysNeedInvalidateGpuCacheOnUnmap(pGpu, pKms, bVolatile, aperture);
}

//
// Point one mapping at the system memory copy. On success the mapping record
// owns the new sub-memdesc and *ppOldSub returns the previous one (still
// valid, still referencing the original VRAM) for the caller to free or to
// restore on rollback.
//
static NV_STATUS
_veRemapOne(OBJGPU *pGpu, VE_MAP *pMap, MEMORY_DESCRIPTOR *pNew,
            MEMORY_DESCRIPTOR **ppOldSub, GMMU_APERTURE *pOldAperture, NvBool *pbOldNeedL2Inval)
{
    MemoryManager     *pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    MEMORY_DESCRIPTOR *pOldSub        = pMap->pDmi->pMemDesc;
    MEMORY_DESCRIPTOR *pSub           = NULL;
    GMMU_APERTURE      aperture;
    NvBool             bVolatile;
    NV_STATUS          status;

    status = memdescCreateSubMem(&pSub, pNew, pGpu, pMap->rootOff, memdescGetSize(pOldSub));
    if (status != NV_OK)
        return status;

    memdescSetPteKind(pSub, memmgrGetUncompressedKind_HAL(pGpu, pMemoryManager,
                                                          memdescGetPteKind(pOldSub), NV_FALSE));
    memdescSetPageSize(pSub, AT_GPU, pMap->pDmi->mapPageSize);

    status = _veWritePtes(pGpu, pMap, pSub, &aperture, &bVolatile);
    if (status != NV_OK)
    {
        memdescFree(pSub);
        memdescDestroy(pSub);
        return status;
    }

    *ppOldSub         = pOldSub;
    *pOldAperture     = pMap->pDmi->aperture;
    *pbOldNeedL2Inval = pMap->pDmi->bNeedL2InvalidateAtUnmap;
    _veSetMappingRecord(pGpu, pMap, pSub, aperture, bVolatile);
    return NV_OK;
}

//
// Undo _veRemapOne: write the PTEs back to the original VRAM sub-memdesc and
// restore the mapping record, then free the system memory sub-memdesc.
//
//
// Returns NV_FALSE if the PTEs could not be written back: the mapping then
// still points at the new backing, which the caller must not free.
//
static NvBool
_veRestoreOne(OBJGPU *pGpu, VE_MAP *pMap, MEMORY_DESCRIPTOR *pOldSub,
              GMMU_APERTURE oldAperture, NvBool bOldNeedL2Inval)
{
    MEMORY_DESCRIPTOR *pNewSub = pMap->pDmi->pMemDesc;
    GMMU_APERTURE      aperture;
    NvBool             bVolatile;

    if (_veWritePtes(pGpu, pMap, pOldSub, &aperture, &bVolatile) != NV_OK)
    {
        NV_PRINTF(LEVEL_ERROR, "vramevict: rollback of mapping at 0x%llx failed; mapping stays on the new backing, which is leaked\n",
                  pMap->pDmi->DmaOffset);
        memdescFree(pOldSub);
        memdescDestroy(pOldSub);
        return NV_FALSE;
    }

    pMap->pDmi->pMemDesc                 = pOldSub;
    pMap->pDmi->aperture                 = oldAperture;
    pMap->pDmi->bNeedL2InvalidateAtUnmap = bOldNeedL2Inval;
    memdescFree(pNewSub);
    memdescDestroy(pNewSub);
    return NV_TRUE;
}

static NvU32
_veCountRuns(MEMORY_DESCRIPTOR *pMd)
{
    NvU64 size = memdescGetSize(pMd);
    NvU64 prev;
    NvU64 off;
    NvU32 runs = 1;

    if (memdescGetContiguity(pMd, AT_GPU))
        return 1;
    prev = memdescGetPtePhysAddr(pMd, AT_GPU, 0);
    for (off = RM_PAGE_SIZE; off < size; off += RM_PAGE_SIZE)
    {
        NvU64 cur = memdescGetPtePhysAddr(pMd, AT_GPU, off);

        if (cur != prev + RM_PAGE_SIZE)
            runs++;
        prev = cur;
    }
    return runs;
}

static void
_veInvalidateTlbs(OBJGPU *pGpu, VE_VICTIM *pV, NvU32 numMaps)
{
    NvU32 i;
    NvU32 j;

    kbusFlush_HAL(pGpu, GPU_GET_KERNEL_BUS(pGpu), BUS_FLUSH_VIDEO_MEMORY | BUS_FLUSH_SYSTEM_MEMORY);
    for (i = 0; i < numMaps; i++)
    {
        for (j = 0; j < i; j++)
        {
            if (pV->maps[j].pVAS == pV->maps[i].pVAS)
                break;
        }
        if (j == i)
            gvaspaceInvalidateTlb(dynamicCast(pV->maps[i].pVAS, OBJGVASPACE), pGpu, PTE_DOWNGRADE);
    }
}

static void
_veReleaseHwResources(OBJGPU *pGpu, Memory *pMemory, MEMORY_DESCRIPTOR *pOld)
{
    MemoryManager        *pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    FB_ALLOC_INFO        *pFbAllocInfo;
    FB_ALLOC_PAGE_FORMAT *pPageFormat;

    if (pMemory->pHwResource == NULL)
        return;

    pFbAllocInfo = portMemAllocNonPaged(sizeof(*pFbAllocInfo));
    pPageFormat  = portMemAllocNonPaged(sizeof(*pPageFormat));
    if (pFbAllocInfo != NULL && pPageFormat != NULL)
    {
        portMemSet(pFbAllocInfo, 0, sizeof(*pFbAllocInfo));
        portMemSet(pPageFormat, 0, sizeof(*pPageFormat));
        pFbAllocInfo->pageFormat        = pPageFormat;
        pFbAllocInfo->pageFormat->type  = pMemory->Type;
        pFbAllocInfo->pageFormat->attr  = pMemory->Attr;
        pFbAllocInfo->pageFormat->attr2 = pMemory->Attr2;
        pFbAllocInfo->hwResId           = memdescGetHwResId(pOld);
        pFbAllocInfo->size              = pMemory->Length;
        pFbAllocInfo->format            = memdescGetPteKind(pOld);
        pFbAllocInfo->hClient           = RES_GET_CLIENT_HANDLE(pMemory);
        pFbAllocInfo->hDevice           = RES_GET_HANDLE(pMemory->pDevice);
        NV_ASSERT_OK(memmgrFreeHwResources(pGpu, pMemoryManager, pFbAllocInfo));
    }
    portMemFree(pPageFormat);
    portMemFree(pFbAllocInfo);

    portMemFree(pMemory->pHwResource);
    pMemory->pHwResource = NULL;
}

//
// Allocate the system memory copy of pOld. The allocation page size only sets
// the physical contiguity of the chunks (and so the number of CE launches);
// the mappings keep their own PTE size (set on each sub-memdesc in remap).
//
static NV_STATUS
_veAllocSysmem(OBJGPU *pGpu, MEMORY_DESCRIPTOR *pOld, NvU64 size, RM_ATTR_PAGE_SIZE pageAttr,
               MEMORY_DESCRIPTOR **ppNew)
{
    MemoryManager     *pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    MEMORY_DESCRIPTOR *pNew = NULL;
    NV_STATUS          status;

    status = memdescCreate(&pNew, pGpu, size, 0, NV_FALSE, ADDR_SYSMEM, NV_MEMORY_CACHED, MEMDESC_FLAGS_NONE);
    if (status != NV_OK)
        return status;
    status = memmgrSetMemDescPageSize_HAL(pGpu, pMemoryManager, pNew, AT_GPU, pageAttr);
    if (status != NV_OK)
    {
        memdescDestroy(pNew);
        return status;
    }
    memdescSetGpuCacheAttrib(pNew, memdescGetGpuCacheAttrib(pOld));
    // The copy is CPU write-back memory: GPU access must snoop (SYS_COH), or a
    // line the CPU pulled in speculatively can go stale under GPU writes and be
    // read back by the (snooping) promotion copy.
    memdescSetCpuCacheSnoop(pNew, MEMDESC_CACHE_SNOOP_ENABLE);
    memdescSetPteKind(pNew, memmgrGetUncompressedKind_HAL(pGpu, pMemoryManager, memdescGetPteKind(pOld), NV_FALSE));
    memdescSetHwResId(pNew, 0);
    memdescSetFlag(pNew, MEMDESC_FLAGS_DEVICE_READ_ONLY, memdescGetFlag(pOld, MEMDESC_FLAGS_DEVICE_READ_ONLY));
    memdescSetFlag(pNew, MEMDESC_FLAGS_USER_READ_ONLY, memdescGetFlag(pOld, MEMDESC_FLAGS_USER_READ_ONLY));
    memdescSetFlag(pNew, MEMDESC_FLAGS_ENCRYPTED, memdescGetFlag(pOld, MEMDESC_FLAGS_ENCRYPTED));
    memdescTagAlloc(status, NV_FB_ALLOC_RM_INTERNAL_OWNER_UNNAMED_TAG_176, pNew);
    if (status != NV_OK)
    {
        memdescDestroy(pNew);
        return status;
    }
    *ppNew = pNew;
    return NV_OK;
}

//
// Free the video memory an eviction moved away from, or, with vram_quarantine
// set, fill it with a canary and hold it so _veQuarantineProcess can report
// any write that still reaches it. Called with the owner's channels stopped.
//
static NvU64
_veFirstVa(VE_VICTIM *pV)
{
    return (pV->numMaps != 0 && pV->maps[0].pDmi != NULL) ? pV->maps[0].pDmi->DmaOffset : 0;
}

static void
_veReleaseOld(OBJGPU *pGpu, Memory *pMemory, MEMORY_DESCRIPTOR *pOld)
{
    MemoryManager *pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    VE_GPU_STATE  *pS   = &s_veState[pGpu->gpuInstance];
    NvU64          size = memdescGetSize(pOld);

    if (osVramQuarantineSecs() != 0 && pS->numQuar < VE_QUAR_MAX &&
        pS->quarBytes + size <= VE_QUAR_CAP_BYTES && size <= 0xFFFFFFFFULL)
    {
        TRANSFER_SURFACE surf = {0};
        NvU32            kind = memdescGetPteKind(pOld);

        // The pages are ours now: use the uncompressed kind so the copy engine fills them.
        memdescSetPteKind(pOld, memmgrGetUncompressedKind_HAL(pGpu, pMemoryManager, kind, NV_FALSE));
        surf.pMemDesc = pOld;
        if (memmgrMemSet(pMemoryManager, &surf, VE_QUAR_CANARY, (NvU32)size, TRANSFER_FLAGS_PREFER_CE) == NV_OK)
        {
            RmClient *pOwner = dynamicCast(RES_GET_CLIENT(pMemory), RmClient);
            VE_QUAR  *pQr    = &pS->quar[pS->numQuar++];

            pQr->pMd     = pOld;
            pQr->pHeap   = pOld->pHeap;
            pQr->hClient = RES_GET_CLIENT_HANDLE(pMemory);
            pQr->hParent = RES_GET_PARENT_HANDLE(pMemory);
            pQr->owner   = pMemory->HeapOwner;
            pQr->pid     = (pOwner != NULL) ? pOwner->ProcID : 0;
            pQr->kind    = kind;
            pQr->size    = size;
            pQr->tNs     = _veNowNs();
            pS->quarBytes += size;
            return;
        }
    }

    NV_ASSERT_OK(memmgrFree(pGpu, pMemoryManager, pOld->pHeap,
                            RES_GET_CLIENT_HANDLE(pMemory), RES_GET_PARENT_HANDLE(pMemory),
                            0, pMemory->HeapOwner, pOld));
}

static void
_veQuarantineCheck(OBJGPU *pGpu, VE_GPU_STATE *pS, VE_QUAR *pQr, NvU64 now)
{
    MemoryManager *pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    const NvU64    chunk = 64 * 1024;
    NvU64          step  = (pQr->size > 4 * VE_MIB) ? VE_MIB : chunk;
    NvU32         *pBuf  = portMemAllocNonPaged(chunk);
    NvU64          off;
    NvU64          bad = 0;
    NvU64          firstOff = 0;
    NvU32          first[4] = {0};

    if (pBuf == NULL)
        return;
    pS->quarChecked++;
    for (off = 0; off < pQr->size; off += step)
    {
        TRANSFER_SURFACE surf = {0};
        NvU64            len  = NV_MIN(chunk, pQr->size - off);
        NvU64            k;

        surf.pMemDesc = pQr->pMd;
        surf.offset   = off;
        if (memmgrMemRead(pMemoryManager, &surf, pBuf, len, TRANSFER_FLAGS_NONE) != NV_OK)
        {
            NV_PRINTF(LEVEL_ERROR, "vramevict: quarantine: read of %llu KiB of pid %u failed\n", pQr->size >> 10, pQr->pid);
            break;
        }
        for (k = 0; k < len / 4; k++)
        {
            if (pBuf[k] == VE_QUAR_CANARY)
                continue;
            if (bad == 0)
            {
                NvU32 w;

                firstOff = off + k * 4;
                for (w = 0; w < 4 && k + w < len / 4; w++)
                    first[w] = pBuf[k + w];
            }
            bad++;
        }
    }
    if (bad != 0)
    {
        pS->quarHits++;
        NV_PRINTF(LEVEL_ERROR,
                  "vramevict: QUARANTINE HIT: video memory moved away from pid %u (%llu KiB, kind 0x%x) was written after release: "
                  "%llu sampled words changed, first at +0x%llx (fb 0x%llx) = %08x %08x %08x %08x, %llu ms after release\n",
                  pQr->pid, pQr->size >> 10, pQr->kind, bad, firstOff,
                  memdescGetPhysAddr(pQr->pMd, AT_GPU, firstOff),
                  first[0], first[1], first[2], first[3], (now - pQr->tNs) / 1000000ULL);
    }
    portMemFree(pBuf);
}

//
// Check and free quarantined video memory older than the hold time (all of it
// with bAll). bCheck is false where the copy engine may not be usable.
//
static void
_veQuarantineProcess(OBJGPU *pGpu, VE_GPU_STATE *pS, NvU64 now, NvBool bAll, NvBool bCheck)
{
    MemoryManager *pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    NvU64          hold = (NvU64)osVramQuarantineSecs() * VE_SEC_NS;
    NvU32          done = 0;
    NvU32          i    = 0;

    while (i < pS->numQuar)
    {
        VE_QUAR *pQr = &pS->quar[i];

        if (!bAll && hold != 0 && now - pQr->tNs < hold)
        {
            i++;
            continue;
        }
        if (!bAll && done == 4)
            break;
        if (bCheck)
            _veQuarantineCheck(pGpu, pS, pQr, now);
        NV_ASSERT_OK(memmgrFree(pGpu, pMemoryManager, pQr->pHeap, pQr->hClient, pQr->hParent,
                                0, pQr->owner, pQr->pMd));
        pS->quarBytes -= NV_MIN(pS->quarBytes, pQr->size);
        pS->quar[i] = pS->quar[--pS->numQuar];
        done++;
        if (pS->quarChecked != 0 && (pS->quarChecked % 256) == 0 && bCheck)
            NV_PRINTF(LEVEL_ERROR, "vramevict: quarantine: %llu object(s) checked, %llu hit(s)\n",
                      pS->quarChecked, pS->quarHits);
    }
}

static const NvU64 s_veWinPageSize[VE_NUM_WINDOWS] = { RM_PAGE_SIZE, RM_PAGE_SIZE_64K, RM_PAGE_SIZE_HUGE };
static const NvU64 s_veWinSize[VE_NUM_WINDOWS]     = { 64ULL * VE_MIB, 1024ULL * VE_MIB, 1024ULL * VE_MIB };

//
// Copy a compressed surface to system memory with the virtual-mode copy
// engine, reading it through a mapping that mirrors its owner's: the window
// for the owner's page size is rewritten with the surface's own pages, kind
// and compression info, piece by piece, and copied linearly from.
//
// Depth/stencil kinds arrange the bytes of a GOB differently from what a
// kind-less write stores, so for those the system memory copy is written
// through a second window that mirrors the mapping the owner gets of it
// (uncompressed depth/stencil kind, same page size).
//
static NV_STATUS
_veMirrorCopy(OBJGPU *pGpu, VE_GPU_STATE *pS, MEMORY_DESCRIPTOR *pOld, MEMORY_DESCRIPTOR *pNew, NvU64 pageSize)
{
    MemoryManager    *pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    VirtMemAllocator *pDma           = GPU_GET_DMA(pGpu);
    OBJVASPACE       *pVAS;
    NvU64             size = memdescGetSize(pOld);
    NvU64             winVA = 0;
    NvU64             dstWinVA = 0;
    NvU64             winSize = 0;
    NvU64             off;
    NvU32             w;
    NvBool            bZ = memmgrIsKind_HAL(pMemoryManager, FB_IS_KIND_Z, memdescGetPteKind(pOld));
    NV_STATUS         status = NV_OK;

    if (pS->pCeUtilsV == NULL || pS->pCeUtilsV->pChannel == NULL)
        return NV_ERR_NOT_READY;
    pVAS = pS->pCeUtilsV->pChannel->pVAS;
    for (w = 0; w < VE_NUM_WINDOWS; w++)
    {
        if (s_veWinPageSize[w] == pageSize)
        {
            winVA    = pS->winVA[w];
            dstWinVA = pS->dstWinVA[w];
            winSize  = pS->winSize[w];
        }
    }
    if (winVA == 0 || pVAS == NULL || (size % pageSize) != 0 || (bZ && dstWinVA == 0))
        return NV_ERR_NOT_SUPPORTED;

    for (off = 0; off < size && status == NV_OK; off += winSize)
    {
        NvU64                  len  = NV_MIN(winSize, size - off);
        MEMORY_DESCRIPTOR     *pSub = NULL;
        MEMORY_DESCRIPTOR     *pDstSub = NULL;
        COMPR_INFO             comprInfo;
        NvU32                  kind;
        DMA_PAGE_ARRAY         pageArray;
        CEUTILS_MEMCOPY_PARAMS copy = {0};

        status = memdescCreateSubMem(&pSub, pOld, pGpu, off, len);
        if (status != NV_OK)
            break;
        status = memmgrGetKindComprFromMemDesc(pMemoryManager, pSub, 0, &kind, &comprInfo);
        if (status == NV_OK)
        {
            dmaPageArrayInitWithFlags(&pageArray, memdescGetPteArray(pSub, AT_GPU),
                                      memdescGetContiguity(pSub, AT_GPU) ? 1 : pSub->PageCount, 0, 0);
            pageArray.PteAdjust = pSub->PteAdjust;
            status = dmaUpdateVASpace_HAL(pGpu, pDma, pVAS, pSub, NULL, winVA, winVA + len - 1,
                                          DMA_UPDATE_VASPACE_FLAGS_UPDATE_ALL |
                                          DMA_UPDATE_VASPACE_FLAGS_ALLOW_REMAP,
                                          &pageArray, &comprInfo, 0, NV_MMU_PTE_VALID_TRUE,
                                          GMMU_APERTURE_VIDEO, NV_FALSE, BUS_INVALID_PEER,
                                          NVLINK_INVALID_FABRIC_ADDR, DMA_DEFER_TLB_INVALIDATE,
                                          NV_FALSE, pageSize);
        }
        if (status == NV_OK && bZ)
        {
            GMMU_APERTURE aperture;

            status = memdescCreateSubMem(&pDstSub, pNew, pGpu, off, len);
            if (status == NV_OK)
            {
                memdescSetPteKind(pDstSub, memmgrGetUncompressedKind_HAL(pGpu, pMemoryManager,
                                                                         memdescGetPteKind(pOld), NV_FALSE));
                memdescSetPageSize(pDstSub, AT_GPU, pageSize);
                status = memmgrGetKindComprFromMemDesc(pMemoryManager, pDstSub, 0, &kind, &comprInfo);
            }
            if (status == NV_OK)
            {
                aperture = (memdescGetCpuCacheSnoop(pDstSub) == MEMDESC_CACHE_SNOOP_DISABLE) ?
                           GMMU_APERTURE_SYS_NONCOH : GMMU_APERTURE_SYS_COH;
                dmaPageArrayInitWithFlags(&pageArray, memdescGetPteArray(pDstSub, AT_GPU),
                                          memdescGetContiguity(pDstSub, AT_GPU) ? 1 : pDstSub->PageCount, 0, 0);
                pageArray.PteAdjust = pDstSub->PteAdjust;
                status = dmaUpdateVASpace_HAL(pGpu, pDma, pVAS, pDstSub, NULL, dstWinVA, dstWinVA + len - 1,
                                              DMA_UPDATE_VASPACE_FLAGS_UPDATE_ALL |
                                              DMA_UPDATE_VASPACE_FLAGS_ALLOW_REMAP,
                                              &pageArray, &comprInfo, 0, NV_MMU_PTE_VALID_TRUE,
                                              aperture,
                                              dmaIsDefaultGpuUncached_HAL(pDma, pDstSub, aperture, NV_FALSE),
                                              BUS_INVALID_PEER, NVLINK_INVALID_FABRIC_ADDR,
                                              DMA_DEFER_TLB_INVALIDATE, NV_FALSE, pageSize);
            }
        }
        if (status == NV_OK)
        {
            gvaspaceInvalidateTlb(dynamicCast(pVAS, OBJGVASPACE), pGpu, PTE_DOWNGRADE);
            copy.pSrcMemDesc  = pSub;
            copy.pDstMemDesc  = (pDstSub != NULL) ? pDstSub : pNew;
            copy.dstOffset    = (pDstSub != NULL) ? 0 : off;
            copy.length       = len;
            copy.flags        = NV0050_CTRL_MEMCOPY_FLAGS_DEFAULT;
            copy.srcVirtualVA = winVA;
            copy.dstVirtualVA = (pDstSub != NULL) ? dstWinVA : 0;
            status = ceutilsMemcopy(pS->pCeUtilsV, &copy);
        }
        if (pDstSub != NULL)
            memdescDestroy(pDstSub);
        memdescDestroy(pSub);
    }
    return status;
}

//
// Work item (API lock held, GPU lock not held): create the virtual-mode copy
// engine and map the FB once more for every compressible kind, so evictions
// can read compressed surfaces through their own kind. Mirrors how CeUtils
// builds its own (scrubber-kind) FB alias: the virtual range is allocated
// without the GPU lock, the physical alias and the mapping with it.
//
static void
_veCeSetup(NvU32 gpuInstance, void *pArgs)
{
    OBJGPU        *pGpu = gpumgrGetGpu(gpuInstance);
    VE_GPU_STATE  *pS;
    MemoryManager *pMemoryManager;
    OBJCHANNEL    *pChannel;
    RM_API        *pRmApi;
    NvU32          w;
    NvU32          i;
    NvU32          numAliases = 0;

    if (pGpu == NULL || gpuInstance >= NV_MAX_DEVICES)
        return;
    pS = &s_veState[gpuInstance];
    pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);

    if (rmGpuLocksAcquire(GPUS_LOCK_FLAGS_NONE, RM_LOCK_MODULES_MEM) != NV_OK)
        goto out;
    if (pS->pCeUtilsV == NULL && !pS->bSuspended)
    {
        NV0050_ALLOCATION_PARAMETERS ceParams = {0};
        NV_STATUS                    status;

        ceParams.flags = DRF_DEF(0050_CEUTILS, _FLAGS, _VIRTUAL_MODE, _TRUE) |
                         DRF_DEF(0050_CEUTILS, _FLAGS, _NO_BAR1_USE, _TRUE);
        status = objCreate(&pS->pCeUtilsV, pMemoryManager, CeUtils, pGpu, NULL, &ceParams);
        if (status != NV_OK)
        {
            NV_PRINTF(LEVEL_ERROR, "vramevict: virtual-mode copy engine: create failed: 0x%x\n", status);
            pS->pCeUtilsV = NULL;
        }
    }
    if (pS->pCeUtilsV == NULL || pS->pCeUtilsV->pChannel == NULL)
    {
        rmGpuLocksRelease(GPUS_LOCK_FLAGS_NONE, NULL);
        goto out;
    }
    pChannel  = pS->pCeUtilsV->pChannel;
    rmGpuLocksRelease(GPUS_LOCK_FLAGS_NONE, NULL);

    //
    // One physical alias of the FB with the scrubber's kind (generic
    // compressible, which RM accepts for physical memory); every kind gets its own virtual range
    // mapped onto it with PAGE_KIND_OVERRIDE, so depth/stencil kinds do not
    // go through physical-memory kind selection.
    //
    if (rmGpuLocksAcquire(GPUS_LOCK_FLAGS_NONE, RM_LOCK_MODULES_MEM) != NV_OK)
        goto out;
    pRmApi = rmapiGetInterface(RMAPI_GPU_LOCK_INTERNAL);
    if (pS->hKindPhys == 0)
    {
        NV_PHYSICAL_MEMORY_ALLOCATION_PARAMS physParams = {0};
        NvHandle                             hPhys = 0;
        NV_STATUS                            status;

        memmgrGetPteKindForScrubber_HAL(pMemoryManager, &physParams.format);
        status = clientGenResourceHandle(pChannel->pRsClient, &hPhys);
        if (status == NV_OK)
            status = pRmApi->AllocWithHandle(pRmApi, pChannel->hClient, pChannel->deviceId, hPhys,
                                             NV01_MEMORY_LOCAL_PHYSICAL, &physParams, sizeof(physParams));
        if (status == NV_OK)
            pS->hKindPhys = hPhys;
        else
            NV_PRINTF(LEVEL_ERROR, "vramevict: physical FB alias failed: 0x%x\n", status);
    }
    rmGpuLocksRelease(GPUS_LOCK_FLAGS_NONE, NULL);
    if (pS->hKindPhys == 0)
        goto out;

    //
    // Two windows per page size (source and destination), pre-mapped onto the
    // alias so their page tables exist; copies only rewrite PTEs inside them.
    //
    for (i = 0; i < 2 * VE_NUM_WINDOWS; i++)
    {
        NvU64                      *pWinVA = (i < VE_NUM_WINDOWS) ? &pS->winVA[i % VE_NUM_WINDOWS] :
                                                                    &pS->dstWinVA[i % VE_NUM_WINDOWS];
        NV_MEMORY_ALLOCATION_PARAMS virtParams = {0};
        NVOS46_PARAMETERS           mapParams  = {0};
        NvHandle                    hVirt = 0;
        NvU32                       pageAttr;
        NvU32                       mapPage;
        NV_STATUS                   status;

        w = i % VE_NUM_WINDOWS;
        if (*pWinVA != 0)
            continue;
        switch (s_veWinPageSize[w])
        {
            case RM_PAGE_SIZE:
                pageAttr = DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _4KB);
                mapPage  = DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _4KB);
                break;
            case RM_PAGE_SIZE_64K:
                pageAttr = DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _BIG);
                mapPage  = DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _BIG);
                break;
            default:
                pageAttr = DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _HUGE);
                mapPage  = DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _HUGE);
                break;
        }

        // Virtual range: API lock only, like the CeUtils identity mapping.
        pRmApi = rmapiGetInterface(RMAPI_API_LOCK_INTERNAL);
        status = clientGenResourceHandle(pChannel->pRsClient, &hVirt);
        if (status == NV_OK)
        {
            virtParams.owner     = NVOS32_TYPE_OWNER_RM;
            virtParams.type      = NVOS32_TYPE_IMAGE;
            virtParams.size      = s_veWinSize[w];
            virtParams.attr      = DRF_DEF(OS32, _ATTR, _LOCATION, _PCI) | pageAttr;
            virtParams.attr2     = (s_veWinPageSize[w] == RM_PAGE_SIZE_HUGE) ?
                                   DRF_DEF(OS32, _ATTR2, _PAGE_SIZE_HUGE, _2MB) : NVOS32_ATTR2_NONE;
            virtParams.flags     = NVOS32_ALLOC_FLAGS_VIRTUAL | NVOS32_ALLOC_FLAGS_LAZY |
                                   NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
            virtParams.alignment = RM_PAGE_SIZE_HUGE;
            virtParams.hVASpace  = pChannel->hVASpaceId;
            status = pRmApi->AllocWithHandle(pRmApi, pChannel->hClient, pChannel->deviceId, hVirt,
                                             NV50_MEMORY_VIRTUAL, &virtParams, sizeof(virtParams));
        }

        // Pre-map it with this page size: GPU lock held.
        if (status == NV_OK)
            status = rmGpuLocksAcquire(GPUS_LOCK_FLAGS_NONE, RM_LOCK_MODULES_MEM);
        if (status == NV_OK)
        {
            pRmApi = rmapiGetInterface(RMAPI_GPU_LOCK_INTERNAL);
            mapParams.hClient = pChannel->hClient;
            mapParams.hDevice = pChannel->deviceId;
            mapParams.hDma    = hVirt;
            mapParams.hMemory = pS->hKindPhys;
            mapParams.offset  = 0;
            mapParams.length  = s_veWinSize[w];
            mapParams.flags   = mapPage;
            status = pRmApi->Map(pRmApi, &mapParams);
            if (status == NV_OK)
            {
                *pWinVA        = mapParams.dmaOffset;
                pS->winSize[w] = s_veWinSize[w];
                numAliases++;
            }
            rmGpuLocksRelease(GPUS_LOCK_FLAGS_NONE, NULL);
        }
        if (status != NV_OK)
            NV_PRINTF(LEVEL_ERROR, "vramevict: %s copy window for %llu KiB pages failed: 0x%x\n",
                      (i < VE_NUM_WINDOWS) ? "source" : "destination", s_veWinPageSize[w] >> 10, status);
    }
    NV_PRINTF(LEVEL_ERROR, "vramevict: virtual-mode copy engine ready, %u of %u copy window(s) for compressed surfaces\n",
              numAliases, 2 * VE_NUM_WINDOWS);
out:
    pS->bCeSetupDone   = NV_TRUE;
    pS->ceSetupPending = 0;
}

// Drop the virtual-mode copy engine; its client takes the aliases with it.
static void
_veCeDestroy(VE_GPU_STATE *pS)
{
    if (pS->pCeUtilsV != NULL)
        objDelete(pS->pCeUtilsV);
    pS->pCeUtilsV = NULL;
    portMemSet(pS->winVA, 0, sizeof(pS->winVA));
    portMemSet(pS->dstWinVA, 0, sizeof(pS->dstWinVA));
    portMemSet(pS->winSize, 0, sizeof(pS->winSize));
    pS->hKindPhys     = 0;
    pS->bCeSetupDone  = NV_FALSE;
}

static NV_STATUS
_veEvictOne(OBJGPU *pGpu, Memory *pMemory, VE_VICTIM *pV, VE_QUIESCE *pQ)
{
    MemoryManager     *pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    KernelBus         *pKernelBus     = GPU_GET_KERNEL_BUS(pGpu);
    CeUtils           *pCeUtils       = pMemoryManager->pCeUtils;
    MEMORY_DESCRIPTOR *pOld           = pMemory->pMemDesc;
    MEMORY_DESCRIPTOR *pNew           = NULL;
    NvU64              size           = memdescGetSize(pOld);
    RM_ATTR_PAGE_SIZE  pageAttr;
    CEUTILS_MEMCOPY_PARAMS copyParams;
    NvU32              i;
    NV_STATUS          status;

    status = _veCollectMaps(pGpu, pMemory, pV);
    if (status != NV_OK)
        return status;

    if (pOld->RefCount != 1 + pV->numMaps)
    {
        pV->skipReason = "extra memdesc references";
        return NV_ERR_NOT_SUPPORTED;
    }

    status = _veCollectChannels(pGpu, pV);
    if (status != NV_OK)
        return status;

    if (pCeUtils == NULL)
    {
        pV->skipReason = "no CeUtils";
        return NV_ERR_NOT_READY;
    }


    switch (pV->pageSize)
    {
        case RM_PAGE_SIZE:
            pageAttr = RM_ATTR_PAGE_SIZE_4KB;
            break;
        case RM_PAGE_SIZE_64K:
            pageAttr = RM_ATTR_PAGE_SIZE_BIG;
            break;
        case RM_PAGE_SIZE_HUGE:
            pageAttr = RM_ATTR_PAGE_SIZE_HUGE;
            break;
        default:
            pV->skipReason = "unsupported page size";
            return NV_ERR_NOT_SUPPORTED;
    }

    {
        NvU64 tA = _veNowNs();

        status = NV_ERR_NO_MEMORY;
        if (pageAttr != RM_ATTR_PAGE_SIZE_HUGE && (size % RM_PAGE_SIZE_HUGE) == 0)
        {
            status = _veAllocSysmem(pGpu, pOld, size, RM_ATTR_PAGE_SIZE_HUGE, &pNew);
            pV->bHugeSysmem = (status == NV_OK);
        }
        if (status != NV_OK)
            status = _veAllocSysmem(pGpu, pOld, size, pageAttr, &pNew);
        pV->tAllocNs = _veNowNs() - tA;
    }
    if (status != NV_OK)
        return status;

    pV->tQuiesceNs = _veNowNs();
    status = _veQuiesceAdd(pGpu, pQ, pV);
    if (status != NV_OK)
        goto fail_free;

    kbusFlush_HAL(pGpu, pKernelBus, BUS_FLUSH_VIDEO_MEMORY | BUS_FLUSH_SYSTEM_MEMORY);

    portMemSet(&copyParams, 0, sizeof(copyParams));
    copyParams.pSrcMemDesc = pOld;
    copyParams.pDstMemDesc = pNew;
    copyParams.length      = size;
    copyParams.flags       = NV0050_CTRL_MEMCOPY_FLAGS_DEFAULT;
    pV->srcRuns    = _veCountRuns(pOld);
    pV->dstRuns    = _veCountRuns(pNew);
    pV->tCopyNs    = _veNowNs();
    pV->tQuiesceNs = pV->tCopyNs - pV->tQuiesceNs;
    pV->oldKind = memdescGetPteKind(pOld);
    if (memmgrIsKind_HAL(pMemoryManager, FB_IS_KIND_COMPRESSIBLE, memdescGetPteKind(pOld)))
    {
        //
        // A physical copy-engine read returns what is stored in the pages, not
        // the data: compressed blocks come back compressed and blocks cleared
        // through compression come back as whatever the pages held before.
        // Read it through a mapping that mirrors the owner's (same pages, kind,
        // compression info and page size) on the virtual-mode copy engine,
        // which decompresses on read.
        //
        VE_GPU_STATE *pS = &s_veState[pGpu->gpuInstance];

        status = _veMirrorCopy(pGpu, pS, pOld, pNew, pV->pageSize);
        if (status == NV_OK)
            pV->bDecompressed = NV_TRUE;
        else
            pV->skipReason = "compressed copy not possible";
    }
    else
    {
        status = ceutilsMemcopy(pCeUtils, &copyParams);
    }
    pV->tCopyNs  = _veNowNs() - pV->tCopyNs;
    pV->tRemapNs = _veNowNs();
    if (status != NV_OK)
    {
        NV_PRINTF(LEVEL_ERROR, "vramevict: copy of %llu MiB failed: 0x%x\n", size / VE_MIB, status);
        goto fail_free;
    }
    // The check's read path does not decompress reliably; compressed copies are verified end to end only.
    if (osVramQuarantineSecs() != 0 && !pV->bDecompressed)
        _veCompareCopies(pGpu, pMemory, pOld, pNew, "EVICT");

    for (i = 0; i < pV->numMaps; i++)
    {
        status = _veRemapOne(pGpu, &pV->maps[i], pNew, &pV->oldSubs[i],
                             &pV->oldApertures[i], &pV->oldNeedL2Inval[i]);
        if (status != NV_OK)
        {
            NV_PRINTF(LEVEL_ERROR, "vramevict: remap %u/%u at 0x%llx failed: 0x%x, rolling back\n",
                      i, pV->numMaps, pV->maps[i].pDmi->DmaOffset, status);
            break;
        }
    }

    if (status != NV_OK)
    {
        NvU32  failed = i;
        NvBool bStuck = NV_FALSE;

        for (i = failed; i > 0; i--)
        {
            if (!_veRestoreOne(pGpu, &pV->maps[i - 1], pV->oldSubs[i - 1],
                               pV->oldApertures[i - 1], pV->oldNeedL2Inval[i - 1]))
                bStuck = NV_TRUE;
        }
        _veInvalidateTlbs(pGpu, pV, failed);
        if (bStuck)
        {
            // A mapping still references pNew: leaking it is the only safe option.
            NV_PRINTF(LEVEL_ERROR, "vramevict: leaking %llu KiB of sysmem after a failed rollback\n", size >> 10);
            return status;
        }
        goto fail_free;
    }

    _veInvalidateTlbs(pGpu, pV, pV->numMaps);
    pV->tRemapNs = _veNowNs() - pV->tRemapNs;

    for (i = 0; i < pV->numMaps; i++)
    {
        memdescFree(pV->oldSubs[i]);
        memdescDestroy(pV->oldSubs[i]);
        pV->oldSubs[i] = NULL;
    }

    _veReleaseHwResources(pGpu, pMemory, pOld);

    if (kbusShouldRefcountConstruct_HAL(pGpu, pKernelBus, pOld))
        (void)kbusDecreaseStaticBar1Refcount_HAL(pGpu, pKernelBus, pOld, NULL);

    pMemory->pMemDesc = pNew;
    NV_ASSERT(pOld->RefCount == 1);
    _veReleaseOld(pGpu, pMemory, pOld);

    return NV_OK;

fail_free:
    memdescFree(pNew);
    memdescDestroy(pNew);
    return status;
}

static NvU64
_veEvictForAllocImpl(OBJGPU *pGpu, RsClient *pRequester, NvU64 bytesNeeded, void *pReqPool)
{
    RmClient  *pReqRmClient = dynamicCast(pRequester, RmClient);
    NvU32      reqPid       = (pReqRmClient != NULL) ? pReqRmClient->ProcID : 0;
    NvBool     bReqKernel   = _veClientIsKernel(pRequester);
    VE_CAND   *pCands;
    VE_VICTIM *pV;
    VE_QUIESCE *pQ = NULL;
    NvU32      numCands     = 0;
    NvU32      numEvicted   = 0;
    NvU32      numSkipped   = 0;
    NvU32      numProtMin   = 0;
    NvU32      numProtLow   = 0;
    NvU32      numActive    = 0;
    VE_GPU_STATE *pS        = (pGpu->gpuInstance < NV_MAX_DEVICES) ? &s_veState[pGpu->gpuInstance] : NULL;
    NvU64      now          = _veNowNs();
    NvU32      pass;
    NvU64      freed        = 0;
    NvU64      target       = bytesNeeded + 32 * VE_MIB;
    RmClient **ppClient;
    NvU32      i;

    NV_ASSERT_OR_RETURN(rmapiLockIsWriteOwner(), 0);
    NV_ASSERT_OR_RETURN(rmDeviceGpuLockIsOwner(pGpu->gpuInstance), 0);

    {
        static NvBool bConfigLogged = NV_FALSE;

        if (!bConfigLogged)
        {
            const MEMORY_SYSTEM_STATIC_CONFIG *pCfg =
                kmemsysGetStaticConfig(pGpu, GPU_GET_KERNEL_MEMORY_SYSTEM(pGpu));
            MemoryManager *pMm = GPU_GET_MEMORY_MANAGER(pGpu);

            bConfigLogged = NV_TRUE;
            NV_PRINTF(LEVEL_ERROR, "vramevict: config: disableCompbitBacking=%d rawModeComptag=%d oneToOneComptag=%d ceUtils=%s vasCopy=%d\n",
                      pCfg->bDisableCompbitBacking, pCfg->bUseRawModeComptaglineAllocation,
                      pCfg->bOneToOneComptagLineAllocation, pMm->pCeUtils ? "yes" : "no",
                      pMm->pCeUtils ? pMm->pCeUtils->bUseVasForCeCopy : 0);
        }
    }

    pCands = portMemAllocNonPaged(sizeof(*pCands) * VE_MAX_CANDIDATES);
    pV     = portMemAllocNonPaged(sizeof(*pV));
    pQ     = portMemAllocNonPaged(sizeof(*pQ));
    if (pCands == NULL || pV == NULL || pQ == NULL)
        goto done;
    portMemSet(pQ, 0, sizeof(*pQ));

    for (ppClient = serverutilGetFirstClientUnderLock();
         ppClient != NULL;
         ppClient = serverutilGetNextClientUnderLock(ppClient))
    {
        RmClient    *pRmClient = *ppClient;
        RsClient    *pRsClient = staticCast(pRmClient, RsClient);
        RS_ITERATOR  it;

        MemoryCharge *pClientCharge = NULL;
        NvBool        bClientActive;
        NvU32         firstCand = numCands;
        NvU32         k;

        if (pRsClient == pRequester || _veClientIsKernel(pRsClient))
            continue;
        if (!bReqKernel && pRmClient->ProcID == reqPid)
            continue;
        if (_veClientHasThirdPartyP2P(pRsClient))
            continue;

        bClientActive = (pS != NULL) && _vePidActive(pS, pRmClient->ProcID, now);

        NvU64 inel[VE_INEL_COUNT] = {0};
        NvU64 inelTotal = 0;
        NvU32 mapAnd[3] = { ~0U, ~0U, ~0U }, mapOr[3] = { 0, 0, 0 };
        NvU32 eliAnd[3] = { ~0U, ~0U, ~0U }, eliOr[3] = { 0, 0, 0 };
        NvU32 numMapped = 0, numEli = 0;

        it = clientRefIter(pRsClient, NULL, classId(VideoMemory), RS_ITERATE_DESCENDANTS, NV_TRUE);
        while (clientRefIterNext(pRsClient, &it) && numCands < VE_MAX_CANDIDATES)
        {
            Memory *pMemory = dynamicCast(it.pResourceRef->pResource, Memory);
            NvU32   reason;

            if (pMemory == NULL)
                continue;
            if (pClientCharge == NULL && pMemory->pCharge != NULL)
                pClientCharge = pMemory->pCharge;
            reason = _veIneligibleReason(pGpu, pMemory);
            if (reason == VE_INEL_CPUMAP || reason == VE_INEL_COUNT)
            {
                NvU32  v[3] = { pMemory->Flags, pMemory->Attr, pMemory->Attr2 };
                NvU32 *pAnd = (reason == VE_INEL_CPUMAP) ? mapAnd : eliAnd;
                NvU32 *pOr  = (reason == VE_INEL_CPUMAP) ? mapOr : eliOr;
                NvU32  k2;

                for (k2 = 0; k2 < 3; k2++)
                {
                    pAnd[k2] &= v[k2];
                    pOr[k2]  |= v[k2];
                }
                if (reason == VE_INEL_CPUMAP)
                    numMapped++;
                else
                    numEli++;
            }
            if (reason != VE_INEL_COUNT && reason != VE_INEL_NOT_FB)
            {
                inel[reason] += memdescGetSize(pMemory->pMemDesc);
                inelTotal    += memdescGetSize(pMemory->pMemDesc);
            }
            if (reason == VE_INEL_COUNT)
            {
                pCands[numCands].pMemory      = pMemory;
                pCands[numCands].pProtCharge  = pMemory->pCharge;
                pCands[numCands].bActive      = bClientActive;
                pCands[numCands].size         = memdescGetSize(pMemory->pMemDesc);
                pCands[numCands].bDeferredLow = NV_FALSE;
                numCands++;
            }
        }

        if (inelTotal >= 64 * VE_MIB && osVramQuarantineSecs() != 0)
        {
            char  buf[256];
            NvU32 len = 0;
            NvU32 r;

            buf[0] = '\0';
            for (r = 0; r < VE_INEL_COUNT && len < sizeof(buf) - 32; r++)
            {
                if (inel[r] != 0)
                    len += nvDbgSnprintf(buf + len, sizeof(buf) - len, " %s=%lluM", s_veInelNames[r], inel[r] / VE_MIB);
            }
            NV_PRINTF(LEVEL_ERROR, "vramevict: pid %u ineligible %llu MiB:%s\n", pRmClient->ProcID, inelTotal / VE_MIB, buf);
            NV_PRINTF(LEVEL_ERROR, "vramevict: pid %u flags cpumapped(%u) and %08x/%08x/%08x or %08x/%08x/%08x; eligible(%u) and %08x/%08x/%08x or %08x/%08x/%08x\n",
                      pRmClient->ProcID, numMapped, mapAnd[0], mapAnd[1], mapAnd[2], mapOr[0], mapOr[1], mapOr[2],
                      numEli, eliAnd[0], eliAnd[1], eliAnd[2], eliOr[0], eliOr[1], eliOr[2]);
        }

        // Promoted objects awaiting re-charge borrow a sibling's charge for protection checks.
        for (k = firstCand; k < numCands; k++)
        {
            if (pCands[k].pProtCharge == NULL)
                pCands[k].pProtCharge = pClientCharge;
        }
    }

    //
    // Pin each candidate's protection pool before anything is evicted: from
    // here on charges may be released (and freed) under the candidates.
    //
    for (i = 0; i < numCands; i++)
    {
        pCands[i].bProtCharged = (pCands[i].pProtCharge != NULL);
        pCands[i].pProtPool    = memacctChargePoolGet(pCands[i].pProtCharge);
        pCands[i].pProtCharge  = NULL;
    }

    for (i = 1; i < numCands; i++)
    {
        VE_CAND c = pCands[i];
        NvU32   k = i;

        //
        // Idle owners first, largest first (fewest moves, nobody is waiting on
        // them). Active owners (only reached by a requester that outranks
        // them) smallest first: the shared quiesce makes many small moves
        // cheap, and it bounds the overshoot. Host: KWin needing 15 MiB for
        // the lock screen took a single 514 MiB object of a running game.
        //
        while (k > 0 && (pCands[k - 1].bActive > c.bActive ||
                         (pCands[k - 1].bActive == c.bActive &&
                          (c.bActive ? pCands[k - 1].size > c.size : pCands[k - 1].size < c.size))))
        {
            pCands[k] = pCands[k - 1];
            k--;
        }
        pCands[k] = c;
    }

    for (pass = 0; pass < 2 && freed < target; pass++)
    for (i = 0; i < numCands && freed < target; i++)
    {
        RmClient *pOwner;
        MEMACCT_EVICT_PROT prot;
        NV_STATUS status;
        NvU64 t0;

        if (pCands[i].pMemory == NULL)
            continue;
        if (pass == 1 && !pCands[i].bDeferredLow)
            continue;

        pOwner = dynamicCast(RES_GET_CLIENT(pCands[i].pMemory), RmClient);
        prot = _veProtectionPool(pGpu, pReqPool, &pCands[i]);
        if (prot == MEMACCT_EVICT_MIN)
        {
            numProtMin++;
            pCands[i].pMemory = NULL;
            continue;
        }
        if (prot == MEMACCT_EVICT_LOW && pass == 0)
        {
            numProtLow++;
            pCands[i].bDeferredLow = NV_TRUE;
            continue;
        }

        //
        // An owner that is submitting work only yields to a requester that
        // outranks it: a kernel client, or one the victim could not evict
        // in return (the requester is protected against it).
        //
        if (pCands[i].bActive && !bReqKernel && pReqPool != NULL &&
            memacctActiveImplementation() == CGROUP_IMPL_OS &&
            memacctEvictProtectionPools(pGpu->gpuId, pCands[i].pProtPool, pReqPool) == MEMACCT_EVICT_ALLOWED)
        {
            numActive++;
            pCands[i].pMemory = NULL;
            continue;
        }

        portMemSet(pV, 0, sizeof(*pV));
        t0 = _veNowNs();
        status = _veEvictOne(pGpu, pCands[i].pMemory, pV, pQ);
        if (status == NV_OK)
        {
            _veNoteEvicted(pGpu, pCands[i].pMemory, pOwner ? pOwner->ProcID : 0, pCands[i].size);
            freed += pCands[i].size;
            numEvicted++;
            NV_PRINTF(LEVEL_ERROR, "vramevict: moved %llu MiB of pid %u va 0x%llx kind 0x%x to sysmem in %llu us (%u mapping(s), %u channel(s), page %llu KiB; alloc %llu quiesce %llu copy %llu remap %llu us; runs src %u dst %u%s%s)\n",
                      pCands[i].size / VE_MIB, pOwner ? pOwner->ProcID : 0, _veFirstVa(pV), pV->oldKind,
                      (_veNowNs() - t0) / 1000,
                      pV->numMaps, pV->numChannels, pV->pageSize / 1024,
                      pV->tAllocNs / 1000, pV->tQuiesceNs / 1000, pV->tCopyNs / 1000, pV->tRemapNs / 1000,
                      pV->srcRuns, pV->dstRuns, pV->bHugeSysmem ? " 2M" : "", pV->bDecompressed ? " decompressed" : "");
        }
        else
        {
            numSkipped++;
            if (numSkipped <= 4)
            {
                NV_PRINTF(LEVEL_ERROR, "vramevict: skip %llu MiB of pid %u: %s (status 0x%x, refcount %u, dups %u, maps %u, page %llu KiB)\n",
                          pCands[i].size / VE_MIB, pOwner ? pOwner->ProcID : 0,
                          pV->skipReason ? pV->skipReason : "failed", status,
                          pCands[i].pMemory->pMemDesc->RefCount, pCands[i].pMemory->pMemDesc->DupCount,
                          pV->numMaps, pV->pageSize / 1024);
            }
        }
        pCands[i].pMemory = NULL;
    }

    if (freed != 0 && pGpu->gpuInstance < NV_MAX_DEVICES)
    {
        s_veState[pGpu->gpuInstance].evictedBytes += freed;
        s_veState[pGpu->gpuInstance].lastEvictNs   = _veNowNs();
        s_veState[pGpu->gpuInstance].needFree      = 0;
        _veArmPromotion(pGpu);
    }

done:
    for (i = 0; pCands != NULL && i < numCands; i++)
        memacctPoolPut(pCands[i].pProtPool);
    if (pQ != NULL)
        _veQuiesceRelease(pGpu, pQ);
    NV_PRINTF(LEVEL_ERROR, "vramevict: request %llu KiB from pid %u%s: %u candidate(s), %u evicted, %u skipped, %u min-protected, %u low-protected, %u active, %llu MiB freed; quiesce %u rpc(s) %llu us\n",
              bytesNeeded / 1024, reqPid, bReqKernel ? " (kernel client)" : "",
              numCands, numEvicted, numSkipped, numProtMin, numProtLow, numActive, freed / VE_MIB,
              pQ ? pQ->numRpcs : 0, pQ ? pQ->tNs / 1000 : 0);
    portMemFree(pQ);
    portMemFree(pV);
    portMemFree(pCands);
    return freed;
}

NvU64
vidmemEvictForAlloc(OBJGPU *pGpu, RsClient *pRequester, NvU64 bytesNeeded, void *pReqPool)
{
    if (!osVramReclaimEnabled())
        return 0;
    return _veEvictForAllocImpl(pGpu, pRequester, bytesNeeded, pReqPool);
}

/* ------------------------------------------------------------------------ */
/* Promotion: move evicted objects back to VRAM when there is room and the   */
/* owning process is actively submitting work.                               */
/* ------------------------------------------------------------------------ */

static void
_veSampleActivity(OBJGPU *pGpu, VE_GPU_STATE *pS, NvU64 now)
{
    KernelFifo      *pKernelFifo    = GPU_GET_KERNEL_FIFO(pGpu);
    MemoryManager   *pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    NvU32            subdev         = gpumgrGetSubDeviceInstanceFromGpu(pGpu);
    CHANNEL_ITERATOR it;
    KernelChannel   *pKC = NULL;
    NvU32            i;
    NvU32            j;

    for (i = 0; i < pS->numChans; i++)
        pS->chans[i].bSeen = NV_FALSE;

    kfifoGetChannelIterator(pGpu, pKernelFifo, &it, INVALID_RUNLIST_ID);
    while (kfifoGetNextKernelChannel(pGpu, pKernelFifo, &it, &pKC) == NV_OK)
    {
        TRANSFER_SURFACE surf = {0};
        NvU32            gp[2];

        if (pKC == NULL || pKC->bGspOwned || pKC->bUvmOwned || subdev >= 8 ||
            pKC->pUserdSubDeviceMemDesc[subdev] == NULL)
            continue;

        surf.pMemDesc = pKC->pUserdSubDeviceMemDesc[subdev];
        surf.offset   = 0x88;
        if (memmgrMemRead(pMemoryManager, &surf, gp, sizeof(gp), TRANSFER_FLAGS_NONE) != NV_OK)
            continue;

        for (i = 0; i < pS->numChans; i++)
        {
            if (pS->chans[i].pKC == pKC)
                break;
        }
        if (i == pS->numChans)
        {
            if (i == VE_MAX_TRACKED_CHANNELS)
                continue;
            pS->chans[i].pKC          = pKC;
            pS->chans[i].pid          = pKC->ProcessID;
            pS->chans[i].gpPut        = gp[1];
            pS->chans[i].lastActiveNs = 0;
            pS->chans[i].firstSeenNs  = now;
            pS->numChans++;
        }
        else if (pS->chans[i].gpPut != gp[1])
        {
            pS->chans[i].gpPut        = gp[1];
            pS->chans[i].lastActiveNs = now;
        }
        pS->chans[i].bSeen = NV_TRUE;
    }

    for (i = 0, j = 0; i < pS->numChans; i++)
    {
        if (pS->chans[i].bSeen)
            pS->chans[j++] = pS->chans[i];
    }
    pS->numChans = j;
}

static NvBool
_vePidActive(VE_GPU_STATE *pS, NvU32 pid, NvU64 now)
{
    NvU32 i;

    for (i = 0; i < pS->numChans; i++)
    {
        if ((pid == 0 || pS->chans[i].pid == pid) && pS->chans[i].lastActiveNs != 0 &&
            now - pS->chans[i].lastActiveNs < VE_ACTIVE_WINDOW_NS)
            return NV_TRUE;
    }
    return NV_FALSE;
}

static NvBool
_vePidTracked(VE_GPU_STATE *pS, NvU32 pid)
{
    NvU32 i;

    for (i = 0; i < pS->numPids; i++)
    {
        if (pS->pids[i].pid == pid || pS->pids[i].pid == 0)
            return NV_TRUE;
    }
    return NV_FALSE;
}

static NvBool
_vePromoteEligible(OBJGPU *pGpu, Memory *pMemory)
{
    MEMORY_DESCRIPTOR *pMd  = pMemory->pMemDesc;
    RsResourceRef     *pRef = RES_GET_REF(pMemory);

    if (pMemory->pGpu != pGpu || pMd == NULL || pMd->pGpu != pGpu)
        return NV_FALSE;
    if (memdescGetAddressSpace(pMd) != ADDR_SYSMEM || pMd->DupCount != 1)
        return NV_FALSE;
    if (pMemory->bRegisteredWithGsp || pMemory->bRpcAlloc ||
        pMemory->KernelVAddr != NvP64_NULL || pMemory->pPmuMappingList != NULL)
        return NV_FALSE;
    if (listCount(&pRef->cpuMappings) != 0 || listCount(&pRef->depRefList) != 0)
        return NV_FALSE;
    if (pMemory->pHeap == NULL || pMemory->pHwResource != NULL)
        return NV_FALSE;
    return NV_TRUE;
}

typedef struct
{
    Memory            *pMemory;
    PMA_ALLOC_INFO    *pInfo;
    MEMORY_DESCRIPTOR *pOldSys;
    NvU64              size;
} VE_PROMO;

//
// Promotion phase 1, API lock held, GPU lock NOT held (PMA requirement):
// allocate VRAM with the object's largest mapping page size.
//
static NV_STATUS
_vePromoteAlloc(OBJGPU *pGpu, Memory *pMemory, VE_VICTIM *pV, PMA *pPma, PMA_ALLOC_INFO **ppInfo)
{
    MEMORY_DESCRIPTOR     *pSys = pMemory->pMemDesc;
    NvU64                  size = memdescGetSize(pSys);
    PMA_ALLOC_INFO        *pInfo;
    PMA_ALLOCATION_OPTIONS opt;
    NvU64                  pageSize;
    NvU64                  pageCount;
    NvU32                  infoSize;
    NV_STATUS              status;

    status = _veCollectMaps(pGpu, pMemory, pV);
    if (status != NV_OK)
        return status;
    if (pSys->RefCount != 1 + pV->numMaps)
        return NV_ERR_NOT_SUPPORTED;

    pageSize = NV_MAX(pV->pageSize, RM_PAGE_SIZE_64K);
    if ((pageSize != RM_PAGE_SIZE_64K && pageSize != RM_PAGE_SIZE_HUGE) || (size % pageSize) != 0)
        return NV_ERR_NOT_SUPPORTED;
    pageCount = size / pageSize;

    infoSize = sizeof(PMA_ALLOC_INFO) + (NvU32)(pageCount - 1) * sizeof(NvU64);
    pInfo = portMemAllocNonPaged(infoSize);
    if (pInfo == NULL)
        return NV_ERR_NO_MEMORY;
    portMemSet(pInfo, 0, infoSize);
    portMemSet(&opt, 0, sizeof(opt));
    opt.flags        = PMA_ALLOCATE_PINNED | PMA_ALLOCATE_FORCE_ALIGNMENT | PMA_ALLOCATE_DONT_EVICT;
    opt.alignment    = pageSize;
    pInfo->pageSize  = pageSize;
    pInfo->pageCount = pageCount;
    pInfo->allocSize = size;
    pInfo->bContig   = NV_FALSE;
    pInfo->refCount  = 1;
    pInfo->flags     = opt.flags;

    status = pmaAllocatePages(pPma, pageCount, pageSize, &opt, pInfo->pageArray);
    if (status != NV_OK)
    {
        portMemFree(pInfo);
        return status;
    }
    *ppInfo = pInfo;
    return NV_OK;
}

//
// Promotion phase 2, API and GPU lock held: copy into pInfo's pages and switch
// every mapping. Channels go into the batch's quiesce set. Frees pInfo on
// failure. On success *ppOldSys is the detached system memory copy; the caller
// frees it after one L2 invalidate for the whole batch.
//
static NV_STATUS
_vePromoteCommit(OBJGPU *pGpu, Memory *pMemory, VE_VICTIM *pV, PMA_ALLOC_INFO *pInfo, VE_QUIESCE *pQ,
                 MEMORY_DESCRIPTOR **ppOldSys)
{
    MemoryManager         *pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    KernelMemorySystem    *pKms           = GPU_GET_KERNEL_MEMORY_SYSTEM(pGpu);
    KernelBus             *pKernelBus     = GPU_GET_KERNEL_BUS(pGpu);
    MEMORY_DESCRIPTOR     *pSys           = pMemory->pMemDesc;
    MEMORY_DESCRIPTOR     *pVram          = NULL;
    NvU64                  size           = memdescGetSize(pSys);
    NvU64                  pageSize       = pInfo->pageSize;
    CEUTILS_MEMCOPY_PARAMS copyParams;
    NvU32                  i;
    NV_STATUS              status;

    status = _veCollectMaps(pGpu, pMemory, pV);
    if (status == NV_OK && pSys->RefCount != 1 + pV->numMaps)
        status = NV_ERR_NOT_SUPPORTED;
    if (status == NV_OK)
        status = _veCollectChannels(pGpu, pV);
    if (status != NV_OK)
        goto fail_pma;

    status = memdescCreate(&pVram, pGpu, size, 0, NV_FALSE, ADDR_FBMEM, NV_MEMORY_UNCACHED,
                           MEMDESC_FLAGS_SKIP_RESOURCE_COMPUTE);
    if (status != NV_OK)
        goto fail_pma;
    pVram->pHeap = pMemory->pHeap;
    memdescSetPteKind(pVram, memdescGetPteKind(pSys));
    memdescSetHwResId(pVram, 0);
    memdescFillPages(pVram, 0, pInfo->pageArray, (NvU32)pInfo->pageCount, pInfo->pageSize);
    memdescSetGpuCacheAttrib(pVram, NV_MEMORY_CACHED);
    memdescSetFlag(pVram, MEMDESC_FLAGS_DEVICE_READ_ONLY, memdescGetFlag(pSys, MEMDESC_FLAGS_DEVICE_READ_ONLY));
    memdescSetFlag(pVram, MEMDESC_FLAGS_USER_READ_ONLY, memdescGetFlag(pSys, MEMDESC_FLAGS_USER_READ_ONLY));
    memdescSetFlag(pVram, MEMDESC_FLAGS_ENCRYPTED, memdescGetFlag(pSys, MEMDESC_FLAGS_ENCRYPTED));
    status = memmgrSetMemDescPageSize_HAL(pGpu, pMemoryManager, pVram, AT_GPU,
                                          (pageSize == RM_PAGE_SIZE_HUGE) ? RM_ATTR_PAGE_SIZE_HUGE : RM_ATTR_PAGE_SIZE_BIG);
    if (status != NV_OK)
        goto fail_vram;

    pV->tQuiesceNs = _veNowNs();
    status = _veQuiesceAdd(pGpu, pQ, pV);
    pV->tQuiesceNs = _veNowNs() - pV->tQuiesceNs;
    if (status != NV_OK)
        goto fail_vram;

    {
        NvU64 tF = _veNowNs();
        kbusFlush_HAL(pGpu, pKernelBus, BUS_FLUSH_VIDEO_MEMORY | BUS_FLUSH_SYSTEM_MEMORY);
        if (pQ->bL2Dirty)
        {
            kmemsysCacheOp_HAL(pGpu, pKms, NULL, FB_CACHE_SYSTEM_MEMORY, FB_CACHE_EVICT);
            pQ->bL2Dirty = NV_FALSE;
        }
        pV->tFlushNs = _veNowNs() - tF;
    }
    pV->srcRuns = _veCountRuns(pSys);
    pV->dstRuns = _veCountRuns(pVram);

    portMemSet(&copyParams, 0, sizeof(copyParams));
    copyParams.pSrcMemDesc = pSys;
    copyParams.pDstMemDesc = pVram;
    copyParams.length      = size;
    copyParams.flags       = NV0050_CTRL_MEMCOPY_FLAGS_DEFAULT;
    pV->tCopyNs = _veNowNs();
    status = ceutilsMemcopy(pMemoryManager->pCeUtils, &copyParams);
    pV->tCopyNs = _veNowNs() - pV->tCopyNs;
    if (status != NV_OK)
        goto fail_vram;

    pV->tRemapNs = _veNowNs();
    for (i = 0; i < pV->numMaps; i++)
    {
        status = _veRemapOne(pGpu, &pV->maps[i], pVram, &pV->oldSubs[i],
                             &pV->oldApertures[i], &pV->oldNeedL2Inval[i]);
        if (status != NV_OK)
            break;
    }
    if (status != NV_OK)
    {
        NvU32 failed = i;

        NV_PRINTF(LEVEL_ERROR, "vramevict: promote remap %u/%u failed: 0x%x, rolling back\n",
                  failed, pV->numMaps, status);
        NvBool bStuck = NV_FALSE;

        for (i = failed; i > 0; i--)
        {
            if (!_veRestoreOne(pGpu, &pV->maps[i - 1], pV->oldSubs[i - 1],
                               pV->oldApertures[i - 1], pV->oldNeedL2Inval[i - 1]))
                bStuck = NV_TRUE;
        }
        _veInvalidateTlbs(pGpu, pV, failed);
        if (bStuck)
        {
            // A mapping still references pVram's pages: leak them rather than free them under it.
            NV_PRINTF(LEVEL_ERROR, "vramevict: leaking %llu KiB of VRAM after a failed promotion rollback\n", size >> 10);
            return status;
        }
        goto fail_vram;
    }
    _veInvalidateTlbs(pGpu, pV, pV->numMaps);
    pV->tRemapNs = _veNowNs() - pV->tRemapNs;

    for (i = 0; i < pV->numMaps; i++)
    {
        memdescFree(pV->oldSubs[i]);
        memdescDestroy(pV->oldSubs[i]);
        pV->oldSubs[i] = NULL;
    }

    pVram->pPmaAllocInfo = pInfo;
    pMemory->pMemDesc = pVram;
    NV_ASSERT(pSys->RefCount == 1);
    *ppOldSys = pSys;

    if (kbusShouldRefcountConstruct_HAL(pGpu, pKernelBus, pVram))
    {
        NV_STATUS bar1Status = kbusIncreaseStaticBar1Refcount_HAL(pGpu, pKernelBus, pVram, BUS_MAP_FB_FLAGS_NONE);

        if (bar1Status != NV_OK && bar1Status != NV_ERR_NOT_SUPPORTED)
            NV_PRINTF(LEVEL_ERROR, "vramevict: static BAR1 refcount after promotion failed: 0x%x\n", bar1Status);
    }
    return NV_OK;

fail_vram:
    memdescDestroy(pVram);
fail_pma:
    vidmemPmaFree(pGpu, pMemory->pHeap, pInfo, 0);
    return status;
}

static void
_veNoteResumed(VE_GPU_STATE *pS, NvU32 pid, NvU64 now)
{
    NvU32 i;
    NvU32 oldest = 0;

    for (i = 0; i < VE_MAX_TRACKED_PIDS; i++)
    {
        if (pS->resumed[i].pid == pid)
        {
            pS->resumed[i].lastNs = now;
            return;
        }
        if (pS->resumed[i].lastNs < pS->resumed[oldest].lastNs)
            oldest = i;
    }
    pS->resumed[oldest].pid    = pid;
    pS->resumed[oldest].lastNs = now;
}

static NvBool
_veRecentlyResumed(VE_GPU_STATE *pS, NvU32 pid, NvU64 now)
{
    NvU32 i;

    for (i = 0; i < VE_MAX_TRACKED_PIDS; i++)
    {
        if (pS->resumed[i].pid == pid && pS->resumed[i].lastNs != 0)
            return now - pS->resumed[i].lastNs < VE_TRIM_RESUME_PROTECT_NS;
    }
    return NV_FALSE;
}

static void
_veNotePromoted(OBJGPU *pGpu, VE_GPU_STATE *pS, Memory *pMemory, RmClient *pOwner, NvU64 size)
{
    if (pOwner != NULL)
        _veNoteResumed(pS, pOwner->ProcID, _veNowNs());
    pS->evictedBytes -= NV_MIN(pS->evictedBytes, size);
    _vePidAdjust(pS, pOwner ? pOwner->ProcID : 0, size, NV_FALSE);
    if (pOwner != NULL && pMemory->pCharge == NULL &&
        memacctActiveImplementation() != CGROUP_IMPL_NONE)
        _veRechargeAdd(pGpu, pMemory, pOwner->ProcID);
}

//
// Debug (vram_quarantine): sample the freshly promoted video memory against
// the system memory copy it was made from, while the owner is still stopped.
//
static void
_veCompareCopies(OBJGPU *pGpu, Memory *pMemory, MEMORY_DESCRIPTOR *pVram, MEMORY_DESCRIPTOR *pSys, const char *what)
{
    MemoryManager *pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    RmClient      *pOwner = dynamicCast(RES_GET_CLIENT(pMemory), RmClient);
    const NvU64    chunk  = 64 * 1024;
    NvU64          size   = memdescGetSize(pSys);
    NvU64          step   = (size > 4 * VE_MIB) ? VE_MIB : chunk;
    NvU32         *pA     = portMemAllocNonPaged(chunk);
    NvU32         *pB     = portMemAllocNonPaged(chunk);
    NvU64          off;
    NvU64          bad = 0;
    NvU64          firstOff = 0;
    NvU32          gotV = 0;
    NvU32          gotS = 0;

    if (pA == NULL || pB == NULL || pVram == NULL || memdescGetAddressSpace(pVram) != ADDR_FBMEM)
        goto done;
    for (off = 0; off < size; off += step)
    {
        TRANSFER_SURFACE sv = {0};
        TRANSFER_SURFACE ss = {0};
        NvU64            len = NV_MIN(chunk, size - off);
        NvU64            k;

        sv.pMemDesc = pVram;
        sv.offset   = off;
        ss.pMemDesc = pSys;
        ss.offset   = off;
        if (memmgrMemRead(pMemoryManager, &sv, pA, len, TRANSFER_FLAGS_NONE) != NV_OK ||
            memmgrMemRead(pMemoryManager, &ss, pB, len, TRANSFER_FLAGS_NONE) != NV_OK)
        {
            NV_PRINTF(LEVEL_ERROR, "vramevict: %s verify: read failed\n", what);
            goto done;
        }
        for (k = 0; k < len / 4; k++)
        {
            if (pA[k] == pB[k])
                continue;
            if (bad == 0)
            {
                firstOff = off + k * 4;
                gotV = pA[k];
                gotS = pB[k];
            }
            bad++;
        }
    }
    if (bad != 0)
        NV_PRINTF(LEVEL_ERROR,
                  "vramevict: %s MISMATCH: pid %u %llu KiB kind 0x%x: %llu sampled words differ, first at +0x%llx (fb 0x%llx): vram %08x sysmem %08x\n",
                  what, pOwner ? pOwner->ProcID : 0, size >> 10, memdescGetPteKind(pVram), bad, firstOff,
                  memdescGetPhysAddr(pVram, AT_GPU, firstOff), gotV, gotS);
done:
    portMemFree(pA);
    portMemFree(pB);
}

static void
_vePromotePass(NvU32 gpuInstance, void *pArgs)
{
    OBJGPU        *pGpu = gpumgrGetGpu(gpuInstance);
    VE_GPU_STATE  *pS;
    MemoryManager *pMemoryManager;
    Heap          *pHeap;
    PMA           *pPma;
    VE_CAND       *pCands = NULL;
    VE_VICTIM     *pV     = NULL;
    VE_QUIESCE    *pQ     = NULL;
    VE_PROMO      *pBatch = NULL;
    RmClient     **ppClient;
    NvU32          numCands    = 0;
    NvU32          numBatch    = 0;
    NvU32          numPromoted = 0;
    NvU64          batchBytes  = 0;
    NvU64          promoted    = 0;
    NvU64          tAlloc      = 0;
    NvU64          tLocked     = 0;
    NvU64          now;
    NvU32          i;

    if (pGpu == NULL || gpuInstance >= NV_MAX_DEVICES)
        return;
    pS = &s_veState[gpuInstance];
    pS->passPending = 0;
    pS->bFastTick   = NV_FALSE;

    if (!FULL_GPU_SANITY_CHECK(pGpu))
        return;
    pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    pHeap          = GPU_GET_HEAP(pGpu);
    pPma           = (pHeap != NULL) ? pHeap->pPmaObject : NULL;
    if (pMemoryManager->pCeUtils == NULL || pPma == NULL)
        return;

    now = _veNowNs();
    if (now - pS->lastEvictNs < VE_PROMOTE_COOLDOWN_NS)
        return;

    pCands = portMemAllocNonPaged(sizeof(*pCands) * VE_MAX_CANDIDATES);
    pV     = portMemAllocNonPaged(sizeof(*pV));
    pQ     = portMemAllocNonPaged(sizeof(*pQ));
    pBatch = portMemAllocNonPaged(sizeof(*pBatch) * VE_PROMOTE_MAX_OBJECTS);
    if (pCands == NULL || pV == NULL || pQ == NULL || pBatch == NULL)
        goto done;
    portMemSet(pQ, 0, sizeof(*pQ));

    for (ppClient = serverutilGetFirstClientUnderLock();
         ppClient != NULL;
         ppClient = serverutilGetNextClientUnderLock(ppClient))
    {
        RmClient   *pRmClient = *ppClient;
        RsClient   *pRsClient = staticCast(pRmClient, RsClient);
        RS_ITERATOR it;

        if (_veClientIsKernel(pRsClient) || !_vePidActive(pS, pRmClient->ProcID, now))
            continue;
        if (!_vePidTracked(pS, pRmClient->ProcID))
            continue;

        it = clientRefIter(pRsClient, NULL, classId(VideoMemory), RS_ITERATE_DESCENDANTS, NV_TRUE);
        while (clientRefIterNext(pRsClient, &it) && numCands < VE_MAX_CANDIDATES)
        {
            Memory *pMemory = dynamicCast(it.pResourceRef->pResource, Memory);

            if (pMemory != NULL && _vePromoteEligible(pGpu, pMemory))
            {
                pCands[numCands].pMemory      = pMemory;
                pCands[numCands].size         = memdescGetSize(pMemory->pMemDesc);
                pCands[numCands].bDeferredLow = NV_FALSE;
                numCands++;
            }
        }
    }

    for (i = 1; i < numCands; i++)
    {
        VE_CAND c = pCands[i];
        NvU32   k = i;

        while (k > 0 && pCands[k - 1].size > c.size)
        {
            pCands[k] = pCands[k - 1];
            k--;
        }
        pCands[k] = c;
    }

    // Phase 1: allocate the whole batch without the GPU lock.
    tAlloc = _veNowNs();
    for (i = 0; i < numCands && numBatch < VE_PROMOTE_MAX_OBJECTS; i++)
    {
        PMA_ALLOC_INFO *pInfo     = NULL;
        NvU64           freeBytes = 0;
        NV_STATUS       status;

        if (batchBytes != 0 && batchBytes + pCands[i].size > VE_PROMOTE_BUDGET)
            break;
        pmaGetFreeMemory(pPma, &freeBytes);
        if (freeBytes < pCands[i].size + VE_PROMOTE_RESERVE)
        {
            if (numBatch == 0)
                pS->needFree = pCands[i].size + VE_PROMOTE_RESERVE;
            break;
        }

        portMemSet(pV, 0, sizeof(*pV));
        status = _vePromoteAlloc(pGpu, pCands[i].pMemory, pV, pPma, &pInfo);
        if (status == NV_ERR_NO_MEMORY)
            break;
        if (status != NV_OK)
            continue;

        pBatch[numBatch].pMemory = pCands[i].pMemory;
        pBatch[numBatch].pInfo   = pInfo;
        pBatch[numBatch].size    = pCands[i].size;
        numBatch++;
        batchBytes += pCands[i].size;
    }
    tAlloc = _veNowNs() - tAlloc;
    if (numBatch == 0)
        goto done;

    // Phase 2: one GPU lock hold and one quiesce per process for the batch.
    if (rmDeviceGpuLocksAcquire(pGpu, GPUS_LOCK_FLAGS_NONE, RM_LOCK_MODULES_MEM) != NV_OK)
    {
        for (i = 0; i < numBatch; i++)
            vidmemPmaFree(pGpu, pBatch[i].pMemory->pHeap, pBatch[i].pInfo, 0);
        goto done;
    }
    tLocked = _veNowNs();
    pQ->bL2Dirty = NV_TRUE;

    for (i = 0; i < numBatch; i++)
    {
        RmClient *pOwner = dynamicCast(RES_GET_CLIENT(pBatch[i].pMemory), RmClient);
        NvU64     t0     = _veNowNs();
        NV_STATUS status;

        portMemSet(pV, 0, sizeof(*pV));
        pBatch[i].pOldSys = NULL;
        status = _vePromoteCommit(pGpu, pBatch[i].pMemory, pV, pBatch[i].pInfo, pQ, &pBatch[i].pOldSys);
        if (status != NV_OK)
        {
            NV_PRINTF(LEVEL_ERROR, "vramevict: promote of %llu KiB failed: 0x%x\n", pBatch[i].size >> 10, status);
            continue;
        }

        promoted += pBatch[i].size;
        numPromoted++;
        _veNotePromoted(pGpu, pS, pBatch[i].pMemory, pOwner, pBatch[i].size);
        NV_PRINTF(LEVEL_ERROR, "vramevict: promoted %llu KiB of pid %u va 0x%llx back to VRAM in %llu us (%u mapping(s), %u channel(s); quiesce %llu l2flush %llu copy %llu remap %llu us; runs src %u dst %u)\n",
                  pBatch[i].size >> 10, pOwner ? pOwner->ProcID : 0, _veFirstVa(pV), (_veNowNs() - t0) / 1000,
                  pV->numMaps, pV->numChannels, pV->tQuiesceNs / 1000,
                  pV->tFlushNs / 1000, pV->tCopyNs / 1000, pV->tRemapNs / 1000,
                  pV->srcRuns, pV->dstRuns);
    }

    // No PTE references the old copies any more; drop their L2 lines once, then free them.
    if (numPromoted != 0)
        kmemsysCacheOp_HAL(pGpu, GPU_GET_KERNEL_MEMORY_SYSTEM(pGpu), NULL, FB_CACHE_SYSTEM_MEMORY, FB_CACHE_INVALIDATE);
    if (osVramQuarantineSecs() != 0)
    {
        for (i = 0; i < numBatch; i++)
        {
            if (pBatch[i].pOldSys != NULL)
                _veCompareCopies(pGpu, pBatch[i].pMemory, pBatch[i].pMemory->pMemDesc, pBatch[i].pOldSys, "PROMOTE");
        }
    }
    for (i = 0; i < numBatch; i++)
    {
        if (pBatch[i].pOldSys != NULL)
        {
            memdescFree(pBatch[i].pOldSys);
            memdescDestroy(pBatch[i].pOldSys);
        }
    }

    _veQuiesceRelease(pGpu, pQ);
    tLocked = _veNowNs() - tLocked;
    rmDeviceGpuLocksRelease(pGpu, GPUS_LOCK_FLAGS_NONE, NULL);

    if (numPromoted != 0)
    {
        pS->needFree  = 0;
        pS->bFastTick = (numBatch < numCands);
        NV_PRINTF(LEVEL_ERROR, "vramevict: promote pass: %u of %u candidate(s), %llu MiB; alloc %llu us, locked %llu us, quiesce %u rpc(s) %llu us\n",
                  numPromoted, numCands, promoted / VE_MIB, tAlloc / 1000, tLocked / 1000,
                  pQ->numRpcs, pQ->tNs / 1000);
    }

done:
    portMemFree(pBatch);
    portMemFree(pQ);
    portMemFree(pV);
    portMemFree(pCands);
}

static NV_STATUS
_vePromoteTick(OBJGPU *pGpu, OBJTMR *pTmr, TMR_EVENT *pEvent)
{
    VE_GPU_STATE *pS;
    Heap         *pHeap;
    NvU64         now = _veNowNs();
    NvU64         freeBytes = 0;
    NvBool        bAnyActive = NV_FALSE;
    NvU32         i;

    if (pGpu->gpuInstance >= NV_MAX_DEVICES)
        return NV_OK;
    pS = &s_veState[pGpu->gpuInstance];

    //
    // Never touch the GPU while it is suspending, suspended or resuming;
    // vidmemEvictResume re-arms the timer once the GPU is back.
    //
    if (pS->bSuspended || !FULL_GPU_SANITY_CHECK(pGpu))
    {
        pS->bTimerArmed = NV_FALSE;
        return NV_OK;
    }

    if (!pS->bRootPoolCaptured)
    {
        pS->bRootPoolCaptured = NV_TRUE;
        memacctCaptureRootPool(pGpu->gpuId);
    }

    _veSampleActivity(pGpu, pS, now);
    if (!pS->bCeSetupDone && portAtomicCompareAndSwapU32(&pS->ceSetupPending, 1, 0))
    {
        if (osQueueWorkItem(pGpu, _veCeSetup, NULL,
                            (OsQueueWorkItemFlags){ .apiLock = WORKITEM_FLAGS_API_LOCK_READ_WRITE,
                                                    .bDropOnUnloadQueueFlush = NV_TRUE }) != NV_OK)
            pS->ceSetupPending = 0;
    }
    if (pS->numQuar != 0)
        _veQuarantineProcess(pGpu, pS, now, NV_FALSE, NV_TRUE);
    _veMaybeQueueTrim(pGpu, pS, now);
    _veMaybeQueueBudget(pGpu, pS, now);
    if (pS->evictedBytes == 0)
    {
        pS->bFastTick = NV_FALSE;
        tmrEventScheduleRel(pTmr, pEvent, VE_PROMOTE_PERIOD_NS);
        return NV_OK;
    }

    for (i = 0; i < pS->numPids && !bAnyActive; i++)
        bAnyActive = _vePidActive(pS, pS->pids[i].pid, now);

    pHeap = GPU_GET_HEAP(pGpu);
    if (pHeap != NULL && pHeap->pPmaObject != NULL)
        pmaGetFreeMemory(pHeap->pPmaObject, &freeBytes);

    if (!bAnyActive || freeBytes <= VE_PROMOTE_RESERVE + VE_MIB || freeBytes < pS->needFree ||
        now - pS->lastEvictNs < VE_PROMOTE_COOLDOWN_NS)
    {
        pS->bFastTick = NV_FALSE;
    }
    else if (portAtomicCompareAndSwapU32(&pS->passPending, 1, 0))
    {
        NV_STATUS qs = osQueueWorkItem(pGpu, _vePromotePass, NULL,
                                       (OsQueueWorkItemFlags){ .apiLock = WORKITEM_FLAGS_API_LOCK_READ_WRITE,
                                                               .bDropOnUnloadQueueFlush = NV_TRUE });
        if (qs != NV_OK)
            pS->passPending = 0;
    }

    tmrEventScheduleRel(pTmr, pEvent, pS->bFastTick ? VE_PROMOTE_FAST_NS : VE_PROMOTE_PERIOD_NS);
    return NV_OK;
}

static void
_veArmPromotion(OBJGPU *pGpu)
{
    VE_GPU_STATE *pS   = &s_veState[pGpu->gpuInstance];
    OBJTMR       *pTmr = GPU_GET_TIMER(pGpu);

    if (pTmr == NULL)
        return;
    if (pS->pTmrEvent == NULL &&
        tmrEventCreate(pTmr, &pS->pTmrEvent, _vePromoteTick, NULL, TMR_FLAGS_NONE) != NV_OK)
    {
        pS->pTmrEvent = NULL;
        return;
    }
    if (!pS->bTimerArmed && tmrEventScheduleRel(pTmr, pS->pTmrEvent, VE_PROMOTE_PERIOD_NS) == NV_OK)
        pS->bTimerArmed = NV_TRUE;
}

//
// Called from vidmemConstruct with the GPU lock held: start activity sampling
// early so eviction has history to rank victims by.
//
void
vidmemEvictNoteAlloc(OBJGPU *pGpu)
{
    if (pGpu->gpuInstance < NV_MAX_DEVICES && !s_veState[pGpu->gpuInstance].bTimerArmed)
        _veArmPromotion(pGpu);
}

void
vidmemEvictNoteFreed(OBJGPU *pGpu, NvU32 pid, NvU64 size)
{
    VE_GPU_STATE *pS;

    if (pGpu == NULL || pGpu->gpuInstance >= NV_MAX_DEVICES)
        return;
    pS = &s_veState[pGpu->gpuInstance];
    pS->evictedBytes -= NV_MIN(pS->evictedBytes, size);
    pS->needFree      = 0;
    _vePidAdjust(pS, pid, size, NV_FALSE);
}

//
// GPU suspend/hibernate with state preserved: stop the timer, keep everything
// else (evicted objects stay in system memory, tracked for promotion).
//
void
vidmemEvictSuspend(OBJGPU *pGpu)
{
    VE_GPU_STATE *pS;

    if (pGpu == NULL || pGpu->gpuInstance >= NV_MAX_DEVICES)
        return;
    pS = &s_veState[pGpu->gpuInstance];
    _veQuarantineProcess(pGpu, pS, _veNowNs(), NV_TRUE, NV_FALSE);
    _veCeDestroy(pS);
    pS->bSuspended = NV_TRUE;
    if (pS->pTmrEvent != NULL)
        tmrEventDestroy(GPU_GET_TIMER(pGpu), pS->pTmrEvent);
    pS->pTmrEvent   = NULL;
    pS->bTimerArmed = NV_FALSE;
    pS->bFastTick   = NV_FALSE;
    pS->numChans    = 0;
    NV_PRINTF(LEVEL_ERROR, "vramevict: suspend: timer stopped, %llu MiB stays in system memory\n",
              pS->evictedBytes / VE_MIB);
}

void
vidmemEvictResume(OBJGPU *pGpu)
{
    VE_GPU_STATE *pS;

    if (pGpu == NULL || pGpu->gpuInstance >= NV_MAX_DEVICES)
        return;
    pS = &s_veState[pGpu->gpuInstance];
    pS->bSuspended  = NV_FALSE;
    pS->lastEvictNs = _veNowNs();
    _veArmPromotion(pGpu);
    NV_PRINTF(LEVEL_ERROR, "vramevict: resume: timer re-armed, %llu MiB in system memory to promote when used\n",
              pS->evictedBytes / VE_MIB);
}

void
vidmemEvictTeardown(OBJGPU *pGpu)
{
    VE_GPU_STATE *pS;

    if (pGpu == NULL || pGpu->gpuInstance >= NV_MAX_DEVICES)
        return;
    pS = &s_veState[pGpu->gpuInstance];
    _veQuarantineProcess(pGpu, pS, _veNowNs(), NV_TRUE, NV_FALSE);
    _veCeDestroy(pS);
    if (pS->pTmrEvent != NULL)
        tmrEventDestroy(GPU_GET_TIMER(pGpu), pS->pTmrEvent);
    pS->pTmrEvent    = NULL;
    pS->bTimerArmed  = NV_FALSE;
    {
        NvU32 i = 0;

        while (i < s_veNumRecharge)
        {
            if (s_veRecharge[i].gpuId == pGpu->gpuId)
                _veRechargeRemoveAt(i);
            else
                i++;
        }
    }
    pS->numChans          = 0;
    pS->numPids           = 0;
    pS->bRootPoolCaptured = NV_FALSE;
    pS->evictedBytes = 0;
}

/* ------------------------------------------------------------------------ */
/* Bookkeeping shared by pressure eviction and trimming.                      */
/* ------------------------------------------------------------------------ */

static void
_veNoteEvicted(OBJGPU *pGpu, Memory *pMemory, NvU32 ownerPid, NvU64 size)
{
    memacctReleaseCharge(pMemory->pCharge);
    pMemory->pCharge = NULL;
    _veRechargeForget(pMemory);
    if (pGpu->gpuInstance < NV_MAX_DEVICES)
        _vePidAdjust(&s_veState[pGpu->gpuInstance], ownerPid, size, NV_TRUE);
}

/* ------------------------------------------------------------------------ */
/* Periodic trim (VidMm-like): when VRAM is getting full, move memory of      */
/* processes that have not submitted work for a while to system memory, so   */
/* the next allocation does not have to evict synchronously. Runs every 90 s */
/* below 40 % free and every 5 s below 10 % free.                             */
/* ------------------------------------------------------------------------ */

// Nanoseconds since pid last submitted work (or since its channels were first
// seen); 0 if pid has no channels on this GPU.
static NvU64
_vePidIdleNs(VE_GPU_STATE *pS, NvU32 pid, NvU64 now)
{
    NvU64  last = 0;
    NvBool bAny = NV_FALSE;
    NvU32  i;

    for (i = 0; i < pS->numChans; i++)
    {
        NvU64 t;

        if (pS->chans[i].pid != pid)
            continue;
        bAny = NV_TRUE;
        t = pS->chans[i].lastActiveNs ? pS->chans[i].lastActiveNs : pS->chans[i].firstSeenNs;
        if (t > last)
            last = t;
    }
    return (bAny && now > last) ? now - last : 0;
}

static void
_veTrimPass(NvU32 gpuInstance, void *pArgs)
{
    OBJGPU        *pGpu = gpumgrGetGpu(gpuInstance);
    VE_GPU_STATE  *pS;
    MemoryManager *pMemoryManager;
    Heap          *pHeap;
    PMA           *pPma;
    VE_CAND       *pCands = NULL;
    VE_VICTIM     *pV     = NULL;
    VE_QUIESCE    *pQ     = NULL;
    RmClient     **ppClient;
    NvU64          total = 0;
    NvU64          freeBefore = 0;
    NvU64          freeNow = 0;
    NvU64          target;
    NvU64          trimmed = 0;
    NvU64          now;
    NvBool         bTight;
    NvU32          numCands = 0;
    NvU32          numTrimmed = 0;
    NvU32          numPids = 0;
    NvU32          i;

    if (pGpu == NULL || gpuInstance >= NV_MAX_DEVICES)
        return;
    pS = &s_veState[gpuInstance];
    pS->trimPending = 0;
    pS->lastTrimNs  = _veNowNs();

    if (!FULL_GPU_SANITY_CHECK(pGpu))
        return;
    pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    pHeap          = GPU_GET_HEAP(pGpu);
    pPma           = (pHeap != NULL) ? pHeap->pPmaObject : NULL;
    if (pMemoryManager->pCeUtils == NULL || pPma == NULL)
        return;

    pmaGetTotalMemory(pPma, &total);
    pmaGetFreeMemory(pPma, &freeBefore);
    if (total == 0 || freeBefore * 100 > total * VE_TRIM_START_PCT)
        return;
    bTight = (freeBefore * 100 <= total * VE_TRIM_TIGHT_PCT);
    target = total * VE_TRIM_START_PCT / 100;

    pCands = portMemAllocNonPaged(sizeof(*pCands) * VE_MAX_CANDIDATES);
    pV     = portMemAllocNonPaged(sizeof(*pV));
    pQ     = portMemAllocNonPaged(sizeof(*pQ));
    if (pCands == NULL || pV == NULL || pQ == NULL)
        goto done;
    portMemSet(pQ, 0, sizeof(*pQ));

    if (rmDeviceGpuLocksAcquire(pGpu, GPUS_LOCK_FLAGS_NONE, RM_LOCK_MODULES_MEM) != NV_OK)
        goto done;
    now = _veNowNs();

    for (ppClient = serverutilGetFirstClientUnderLock();
         ppClient != NULL;
         ppClient = serverutilGetNextClientUnderLock(ppClient))
    {
        RmClient     *pRmClient = *ppClient;
        RsClient     *pRsClient = staticCast(pRmClient, RsClient);
        MemoryCharge *pClientCharge = NULL;
        NvU64         idle;
        NvU64         threshold;
        NvU32         firstCand = numCands;
        NvU32         k;
        RS_ITERATOR   it;

        if (_veClientIsKernel(pRsClient) || _veClientHasThirdPartyP2P(pRsClient))
            continue;
        idle = _vePidIdleNs(pS, pRmClient->ProcID, now);
        if (idle < 15ULL * VE_SEC_NS || _veRecentlyResumed(pS, pRmClient->ProcID, now))
            continue;

        it = clientRefIter(pRsClient, NULL, classId(VideoMemory), RS_ITERATE_DESCENDANTS, NV_TRUE);
        while (clientRefIterNext(pRsClient, &it) && numCands < VE_MAX_CANDIDATES)
        {
            Memory *pMemory = dynamicCast(it.pResourceRef->pResource, Memory);

            if (pMemory == NULL)
                continue;
            if (pClientCharge == NULL && pMemory->pCharge != NULL)
                pClientCharge = pMemory->pCharge;
            if (_veIneligibleReason(pGpu, pMemory) == VE_INEL_COUNT)
            {
                pCands[numCands].pMemory      = pMemory;
                pCands[numCands].pProtCharge  = pMemory->pCharge;
                pCands[numCands].bActive      = NV_FALSE;
                pCands[numCands].size         = memdescGetSize(pMemory->pMemDesc);
                pCands[numCands].bDeferredLow = NV_FALSE;
                numCands++;
            }
        }
        if (numCands == firstCand)
            continue;

        // Idle threshold by protection relative to the root: min-protected never, low after 120 s,
        // unprotected after 45 s (15 s when VRAM is nearly full).
        switch (_veProtection(NULL, pClientCharge))
        {
            case MEMACCT_EVICT_MIN:
                threshold = ~0ULL;
                break;
            case MEMACCT_EVICT_LOW:
                threshold = 120ULL * VE_SEC_NS;
                break;
            default:
                threshold = (bTight ? 15ULL : 45ULL) * VE_SEC_NS;
                break;
        }
        if (idle < threshold)
        {
            numCands = firstCand;
            continue;
        }
        for (k = firstCand; k < numCands; k++)
        {
            if (pCands[k].pProtCharge == NULL)
                pCands[k].pProtCharge = pClientCharge;
        }
        numPids++;
    }

    // Largest first: fewest stalls per byte reclaimed.
    for (i = 1; i < numCands; i++)
    {
        VE_CAND c = pCands[i];
        NvU32   k = i;

        while (k > 0 && pCands[k - 1].size < c.size)
        {
            pCands[k] = pCands[k - 1];
            k--;
        }
        pCands[k] = c;
    }

    for (i = 0; i < numCands; i++)
    {
        RmClient *pOwner = dynamicCast(RES_GET_CLIENT(pCands[i].pMemory), RmClient);

        pmaGetFreeMemory(pPma, &freeNow);
        if (freeNow >= target)
            break;

        portMemSet(pV, 0, sizeof(*pV));
        if (_veEvictOne(pGpu, pCands[i].pMemory, pV, pQ) != NV_OK)
            continue;
        _veNoteEvicted(pGpu, pCands[i].pMemory, pOwner ? pOwner->ProcID : 0, pCands[i].size);
        NV_PRINTF(LEVEL_ERROR, "vramevict: trimmed %llu KiB of idle pid %u va 0x%llx\n", pCands[i].size >> 10, pOwner ? pOwner->ProcID : 0, _veFirstVa(pV));
        trimmed += pCands[i].size;
        numTrimmed++;
    }

    _veQuiesceRelease(pGpu, pQ);
    if (trimmed != 0)
    {
        pS->evictedBytes += trimmed;
        pS->needFree      = 0;
        _veArmPromotion(pGpu);
    }
    rmDeviceGpuLocksRelease(pGpu, GPUS_LOCK_FLAGS_NONE, NULL);

    if (numCands != 0)
    {
        pmaGetFreeMemory(pPma, &freeNow);
        NV_PRINTF(LEVEL_ERROR, "vramevict: trim%s: %u idle process(es), %u of %u object(s), %llu MiB to sysmem; free %llu -> %llu MiB of %llu; quiesce %u rpc(s) %llu us\n",
                  bTight ? " (tight)" : "", numPids, numTrimmed, numCands, trimmed / VE_MIB,
                  freeBefore / VE_MIB, freeNow / VE_MIB, total / VE_MIB, pQ->numRpcs, pQ->tNs / 1000);
    }

done:
    portMemFree(pQ);
    portMemFree(pV);
    portMemFree(pCands);
}

static void
_veMaybeQueueTrim(OBJGPU *pGpu, VE_GPU_STATE *pS, NvU64 now)
{
    Heap  *pHeap = GPU_GET_HEAP(pGpu);
    NvU64  total = 0;
    NvU64  freeBytes = 0;
    NvU64  period;

    if (!osVramReclaimEnabled())
        return;
    if (pHeap == NULL || pHeap->pPmaObject == NULL)
        return;
    pmaGetTotalMemory(pHeap->pPmaObject, &total);
    pmaGetFreeMemory(pHeap->pPmaObject, &freeBytes);
    if (total == 0 || freeBytes * 100 > total * VE_TRIM_START_PCT)
        return;
    period = (freeBytes * 100 <= total * VE_TRIM_TIGHT_PCT) ? VE_TRIM_TIGHT_PERIOD_NS : VE_TRIM_PERIOD_NS;
    if (now - pS->lastTrimNs < period)
        return;
    if (portAtomicCompareAndSwapU32(&pS->trimPending, 1, 0))
    {
        if (osQueueWorkItem(pGpu, _veTrimPass, NULL,
                            (OsQueueWorkItemFlags){ .apiLock = WORKITEM_FLAGS_API_LOCK_READ_WRITE,
                                                    .bDropOnUnloadQueueFlush = NV_TRUE }) != NV_OK)
            pS->trimPending = 0;
    }
}

/* ------------------------------------------------------------------------ */
/* Budget: the Vulkan driver computes VK_EXT_memory_budget as RUSD           */
/* pmaMemoryInfo.freePmaMemory plus the process's own usage, with no RM call. */
/* RUSD is one page per GPU shared by all clients, so the bonus is global:    */
/* memory any requester may reclaim under the eviction policy (eligible       */
/* objects of idle processes that are neither min- nor low-protected).        */
/* ------------------------------------------------------------------------ */

#define VE_BUDGET_PERIOD_NS   (1ULL * VE_SEC_NS)
#define VE_BUDGET_HYSTERESIS  (16ULL * VE_MIB)

static volatile NvU64 s_veBudgetBonus[NV_MAX_DEVICES];

NvU64
vidmemEvictBudgetBonus(OBJGPU *pGpu)
{
    if (!osVramReclaimEnabled())
        return 0;
    return (pGpu != NULL && pGpu->gpuInstance < NV_MAX_DEVICES) ? s_veBudgetBonus[pGpu->gpuInstance] : 0;
}

static void
_veBudgetPass(NvU32 gpuInstance, void *pArgs)
{
    OBJGPU       *pGpu = gpumgrGetGpu(gpuInstance);
    VE_GPU_STATE *pS;
    Heap         *pHeap;
    PMA          *pPma;
    RmClient    **ppClient;
    NvU64         bonus = 0;
    NvU64         old;
    NvU64         total = 0;
    NvU64         freeBytes = 0;
    NvU64         now = _veNowNs();
    NvU32         numPids = 0;

    if (pGpu == NULL || gpuInstance >= NV_MAX_DEVICES)
        return;
    pS = &s_veState[gpuInstance];
    pS->budgetPending = 0;
    pS->lastBudgetNs  = now;
    if (!FULL_GPU_SANITY_CHECK(pGpu))
        return;
    pHeap = GPU_GET_HEAP(pGpu);
    pPma  = (pHeap != NULL) ? pHeap->pPmaObject : NULL;
    if (pPma == NULL)
        return;

    for (ppClient = serverutilGetFirstClientUnderLock();
         ppClient != NULL;
         ppClient = serverutilGetNextClientUnderLock(ppClient))
    {
        RmClient     *pRmClient = *ppClient;
        RsClient     *pRsClient = staticCast(pRmClient, RsClient);
        MemoryCharge *pClientCharge = NULL;
        NvU64         eligible = 0;
        RS_ITERATOR   it;

        if (_veClientIsKernel(pRsClient) || _vePidActive(pS, pRmClient->ProcID, now) ||
            _veClientHasThirdPartyP2P(pRsClient))
            continue;

        it = clientRefIter(pRsClient, NULL, classId(VideoMemory), RS_ITERATE_DESCENDANTS, NV_TRUE);
        while (clientRefIterNext(pRsClient, &it))
        {
            Memory *pMemory = dynamicCast(it.pResourceRef->pResource, Memory);

            if (pMemory == NULL)
                continue;
            if (pClientCharge == NULL && pMemory->pCharge != NULL)
                pClientCharge = pMemory->pCharge;
            if (_veIneligibleReason(pGpu, pMemory) == VE_INEL_COUNT)
                eligible += memdescGetSize(pMemory->pMemDesc);
        }
        if (eligible == 0 || _veProtection(NULL, pClientCharge) != MEMACCT_EVICT_ALLOWED)
            continue;
        bonus += eligible;
        numPids++;
    }

    pmaGetTotalMemory(pPma, &total);
    pmaGetFreeMemory(pPma, &freeBytes);
    if (bonus > total - NV_MIN(total, freeBytes))
        bonus = total - NV_MIN(total, freeBytes);

    old = s_veBudgetBonus[gpuInstance];
    if ((bonus > old ? bonus - old : old - bonus) < VE_BUDGET_HYSTERESIS)
        return;
    s_veBudgetBonus[gpuInstance] = bonus;

    // Republish RUSD free memory the way PMA does it (under its lock, through its callback).
    pmaRepublishStats(pPma);

    if ((bonus > old ? bonus - old : old - bonus) >= 256ULL * VE_MIB)
        NV_PRINTF(LEVEL_ERROR, "vramevict: budget: reclaimable %llu MiB from %u idle process(es) (was %llu MiB), free %llu MiB\n",
                  bonus / VE_MIB, numPids, old / VE_MIB, freeBytes / VE_MIB);
}

static void
_veMaybeQueueBudget(OBJGPU *pGpu, VE_GPU_STATE *pS, NvU64 now)
{
    if (now - pS->lastBudgetNs < VE_BUDGET_PERIOD_NS)
        return;
    if (portAtomicCompareAndSwapU32(&pS->budgetPending, 1, 0))
    {
        if (osQueueWorkItem(pGpu, _veBudgetPass, NULL,
                            (OsQueueWorkItemFlags){ .apiLock = WORKITEM_FLAGS_API_LOCK_READ_ONLY,
                                                    .bDropOnUnloadQueueFlush = NV_TRUE }) != NV_OK)
            pS->budgetPending = 0;
    }
}

/* ------------------------------------------------------------------------ */
/* Promote on demand: exporting (every export/import/PRIME path starts with  */
/* an RM dup) or CPU-mapping a system-memory-resident object would hand the  */
/* consumer a SYSMEM object where it expects VRAM (nvkms import fails,       */
/* importers see SYSMEM, mmap on /dev/nvidiaN fails). Called from the dup    */
/* and map-to-CPU API entry points before they take any lock; brings the     */
/* object back synchronously if VRAM allows, otherwise changes nothing.      */
/* ------------------------------------------------------------------------ */

void
vidmemEvictPromoteHandle(NvHandle hClient, NvHandle hObject)
{
    RsClient          *pRsClient = NULL;
    RsResourceRef     *pRef = NULL;
    Memory            *pMemory;
    OBJGPU            *pGpu;
    VE_GPU_STATE      *pS;
    VE_VICTIM         *pV = NULL;
    VE_QUIESCE        *pQ = NULL;
    PMA_ALLOC_INFO    *pInfo = NULL;
    MEMORY_DESCRIPTOR *pOldSys = NULL;
    RmClient          *pOwner;
    Heap              *pHeap;
    NvU64              size;
    NvU64              t0;
    NvU32              i;
    NvBool             bAny = NV_FALSE;
    NvBool             bTookApiLock = NV_FALSE;
    NV_STATUS          status;

    for (i = 0; i < NV_MAX_DEVICES; i++)
        bAny = bAny || (s_veState[i].evictedBytes != 0);
    if (!bAny || rmGpuLocksGetOwnedMask() != 0)
        return;

    //
    // Called either from an API entry point before it takes any lock, or from
    // inside a control that already holds the API lock for writing (the
    // NV0000 OS_UNIX_EXPORT_OBJECT(S)_TO_FD handlers dup internally with
    // RMCTRL_FLAGS_NO_GPUS_LOCK). A read-lock holder must not change object
    // state, so it skips.
    //
    if (rmapiLockIsOwner())
    {
        if (!rmapiLockIsWriteOwner())
            return;
    }
    else
    {
        if (rmapiLockAcquire(RMAPI_LOCK_FLAGS_NONE, RM_LOCK_MODULES_MEM) != NV_OK)
            return;
        bTookApiLock = NV_TRUE;
    }

    if (serverGetClientUnderLock(&g_resServ, hClient, &pRsClient) != NV_OK ||
        clientGetResourceRef(pRsClient, hObject, &pRef) != NV_OK)
        goto unlock_api;
    pMemory = dynamicCast(pRef->pResource, Memory);
    if (pMemory == NULL || dynamicCast(pRef->pResource, VideoMemory) == NULL || pMemory->pGpu == NULL)
        goto unlock_api;
    pGpu = pMemory->pGpu;
    if (pGpu->gpuInstance >= NV_MAX_DEVICES || !_vePromoteEligible(pGpu, pMemory) ||
        GPU_GET_MEMORY_MANAGER(pGpu)->pCeUtils == NULL)
        goto unlock_api;
    pS    = &s_veState[pGpu->gpuInstance];
    pHeap = GPU_GET_HEAP(pGpu);
    if (pHeap == NULL || pHeap->pPmaObject == NULL)
        goto unlock_api;

    pV = portMemAllocNonPaged(sizeof(*pV));
    pQ = portMemAllocNonPaged(sizeof(*pQ));
    if (pV == NULL || pQ == NULL)
        goto unlock_api;
    portMemSet(pV, 0, sizeof(*pV));
    portMemSet(pQ, 0, sizeof(*pQ));
    size = memdescGetSize(pMemory->pMemDesc);
    t0   = _veNowNs();

    status = _vePromoteAlloc(pGpu, pMemory, pV, pHeap->pPmaObject, &pInfo);
    if (status == NV_ERR_NO_MEMORY)
    {
        //
        // Make room the way an allocation by the owner would: the owner is the
        // requester, so idle memory yields and active memory only if the owner
        // outranks it. Without any charged object of the owner its cgroup is
        // unknown; do not evict on its behalf then.
        //
        void *pOwnerPool = memacctChargePool(_veClientCharge(pRsClient));

        if (pOwnerPool != NULL || memacctActiveImplementation() != CGROUP_IMPL_OS)
        {
            if (rmDeviceGpuLocksAcquire(pGpu, GPUS_LOCK_FLAGS_NONE, RM_LOCK_MODULES_MEM) == NV_OK)
            {
                NvU64 freed = vidmemEvictForAlloc(pGpu, pRsClient, size, pOwnerPool);

                rmDeviceGpuLocksRelease(pGpu, GPUS_LOCK_FLAGS_NONE, NULL);
                if (freed != 0)
                {
                    portMemSet(pV, 0, sizeof(*pV));
                    status = _vePromoteAlloc(pGpu, pMemory, pV, pHeap->pPmaObject, &pInfo);
                }
            }
        }
    }
    if (status != NV_OK)
    {
        NV_PRINTF(LEVEL_ERROR, "vramevict: on-demand promote of %llu KiB for export/map: no VRAM (0x%x), left in sysmem\n",
                  size >> 10, status);
        goto unlock_api;
    }

    if (rmDeviceGpuLocksAcquire(pGpu, GPUS_LOCK_FLAGS_NONE, RM_LOCK_MODULES_MEM) != NV_OK)
    {
        vidmemPmaFree(pGpu, pMemory->pHeap, pInfo, 0);
        goto unlock_api;
    }
    pQ->bL2Dirty = NV_TRUE;
    portMemSet(pV, 0, sizeof(*pV));
    status = _vePromoteCommit(pGpu, pMemory, pV, pInfo, pQ, &pOldSys);
    if (status == NV_OK)
    {
        kmemsysCacheOp_HAL(pGpu, GPU_GET_KERNEL_MEMORY_SYSTEM(pGpu), NULL, FB_CACHE_SYSTEM_MEMORY, FB_CACHE_INVALIDATE);
        memdescFree(pOldSys);
        memdescDestroy(pOldSys);
        pOwner = dynamicCast(pRsClient, RmClient);
        _veNotePromoted(pGpu, pS, pMemory, pOwner, size);
    }
    _veQuiesceRelease(pGpu, pQ);
    rmDeviceGpuLocksRelease(pGpu, GPUS_LOCK_FLAGS_NONE, NULL);

    NV_PRINTF(LEVEL_ERROR, "vramevict: on-demand promote of %llu KiB for export/map: %s in %llu us\n",
              size >> 10, status == NV_OK ? "done" : "failed", (_veNowNs() - t0) / 1000);

unlock_api:
    if (bTookApiLock)
        rmapiLockRelease();
    portMemFree(pQ);
    portMemFree(pV);
}
