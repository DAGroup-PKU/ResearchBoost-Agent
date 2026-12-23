#define _GNU_SOURCE
#include <limits.h>
#include "oversub_client.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUstream;
typedef uint64_t CUdeviceptr;

typedef struct { char bytes[16]; } CUuuid;
typedef struct {
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int sharedMemPerBlock;
    int totalConstantMemory;
    int SIMDWidth;
    int memPitch;
    int regsPerBlock;
    int clockRate;
    int textureAlign;
} CUdevprop;

#define CUDA_SUCCESS 0
#define CUDA_ERROR_INVALID_VALUE 1
#define CUDA_ERROR_NOT_INITIALIZED 3
#define CUDA_ERROR_NO_DEVICE 100
#define CUDA_ERROR_INVALID_DEVICE 101
#define CUDA_ERROR_NOT_FOUND 500
#define CUDA_ERROR_UNKNOWN 999

static pthread_mutex_t g_cuda_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_virtual_inited = 0;
static int g_real_inited = 0;
static int g_real_init_rc = CUDA_SUCCESS;
static void *g_real_handle = NULL;
static void *g_self_handle = NULL;
static oversub_lease_state_t g_lease = { .leased = 0, .fd = -1 };

typedef CUresult (*fn_cuInit_t)(unsigned int);
typedef CUresult (*fn_cuGetProcAddress_t)(const char *, void **, int, uint64_t);
typedef CUresult (*fn_cuGetProcAddress_v2_t)(const char *, void **, int, uint64_t, int *);

static void atfork_child_reset(void) {
    /* Child after fork() must close its inherited copy of parent's lease FD (so parent crash still triggers EPOLLHUP)
     * and must NOT assume parent's initialized CUDA state. */
    if (g_lease.fd >= 0) {
        close(g_lease.fd);
    }
    g_lease.leased = 0;
    g_lease.fd = -1;
    g_real_inited = 0;
    g_virtual_inited = 0;
    oversub_reset_cvd_cache();
}

__attribute__((constructor))
static void cuda_wrapper_ctor(void) {
    pthread_atfork(NULL, NULL, atfork_child_reset);
}

__attribute__((destructor))
static void cuda_wrapper_dtor(void) {
    if (g_lease.fd >= 0) {
        oversub_session_release(&g_lease.fd);
    }
}

static void *get_self_handle(void) {
    if (g_self_handle) return g_self_handle;
    Dl_info dli;
    if (dladdr((void *)get_self_handle, &dli) && dli.dli_fname) {
        g_self_handle = dlopen(dli.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
    }
    return g_self_handle;
}

static void *open_real_libcuda_locked(void) {
    if (g_real_handle) return g_real_handle;
    const oversub_gpu_profile_t *prof = oversub_get_profile();
    const char *cands[] = {
        prof->real_libcuda_path,
        "/usr/local/cuda-13.0/compat/libcuda.so.1",
        "/usr/local/cuda/compat/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/lib64/libcuda.so.1",
        NULL
    };
    Dl_info self_dli;
    memset(&self_dli, 0, sizeof(self_dli));
    dladdr((void *)open_real_libcuda_locked, &self_dli);

    for (int i = 0; cands[i]; i++) {
        if (!cands[i][0]) continue;
        if (self_dli.dli_fname) {
            char rp_cand[PATH_MAX], rp_self[PATH_MAX];
            if (strcmp(cands[i], self_dli.dli_fname) == 0) continue;
            if (realpath(cands[i], rp_cand) && realpath(self_dli.dli_fname, rp_self) && strcmp(rp_cand, rp_self) == 0) continue;
        }
        if (access(cands[i], R_OK) != 0) continue;
        void *h = dlopen(cands[i], RTLD_NOW | RTLD_LOCAL);
        if (h) {
            g_real_handle = h;
            return h;
        }
    }
    return NULL;
}

/* Acquire container-cgroup W-GPU lease, compose CUDA_VISIBLE_DEVICES, dlopen real libcuda, call real cuInit(0). */
static CUresult ensure_real_driver_and_lease(void) {
    if (__atomic_load_n(&g_real_inited, __ATOMIC_ACQUIRE)) {
        return g_real_init_rc;
    }
    pthread_mutex_lock(&g_cuda_mu);
    if (g_real_inited) {
        CUresult rc = g_real_init_rc;
        pthread_mutex_unlock(&g_cuda_mu);
        return rc;
    }

    int is_empty = 0;
    int vcount = oversub_get_virtual_device_map(NULL, OVERSUB_MAX_GPUS, &is_empty);
    if (is_empty || vcount <= 0) {
        g_real_init_rc = CUDA_ERROR_NO_DEVICE;
        __atomic_store_n(&g_real_inited, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_cuda_mu);
        return CUDA_ERROR_NO_DEVICE;
    }

    /* Save caller CUDA_VISIBLE_DEVICES so we restore it right after real cuInit(0) (prevents 1G/2G child double-remap!) */
    const char *orig_cvd_env = getenv("CUDA_VISIBLE_DEVICES");
    int had_orig_cvd = (orig_cvd_env != NULL);
    char saved_cvd[256] = {0};
    if (had_orig_cvd) snprintf(saved_cvd, sizeof(saved_cvd), "%s", orig_cvd_env);
    int did_set_cvd = 0;

    /* Acquire container-cgroup W-GPU lease if broker socket exists (fail-closed if broker acquisition fails!) */
    const char *sp = oversub_socket_path();
    if (access(sp, F_OK) == 0) {
        const oversub_gpu_profile_t *prof = oversub_get_profile();
        const char *kind = getenv("OVERSUB_LEASE_KIND");
        if (!kind || !*kind) kind = "auto";
        if (oversub_session_acquire(prof->logical_gpu_count, kind, 1, &g_lease) != 0) {
            pthread_mutex_unlock(&g_cuda_mu);
            return CUDA_ERROR_NO_DEVICE;
        }
        char composed[128] = {0};
        const char *use_host = getenv("OVERSUB_USE_HOST_GPUS");
        const int *src_gpus = (use_host && strcmp(use_host, "1") == 0) ? g_lease.host_gpus : g_lease.gpus;
        if (oversub_compose_cvd(src_gpus, g_lease.num_gpus, composed, sizeof(composed)) > 0) {
            setenv("CUDA_VISIBLE_DEVICES", composed, 1);
            did_set_cvd = 1;
        }
    }

    void *h = open_real_libcuda_locked();
    if (!h) {
        if (did_set_cvd) {
            if (had_orig_cvd) setenv("CUDA_VISIBLE_DEVICES", saved_cvd, 1);
            else unsetenv("CUDA_VISIBLE_DEVICES");
        }
        g_real_init_rc = CUDA_ERROR_NO_DEVICE;
        __atomic_store_n(&g_real_inited, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_cuda_mu);
        return CUDA_ERROR_NO_DEVICE;
    }

    fn_cuInit_t real_init = (fn_cuInit_t)dlsym(h, "cuInit");
    CUresult rc = real_init ? real_init(0) : CUDA_ERROR_NOT_FOUND;
    if (did_set_cvd) {
        if (had_orig_cvd) setenv("CUDA_VISIBLE_DEVICES", saved_cvd, 1);
        else unsetenv("CUDA_VISIBLE_DEVICES");
    }
    g_real_init_rc = rc;
    __atomic_store_n(&g_real_inited, 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_cuda_mu);
    return rc;
}

/* Called by auto-generated cuda_trampolines.S for all non-custom CUDA symbols */
void *oversub_cuda_resolve_slot(const char *name, void **slot) {
    void *cached = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (cached) return cached;
    if (getenv("OVERSUB_CUDA_DEBUG")) {
        fprintf(stderr, "[cuda_wrap] trampoline trigger: %s\n", name);
    }
    if (ensure_real_driver_and_lease() != CUDA_SUCCESS) return NULL;
    void *fn = g_real_handle ? dlsym(g_real_handle, name) : NULL;
    if (fn) __atomic_store_n(slot, fn, __ATOMIC_RELEASE);
    return fn;
}

/* ============================================================================
 * ZERO-LEASE VIRTUAL DISCOVERY FUNCTIONS (answered from /run/gpu-lease/gpu_profile.json)
 * ============================================================================ */

CUresult cuInit(unsigned int Flags) {
    (void)Flags;
    oversub_get_profile();
    (void)oversub_get_virtual_device_map(NULL, OVERSUB_MAX_GPUS, NULL);
    __atomic_store_n(&g_virtual_inited, 1, __ATOMIC_RELEASE);
    return CUDA_SUCCESS;
}

CUresult cuDriverGetVersion(int *driverVersion) {
    if (!driverVersion) return CUDA_ERROR_INVALID_VALUE;
    if (__atomic_load_n(&g_real_inited, __ATOMIC_ACQUIRE) && g_real_handle) {
        typedef CUresult (*fn_t)(int *);
        fn_t f = (fn_t)dlsym(g_real_handle, "cuDriverGetVersion");
        if (f) return f(driverVersion);
    }
    *driverVersion = oversub_get_profile()->cuda_driver_version;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int *count) {
    if (!count) return CUDA_ERROR_INVALID_VALUE;
    if (!__atomic_load_n(&g_virtual_inited, __ATOMIC_ACQUIRE))
        return CUDA_ERROR_NOT_INITIALIZED;
    int is_empty = 0;
    int n = oversub_get_virtual_device_map(NULL, OVERSUB_MAX_GPUS, &is_empty);
    *count = is_empty ? 0 : n;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    if (!__atomic_load_n(&g_virtual_inited, __ATOMIC_ACQUIRE))
        return CUDA_ERROR_NOT_INITIALIZED;
    int is_empty = 0;
    int n = oversub_get_virtual_device_map(NULL, OVERSUB_MAX_GPUS, &is_empty);
    if (is_empty || ordinal < 0 || ordinal >= n) return CUDA_ERROR_INVALID_DEVICE;
    *device = ordinal;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
    if (!name || len <= 0) return CUDA_ERROR_INVALID_VALUE;
    int is_empty = 0;
    int n = oversub_get_virtual_device_map(NULL, OVERSUB_MAX_GPUS, &is_empty);
    if (is_empty || dev < 0 || dev >= n) return CUDA_ERROR_INVALID_DEVICE;
    const oversub_gpu_profile_t *prof = oversub_get_profile();
    snprintf(name, (size_t)len, "%s", prof->name);
    return CUDA_SUCCESS;
}

CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    if (!bytes) return CUDA_ERROR_INVALID_VALUE;
    int is_empty = 0;
    int n = oversub_get_virtual_device_map(NULL, OVERSUB_MAX_GPUS, &is_empty);
    if (is_empty || dev < 0 || dev >= n) return CUDA_ERROR_INVALID_DEVICE;
    *bytes = (size_t)oversub_get_profile()->total_mem_bytes;
    return CUDA_SUCCESS;
}

CUresult cuDeviceTotalMem(unsigned int *bytes, CUdevice dev) {
    if (!bytes) return CUDA_ERROR_INVALID_VALUE;
    size_t sz = 0;
    CUresult rc = cuDeviceTotalMem_v2(&sz, dev);
    if (rc != CUDA_SUCCESS) return rc;
    *bytes = (sz > 0xFFFFFFFFULL) ? 0xFFFFFFFFU : (unsigned int)sz;
    return CUDA_SUCCESS;
}

CUresult cuDeviceComputeCapability(int *major, int *minor, CUdevice dev) {
    if (!major || !minor) return CUDA_ERROR_INVALID_VALUE;
    int is_empty = 0;
    int n = oversub_get_virtual_device_map(NULL, OVERSUB_MAX_GPUS, &is_empty);
    if (is_empty || dev < 0 || dev >= n) return CUDA_ERROR_INVALID_DEVICE;
    const oversub_gpu_profile_t *prof = oversub_get_profile();
    *major = prof->compute_major;
    *minor = prof->compute_minor;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int *pi, int attrib, CUdevice dev) {
    if (!pi) return CUDA_ERROR_INVALID_VALUE;
    int is_empty = 0;
    int n = oversub_get_virtual_device_map(NULL, OVERSUB_MAX_GPUS, &is_empty);
    if (is_empty || dev < 0 || dev >= n) return CUDA_ERROR_INVALID_DEVICE;

    /* If real driver is already initialized, forward directly for 100% attribute fidelity */
    if (__atomic_load_n(&g_real_inited, __ATOMIC_ACQUIRE) && g_real_handle) {
        typedef CUresult (*fn_t)(int *, int, CUdevice);
        fn_t f = (fn_t)dlsym(g_real_handle, "cuDeviceGetAttribute");
        if (f) return f(pi, attrib, dev);
    }

    const oversub_gpu_profile_t *prof = oversub_get_profile();
    switch (attrib) {
        case 1:  *pi = 1024; return CUDA_SUCCESS;                          /* MAX_THREADS_PER_BLOCK */
        case 2:  *pi = 1024; return CUDA_SUCCESS;                          /* MAX_BLOCK_DIM_X */
        case 3:  *pi = 1024; return CUDA_SUCCESS;                          /* MAX_BLOCK_DIM_Y */
        case 4:  *pi = 64; return CUDA_SUCCESS;                            /* MAX_BLOCK_DIM_Z */
        case 5:  *pi = 2147483647; return CUDA_SUCCESS;                    /* MAX_GRID_DIM_X */
        case 6:  *pi = 65535; return CUDA_SUCCESS;                         /* MAX_GRID_DIM_Y */
        case 7:  *pi = 65535; return CUDA_SUCCESS;                         /* MAX_GRID_DIM_Z */
        case 8:  *pi = 49152; return CUDA_SUCCESS;                         /* MAX_SHARED_MEMORY_PER_BLOCK */
        case 9:  *pi = 65536; return CUDA_SUCCESS;                         /* TOTAL_CONSTANT_MEMORY */
        case 10: *pi = 32; return CUDA_SUCCESS;                            /* WARP_SIZE */
        case 12: *pi = 65536; return CUDA_SUCCESS;                         /* MAX_REGISTERS_PER_BLOCK */
        case 13: *pi = prof->clock_rate_khz; return CUDA_SUCCESS;          /* CLOCK_RATE */
        case 16: *pi = prof->multi_processor_count; return CUDA_SUCCESS;   /* MULTIPROCESSOR_COUNT */
        case 17: *pi = 0; return CUDA_SUCCESS;                             /* KERNEL_EXEC_TIMEOUT */
        case 18: *pi = 0; return CUDA_SUCCESS;                             /* INTEGRATED */
        case 19: *pi = 1; return CUDA_SUCCESS;                             /* CAN_MAP_HOST_MEMORY */
        case 20: *pi = 0; return CUDA_SUCCESS;                             /* COMPUTE_MODE (DEFAULT) */
        case 31: *pi = 1; return CUDA_SUCCESS;                             /* CONCURRENT_KERNELS */
        case 32: *pi = 1; return CUDA_SUCCESS;                             /* ECC_ENABLED */
        case 33: *pi = 0x10 + dev; return CUDA_SUCCESS;                    /* PCI_BUS_ID (virtual) */
        case 34: *pi = 0; return CUDA_SUCCESS;                             /* PCI_DEVICE_ID */
        case 35: *pi = 0; return CUDA_SUCCESS;                             /* TCC_DRIVER */
        case 36: *pi = prof->mem_clock_rate_khz; return CUDA_SUCCESS;      /* MEMORY_CLOCK_RATE */
        case 37: *pi = prof->bus_width_bits; return CUDA_SUCCESS;          /* GLOBAL_MEMORY_BUS_WIDTH */
        case 38: *pi = prof->l2_cache_bytes; return CUDA_SUCCESS;          /* L2_CACHE_SIZE */
        case 39: *pi = (prof->compute_major >= 9) ? 2048 : 1536; return CUDA_SUCCESS; /* MAX_THREADS_PER_MULTIPROCESSOR */
        case 40: *pi = 2; return CUDA_SUCCESS;                             /* ASYNC_ENGINE_COUNT */
        case 41: *pi = 1; return CUDA_SUCCESS;                             /* UNIFIED_ADDRESSING */
        case 50: *pi = 0; return CUDA_SUCCESS;                             /* PCI_DOMAIN_ID */
        case 75: *pi = prof->compute_major; return CUDA_SUCCESS;           /* COMPUTE_CAPABILITY_MAJOR */
        case 76: *pi = prof->compute_minor; return CUDA_SUCCESS;           /* COMPUTE_CAPABILITY_MINOR */
        case 81: *pi = (prof->compute_major >= 9) ? 233472 : 101376; return CUDA_SUCCESS; /* MAX_SHARED_MEMORY_PER_MULTIPROCESSOR */
        case 82: *pi = 65536; return CUDA_SUCCESS;                         /* MAX_REGISTERS_PER_MULTIPROCESSOR */
        case 83: *pi = 1; return CUDA_SUCCESS;                             /* MANAGED_MEMORY */
        case 84: *pi = 0; return CUDA_SUCCESS;                             /* MULTI_GPU_BOARD */
        case 95: *pi = 1; return CUDA_SUCCESS;                             /* COOPERATIVE_LAUNCH */
        case 97: *pi = (prof->compute_major >= 9) ? 232448 : 101376; return CUDA_SUCCESS; /* MAX_SHARED_MEMORY_PER_BLOCK_OPTIN */
        case 102: *pi = 1; return CUDA_SUCCESS;                            /* VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED */
        case 115: *pi = 1; return CUDA_SUCCESS;                            /* MEMORY_POOLS_SUPPORTED */
        case 120: *pi = (prof->compute_major >= 9) ? 1 : 0; return CUDA_SUCCESS; /* CLUSTER_LAUNCH */
        default:
            /* Serve conservative 0 for unknown attributes during unleased discovery (no lease!) */
            *pi = 0;
            return CUDA_SUCCESS;
    }
}

CUresult cuDeviceGetProperties(CUdevprop *prop, CUdevice dev) {
    if (!prop) return CUDA_ERROR_INVALID_VALUE;
    int is_empty = 0;
    int n = oversub_get_virtual_device_map(NULL, OVERSUB_MAX_GPUS, &is_empty);
    if (is_empty || dev < 0 || dev >= n) return CUDA_ERROR_INVALID_DEVICE;
    memset(prop, 0, sizeof(*prop));
    prop->maxThreadsPerBlock = 1024;
    prop->maxThreadsDim[0] = 1024; prop->maxThreadsDim[1] = 1024; prop->maxThreadsDim[2] = 64;
    prop->maxGridSize[0] = 2147483647; prop->maxGridSize[1] = 65535; prop->maxGridSize[2] = 65535;
    prop->sharedMemPerBlock = 49152;
    prop->totalConstantMemory = 65536;
    prop->SIMDWidth = 32;
    prop->memPitch = 2147483647;
    prop->regsPerBlock = 65536;
    prop->clockRate = oversub_get_profile()->clock_rate_khz;
    prop->textureAlign = 512;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetCurrent(CUcontext *pctx) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    if (!__atomic_load_n(&g_real_inited, __ATOMIC_ACQUIRE)) {
        *pctx = NULL;
        return CUDA_SUCCESS;
    }
    typedef CUresult (*fn_t)(CUcontext *);
    fn_t f = g_real_handle ? (fn_t)dlsym(g_real_handle, "cuCtxGetCurrent") : NULL;
    if (!f) { *pctx = NULL; return CUDA_SUCCESS; }
    return f(pctx);
}

CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags, int *active) {
    int is_empty = 0;
    int n = oversub_get_virtual_device_map(NULL, OVERSUB_MAX_GPUS, &is_empty);
    if (is_empty || dev < 0 || dev >= n) return CUDA_ERROR_INVALID_DEVICE;
    if (!__atomic_load_n(&g_real_inited, __ATOMIC_ACQUIRE)) {
        if (flags) *flags = 0;
        if (active) *active = 0;
        return CUDA_SUCCESS;
    }
    typedef CUresult (*fn_t)(CUdevice, unsigned int *, int *);
    fn_t f = g_real_handle ? (fn_t)dlsym(g_real_handle, "cuDevicePrimaryCtxGetState") : NULL;
    return f ? f(dev, flags, active) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuGetErrorName(CUresult error, const char **pStr) {
    if (!pStr) return CUDA_ERROR_INVALID_VALUE;
    if (__atomic_load_n(&g_real_inited, __ATOMIC_ACQUIRE) && g_real_handle) {
        typedef CUresult (*fn_t)(CUresult, const char **);
        fn_t f = (fn_t)dlsym(g_real_handle, "cuGetErrorName");
        if (f) return f(error, pStr);
    }
    switch (error) {
        case CUDA_SUCCESS: *pStr = "CUDA_SUCCESS"; break;
        case CUDA_ERROR_INVALID_VALUE: *pStr = "CUDA_ERROR_INVALID_VALUE"; break;
        case CUDA_ERROR_NOT_INITIALIZED: *pStr = "CUDA_ERROR_NOT_INITIALIZED"; break;
        case CUDA_ERROR_NO_DEVICE: *pStr = "CUDA_ERROR_NO_DEVICE"; break;
        case CUDA_ERROR_INVALID_DEVICE: *pStr = "CUDA_ERROR_INVALID_DEVICE"; break;
        case CUDA_ERROR_NOT_FOUND: *pStr = "CUDA_ERROR_NOT_FOUND"; break;
        default: *pStr = "CUDA_ERROR_UNKNOWN"; break;
    }
    return CUDA_SUCCESS;
}

CUresult cuGetErrorString(CUresult error, const char **pStr) {
    return cuGetErrorName(error, pStr);
}

/* Zero-lease cuModuleGetLoadingMode: return CU_MODULE_LAZY_LOADING (2) without real cuInit or lease */
CUresult cuModuleGetLoadingMode(int *mode) {
    if (!mode) return CUDA_ERROR_INVALID_VALUE;
    if (__atomic_load_n(&g_real_inited, __ATOMIC_ACQUIRE) && g_real_handle) {
        typedef CUresult (*fn_t)(int *);
        fn_t f = (fn_t)dlsym(g_real_handle, "cuModuleGetLoadingMode");
        if (f) return f(mode);
    }
    *mode = 2; /* CU_MODULE_LAZY_LOADING */
    return CUDA_SUCCESS;
}

/* cuGetExportTable: libcudart fetches driver export tables during CUDA Runtime initialization.
 * - If CUDA_VISIBLE_DEVICES="" (0 devices), initialize real driver with 0 broker lease so libcudart
 *   cleanly reports 0 devices (no Error 500 warning, 0 lease).
 * - Otherwise acquire the container-cgroup W-GPU lease and initialize real driver once (pthread-safe). */
CUresult cuGetExportTable(const void **ppExportTable, const CUuuid *pExportTableId) {
    if (!ppExportTable || !pExportTableId) return CUDA_ERROR_INVALID_VALUE;
    int is_empty = 0;
    int vcount = oversub_get_virtual_device_map(NULL, OVERSUB_MAX_GPUS, &is_empty);
    if (is_empty || vcount <= 0) {
        pthread_mutex_lock(&g_cuda_mu);
        void *h = open_real_libcuda_locked();
        if (h && !g_real_inited) {
            fn_cuInit_t real_init = (fn_cuInit_t)dlsym(h, "cuInit");
            if (real_init) (void)real_init(0);
            g_real_init_rc = CUDA_ERROR_NO_DEVICE;
            __atomic_store_n(&g_real_inited, 1, __ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&g_cuda_mu);
        if (!h) return CUDA_ERROR_NO_DEVICE;
        typedef CUresult (*fn_t)(const void **, const CUuuid *);
        fn_t f = (fn_t)dlsym(h, "cuGetExportTable");
        return f ? f(ppExportTable, pExportTableId) : CUDA_ERROR_NOT_FOUND;
    }
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(const void **, const CUuuid *);
    fn_t f = g_real_handle ? (fn_t)dlsym(g_real_handle, "cuGetExportTable") : NULL;
    return f ? f(ppExportTable, pExportTableId) : CUDA_ERROR_NOT_FOUND;
}

/* Zero-lease cuGetProcAddress(_v2): returns our wrapper/trampoline symbols WITHOUT acquiring a lease! */
CUresult cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *symbolStatus);
CUresult cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags);

/* Symbols present only in CUDA 13.0+ (580+) drivers, absent on 570.x hosts. */
static int is_cuda13_only_symbol(const char *sym) {
    static const char *const kCuda13Only[] = {
        "cuCtxGetDevice_v2",
        "cuCtxSynchronize_v2",
        "cuDeviceGetHostAtomicCapabilities",
        "cuDeviceGetP2PAtomicCapabilities",
        "cuGreenCtxGetId",
        "cuLogsCurrent",
        "cuLogsDumpToFile",
        "cuLogsDumpToMemory",
        "cuLogsRegisterCallback",
        "cuLogsUnregisterCallback",
        "cuMemDiscardAndPrefetchBatchAsync",
        "cuMemDiscardAndPrefetchBatchAsync_ptsz",
        "cuMemDiscardBatchAsync",
        "cuMemDiscardBatchAsync_ptsz",
        "cuMemGetDefaultMemPool",
        "cuMemGetMemPool",
        "cuMemPrefetchBatchAsync",
        "cuMemPrefetchBatchAsync_ptsz",
        "cuMemSetMemPool",
        "cuMemcpy3DBatchAsync_v2",
        "cuMemcpy3DBatchAsync_v2_ptsz",
        "cuMemcpyBatchAsync_v2",
        "cuMemcpyBatchAsync_v2_ptsz",
        NULL
    };
    for (int i = 0; kCuda13Only[i]; i++) {
        if (strcmp(sym, kCuda13Only[i]) == 0) return 1;
    }
    return 0;
}

static void *resolve_zero_lease_symbol(const char *symbol, int cudaVersion) {
    if (strcmp(symbol, "cuInit") == 0) return (void *)cuInit;
    if (strcmp(symbol, "cuDriverGetVersion") == 0) return (void *)cuDriverGetVersion;
    if (strcmp(symbol, "cuDeviceGetCount") == 0) return (void *)cuDeviceGetCount;
    if (strcmp(symbol, "cuDeviceGet") == 0) return (void *)cuDeviceGet;
    if (strcmp(symbol, "cuDeviceGetName") == 0) return (void *)cuDeviceGetName;
    if (strcmp(symbol, "cuDeviceTotalMem") == 0)
        return (cudaVersion >= 3020) ? (void *)cuDeviceTotalMem_v2 : (void *)cuDeviceTotalMem;
    if (strcmp(symbol, "cuDeviceTotalMem_v2") == 0) return (void *)cuDeviceTotalMem_v2;
    if (strcmp(symbol, "cuDeviceComputeCapability") == 0) return (void *)cuDeviceComputeCapability;
    if (strcmp(symbol, "cuDeviceGetAttribute") == 0) return (void *)cuDeviceGetAttribute;
    if (strcmp(symbol, "cuDeviceGetProperties") == 0) return (void *)cuDeviceGetProperties;
    if (strcmp(symbol, "cuCtxGetCurrent") == 0) return (void *)cuCtxGetCurrent;
    if (strcmp(symbol, "cuDevicePrimaryCtxGetState") == 0) return (void *)cuDevicePrimaryCtxGetState;
    if (strcmp(symbol, "cuGetErrorName") == 0) return (void *)cuGetErrorName;
    if (strcmp(symbol, "cuGetErrorString") == 0) return (void *)cuGetErrorString;
    if (strcmp(symbol, "cuModuleGetLoadingMode") == 0) return (void *)cuModuleGetLoadingMode;
    if (strcmp(symbol, "cuGetExportTable") == 0) return (void *)cuGetExportTable;
    if (strcmp(symbol, "cuGetProcAddress") == 0)
        return (cudaVersion >= 12000) ? (void *)cuGetProcAddress_v2 : (void *)cuGetProcAddress;
    if (strcmp(symbol, "cuGetProcAddress_v2") == 0) return (void *)cuGetProcAddress_v2;
    return NULL;
}

static void *dlsym_self_checked(void *self, const char *cand, int allow_cuda13) {
    if (!allow_cuda13 && is_cuda13_only_symbol(cand)) return NULL;
    return dlsym(self, cand);
}

static void *resolve_self_versioned(const char *symbol, int cudaVersion, uint64_t flags) {
    void *self = get_self_handle();
    if (!self || !symbol || !symbol[0]) return NULL;
    const oversub_gpu_profile_t *prof = oversub_get_profile();
    int allow_cuda13 = (prof->cuda_driver_version >= 13000) && (cudaVersion >= 13000);
    char cand[256];

    /* Per-thread default stream (CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM = 1 << 1) */
    if (flags & 2ULL) {
        snprintf(cand, sizeof(cand), "%s_v2_ptsz", symbol);
        void *p = dlsym_self_checked(self, cand, allow_cuda13);
        if (p) return p;
        snprintf(cand, sizeof(cand), "%s_ptsz", symbol);
        p = dlsym_self_checked(self, cand, allow_cuda13);
        if (p) return p;
        snprintf(cand, sizeof(cand), "%s_v2_ptds", symbol);
        p = dlsym_self_checked(self, cand, allow_cuda13);
        if (p) return p;
        snprintf(cand, sizeof(cand), "%s_ptds", symbol);
        p = dlsym_self_checked(self, cand, allow_cuda13);
        if (p) return p;
    }

    /* Explicit ABI-changing symbols whose _v2/_v3/_v4 mappings differ from generic version cutoffs */
    if (strcmp(symbol, "cuCtxCreate") == 0) {
        if (cudaVersion >= 12050) return dlsym_self_checked(self, "cuCtxCreate_v4", allow_cuda13);
        if (cudaVersion >= 3020) return dlsym_self_checked(self, "cuCtxCreate_v2", allow_cuda13);
        return dlsym_self_checked(self, "cuCtxCreate", allow_cuda13);
    }
    if (strcmp(symbol, "cuGraphInstantiate") == 0) {
        if (cudaVersion >= 12000) {
            void *p = dlsym_self_checked(self, (flags & 2ULL) ? "cuGraphInstantiateWithFlags_ptsz" : "cuGraphInstantiateWithFlags", allow_cuda13);
            if (p) return p;
        }
        if (cudaVersion >= 11000) return dlsym_self_checked(self, "cuGraphInstantiate_v2", allow_cuda13);
        return dlsym_self_checked(self, "cuGraphInstantiate", allow_cuda13);
    }
    if (strcmp(symbol, "cuStreamGetCtx") == 0) {
        if (cudaVersion >= 12050) {
            void *p = dlsym_self_checked(self, (flags & 2ULL) ? "cuStreamGetCtx_v2_ptsz" : "cuStreamGetCtx_v2", allow_cuda13);
            if (p) return p;
        }
        return dlsym_self_checked(self, (flags & 2ULL) ? "cuStreamGetCtx_ptsz" : "cuStreamGetCtx", allow_cuda13);
    }

    if (cudaVersion >= 12050) {
        snprintf(cand, sizeof(cand), "%s_v4", symbol);
        void *p4 = dlsym_self_checked(self, cand, allow_cuda13);
        if (p4) return p4;
    }
    if (cudaVersion >= 11040) {
        if (strcmp(symbol, "cuDeviceGetUuid") == 0) {
            void *p = dlsym_self_checked(self, "cuDeviceGetUuid_v2", allow_cuda13);
            if (p) return p;
        }
        snprintf(cand, sizeof(cand), "%s_v3", symbol);
        void *p3 = dlsym_self_checked(self, cand, allow_cuda13);
        if (p3) return p3;
    }
    if (cudaVersion >= 3020) {
        snprintf(cand, sizeof(cand), "%s_v2", symbol);
        void *p2 = dlsym_self_checked(self, cand, allow_cuda13);
        if (p2) return p2;
    }
    return dlsym_self_checked(self, symbol, allow_cuda13);
}

CUresult cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *symbolStatus) {
    if (!symbol || !pfn) return CUDA_ERROR_INVALID_VALUE;
    /* libcudart probes cuGetProcAddress_v2("", 0, 0) during cudaGetDeviceCount(): answer with 0 lease! */
    if (symbol[0] == '\0') {
        *pfn = NULL;
        if (symbolStatus) *symbolStatus = 1; /* CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND */
        return CUDA_ERROR_NOT_FOUND;
    }
    if (getenv("OVERSUB_CUDA_DEBUG")) {
        fprintf(stderr, "[cuda_wrap] cuGetProcAddress_v2(%s, ver=%d, flags=%llu, real=%d)\n",
                symbol, cudaVersion, (unsigned long long)flags, __atomic_load_n(&g_real_inited, __ATOMIC_ACQUIRE));
    }
    /* 1. Always serve our zero-lease virtual discovery & meta wrappers directly */
    void *zfn = resolve_zero_lease_symbol(symbol, cudaVersion);
    if (zfn) {
        *pfn = zfn;
        if (symbolStatus) *symbolStatus = 0; /* CU_GET_PROC_ADDRESS_SUCCESS */
        return CUDA_SUCCESS;
    }
    /* 2. Once real driver is initialized and lease is held, delegate directly to real cuGetProcAddress_v2
     *    for 100% native driver ABI & symbol version fidelity (fixes NCCL/PyTorch CUDA 12 vs 13 probes!). */
    if (__atomic_load_n(&g_real_inited, __ATOMIC_ACQUIRE) && g_real_handle) {
        fn_cuGetProcAddress_v2_t f2 = (fn_cuGetProcAddress_v2_t)dlsym(g_real_handle, "cuGetProcAddress_v2");
        if (f2) return f2(symbol, pfn, cudaVersion, flags, symbolStatus);
        *pfn = dlsym(g_real_handle, symbol);
        if (symbolStatus) *symbolStatus = *pfn ? 0 : 1;
        return *pfn ? CUDA_SUCCESS : CUDA_ERROR_NOT_FOUND;
    }
    /* 3. Pre-lease probe: return version-checked trampoline (never handing out CUDA-13-only symbols on 570.x) */
    void *fn = resolve_self_versioned(symbol, cudaVersion, flags);
    if (fn) {
        *pfn = fn;
        if (symbolStatus) *symbolStatus = 0; /* CU_GET_PROC_ADDRESS_SUCCESS */
        return CUDA_SUCCESS;
    }
    if (getenv("OVERSUB_CUDA_DEBUG")) {
        fprintf(stderr, "[cuda_wrap] cuGetProcAddress_v2 MISS -> NOT_FOUND (0 lease): %s\n", symbol);
    }
    *pfn = NULL;
    if (symbolStatus) *symbolStatus = 1;
    return CUDA_ERROR_NOT_FOUND;
}

CUresult cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags) {
    return cuGetProcAddress_v2(symbol, pfn, cudaVersion, flags, NULL);
}

/* ============================================================================
 * LEASE-TRIGGERING COMPUTE / CONTEXT / PHYSICAL-ID INTERCEPTORS
 * ============================================================================ */

CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUcontext *, CUdevice);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuDevicePrimaryCtxRetain");
    return f ? f(pctx, dev) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuCtxCreate(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUcontext *, unsigned int, CUdevice);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuCtxCreate");
    return f ? f(pctx, flags, dev) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUcontext *, unsigned int, CUdevice);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuCtxCreate_v2");
    return f ? f(pctx, flags, dev) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuCtxCreate_v3(CUcontext *pctx, void *paramsArray, int numParams, unsigned int flags, CUdevice dev) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUcontext *, void *, int, unsigned int, CUdevice);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuCtxCreate_v3");
    return f ? f(pctx, paramsArray, numParams, flags, dev) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuCtxCreate_v4(CUcontext *pctx, void *ctxCreateParams, unsigned int flags, CUdevice dev) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUcontext *, void *, unsigned int, CUdevice);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuCtxCreate_v4");
    return f ? f(pctx, ctxCreateParams, flags, dev) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuMemAlloc(unsigned int *dptr, unsigned int bytesize) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(unsigned int *, unsigned int);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuMemAlloc");
    return f ? f(dptr, bytesize) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUdeviceptr *, size_t);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuMemAlloc_v2");
    return f ? f(dptr, bytesize) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuMemAllocManaged(CUdeviceptr *dptr, size_t bytesize, unsigned int flags) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUdeviceptr *, size_t, unsigned int);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuMemAllocManaged");
    return f ? f(dptr, bytesize, flags) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuMemAllocPitch_v2(CUdeviceptr *dptr, size_t *pPitch, size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuMemAllocPitch_v2");
    return f ? f(dptr, pPitch, WidthInBytes, Height, ElementSizeBytes) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuMemAllocAsync(CUdeviceptr *dptr, size_t bytesize, CUstream hStream) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUdeviceptr *, size_t, CUstream);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuMemAllocAsync");
    return f ? f(dptr, bytesize, hStream) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuModuleLoad(CUmodule *module, const char *fname) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUmodule *, const char *);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuModuleLoad");
    return f ? f(module, fname) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuModuleLoadData(CUmodule *module, const void *image) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUmodule *, const void *);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuModuleLoadData");
    return f ? f(module, image) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuModuleLoadDataEx(CUmodule *module, const void *image, unsigned int numOptions, void *options, void **optionValues) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUmodule *, const void *, unsigned int, void *, void **);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuModuleLoadDataEx");
    return f ? f(module, image, numOptions, options, optionValues) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuModuleLoadFatBinary(CUmodule *module, const void *fatCubin) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUmodule *, const void *);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuModuleLoadFatBinary");
    return f ? f(module, fatCubin) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(char *, int, CUdevice);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuDeviceGetPCIBusId");
    return f ? f(pciBusId, len, dev) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuDeviceGetUuid(CUuuid *uuid, CUdevice dev) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUuuid *, CUdevice);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuDeviceGetUuid");
    return f ? f(uuid, dev) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuDeviceGetUuid_v2(CUuuid *uuid, CUdevice dev) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUuuid *, CUdevice);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuDeviceGetUuid_v2");
    return f ? f(uuid, dev) : CUDA_ERROR_NOT_FOUND;
}

CUresult cuDeviceGetByPCIBusId(CUdevice *dev, const char *pciBusId) {
    CUresult rc = ensure_real_driver_and_lease();
    if (rc != CUDA_SUCCESS) return rc;
    typedef CUresult (*fn_t)(CUdevice *, const char *);
    fn_t f = (fn_t)dlsym(g_real_handle, "cuDeviceGetByPCIBusId");
    return f ? f(dev, pciBusId) : CUDA_ERROR_NOT_FOUND;
}
