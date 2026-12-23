#define _GNU_SOURCE
#include "oversub_client.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef int nvmlReturn_t;
typedef void *nvmlDevice_t;

#define NVML_SUCCESS 0
#define NVML_ERROR_UNINITIALIZED 1
#define NVML_ERROR_INVALID_ARGUMENT 2
#define NVML_ERROR_NOT_SUPPORTED 3
#define NVML_ERROR_NOT_FOUND 6
#define NVML_ERROR_INSUFFICIENT_SIZE 7
#define NVML_ERROR_UNKNOWN 999

#define VIRT_TAG 0x4F56530000000000ULL
#define IS_VIRT_DEV(d) ((((uintptr_t)(d)) & 0xFFFFFFFFFFFFFF00ULL) == VIRT_TAG)
#define VIRT_DEV_IDX(d) ((unsigned int)(((uintptr_t)(d)) & 0xFFU))
#define MAKE_VIRT_DEV(i) ((nvmlDevice_t)(uintptr_t)(VIRT_TAG | ((unsigned int)(i) & 0xFFU)))

typedef struct {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;

typedef struct {
    unsigned int version;
    unsigned long long total;
    unsigned long long reserved;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_v2_t;

typedef struct {
    unsigned int gpu;
    unsigned int memory;
} nvmlUtilization_t;

typedef struct {
    char busIdLegacy[16];
    unsigned int domain;
    unsigned int bus;
    unsigned int device;
    unsigned int pciDeviceId;
    unsigned int pciSubSystemId;
    char busId[32];
} nvmlPciInfo_t;

typedef struct {
    unsigned long long bar1Total;
    unsigned long long bar1Free;
    unsigned long long bar1Used;
} nvmlBAR1Memory_t;

static pthread_mutex_t g_nvml_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_inited = 0;
static int g_is_leased = 0;
static int g_granted_count = 0;
static int g_granted_gpus[OVERSUB_MAX_GPUS];
static void *g_real_nvml = NULL;
static int g_real_inited = 0;
static nvmlDevice_t g_real_handles[OVERSUB_MAX_GPUS];

static void nvml_atfork_child_reset(void) {
    g_inited = 0;
    g_is_leased = 0;
    g_granted_count = 0;
    g_real_inited = 0;
    memset(g_real_handles, 0, sizeof(g_real_handles));
    oversub_reset_cvd_cache();
}

__attribute__((constructor))
static void nvml_wrapper_ctor(void) {
    pthread_atfork(NULL, NULL, nvml_atfork_child_reset);
}

static void *open_real_nvml_locked(void) {
    if (g_real_nvml) return g_real_nvml;
    const oversub_gpu_profile_t *prof = oversub_get_profile();
    const char *cands[] = {
        prof->real_libnvml_path,
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.570.148.08",
        "/lib64/libnvidia-ml.so.570.148.08",
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
        "/lib64/libnvidia-ml.so.1",
        NULL
    };
    Dl_info self_dli;
    memset(&self_dli, 0, sizeof(self_dli));
    dladdr((void *)open_real_nvml_locked, &self_dli);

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
            g_real_nvml = h;
            return h;
        }
    }
    return NULL;
}

static nvmlReturn_t do_init_internal(unsigned int flags, int with_flags) {
    pthread_mutex_lock(&g_nvml_mu);
    oversub_get_profile();
    /* Real NVML reference-counts nvmlInit / nvmlShutdown (nested @with_nvml_context in vLLM!).
     * On nested init while already initialized and leased, preserve active real handles and just bump refcount. */
    if (g_inited > 0 && g_is_leased && g_real_inited && g_granted_count > 0) {
        g_inited++;
        pthread_mutex_unlock(&g_nvml_mu);
        return NVML_SUCCESS;
    }
    g_is_leased = 0;
    g_granted_count = 0;
    memset(g_real_handles, 0, sizeof(g_real_handles));

    /* Non-blocking peek: acquires 0 lease! */
    oversub_lease_state_t st;
    if (oversub_peek_state(&st) == 0 && st.leased && st.num_gpus > 0) {
        void *h = open_real_nvml_locked();
        if (h) {
            nvmlReturn_t rc = NVML_SUCCESS;
            if (!g_real_inited) {
                if (with_flags) {
                    typedef nvmlReturn_t (*fn_t)(unsigned int);
                    fn_t f = (fn_t)dlsym(h, "nvmlInitWithFlags");
                    rc = f ? f(flags) : NVML_ERROR_NOT_SUPPORTED;
                } else {
                    typedef nvmlReturn_t (*fn_t)(void);
                    fn_t f = (fn_t)dlsym(h, "nvmlInit_v2");
                    if (!f) f = (fn_t)dlsym(h, "nvmlInit");
                    rc = f ? f() : NVML_ERROR_NOT_SUPPORTED;
                }
                if (rc == NVML_SUCCESS) g_real_inited = 1;
            }
            if (g_real_inited) {
                typedef nvmlReturn_t (*fn_cnt_t)(unsigned int *);
                typedef nvmlReturn_t (*fn_h_t)(unsigned int, nvmlDevice_t *);
                fn_cnt_t fcnt = (fn_cnt_t)dlsym(h, "nvmlDeviceGetCount_v2");
                fn_h_t fh = (fn_h_t)dlsym(h, "nvmlDeviceGetHandleByIndex_v2");
                unsigned int real_cnt = 0;
                if (fcnt && fh && fcnt(&real_cnt) == NVML_SUCCESS && real_cnt > 0) {
                    /* Inside shimmed containers, st.gpus already gives container-local ordinals; use host_gpus only on bare host */
                    const char *uh_env = getenv("OVERSUB_USE_HOST_GPUS");
                    int in_shimmed_ctr = (access("/etc/oversub-real-libs.conf", F_OK) == 0) || (access("/.dockerenv", F_OK) == 0);
                    int use_host = (uh_env && strcmp(uh_env, "1") == 0) ? 1 : (!in_shimmed_ctr);
                    if (use_host) {
                        for (int i = 0; i < st.num_gpus; i++) {
                            if ((unsigned int)st.host_gpus[i] >= real_cnt) { use_host = 0; break; }
                        }
                    }
                    int mapped = 0;
                    for (int i = 0; i < st.num_gpus && i < OVERSUB_MAX_GPUS; i++) {
                        unsigned int target_idx = (unsigned int)(use_host ? st.host_gpus[i] : st.gpus[i]);
                        if (target_idx < real_cnt && fh(target_idx, &g_real_handles[mapped]) == NVML_SUCCESS) {
                            g_granted_gpus[mapped] = (int)target_idx;
                            mapped++;
                        }
                    }
                    if (mapped > 0) {
                        g_granted_count = mapped;
                        g_is_leased = 1;
                    }
                }
            }
        }
    }

    g_inited++;
    pthread_mutex_unlock(&g_nvml_mu);
    return NVML_SUCCESS;
}

/* Called by nvml_trampolines.S for all non-custom NVML symbols */
void *oversub_nvml_resolve_slot(const char *name, void **slot) {
    /* When unleased, NEVER open real NVML (prevents neighbor leakage or driver init)!
     * Returning NULL makes the trampoline cleanly return NVML_ERROR_NOT_SUPPORTED (3). */
    if (!g_is_leased || !g_real_nvml) {
        if (getenv("OVERSUB_NVML_DEBUG")) {
            fprintf(stderr, "[nvml_wrap] unleased fallback -> NOT_SUPPORTED: %s\n", name);
        }
        return NULL;
    }
    void *cached = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (cached) return cached;
    void *fn = dlsym(g_real_nvml, name);
    if (fn) __atomic_store_n(slot, fn, __ATOMIC_RELEASE);
    return fn;
}

/* nvidia-smi calls nvmlInternalGetExportTable during version handshake; forward safely or check GUID */
nvmlReturn_t nvmlInternalGetExportTable(const void **ppExportTable, const void *pExportTableId) {
    if (getenv("OVERSUB_NVML_DEBUG")) {
        const unsigned char *g = (const unsigned char *)pExportTableId;
        fprintf(stderr, "[nvml_wrap] nvmlInternalGetExportTable guid=%02x%02x%02x%02x-%02x%02x-%02x%02x\n",
                g ? g[0] : 0, g ? g[1] : 0, g ? g[2] : 0, g ? g[3] : 0,
                g ? g[4] : 0, g ? g[5] : 0, g ? g[6] : 0, g ? g[7] : 0);
    }
    pthread_mutex_lock(&g_nvml_mu);
    void *h = open_real_nvml_locked();
    pthread_mutex_unlock(&g_nvml_mu);
    if (!h) return NVML_ERROR_NOT_SUPPORTED;
    typedef nvmlReturn_t (*fn_t)(const void **, const void *);
    fn_t f = (fn_t)dlsym(h, "nvmlInternalGetExportTable");
    return f ? f(ppExportTable, pExportTableId) : NVML_ERROR_NOT_SUPPORTED;
}

/* Note: when leased, nvmlDeviceGetHandleByIndex_v2 returns REAL nvmlDevice_t directly so ALL ~350
 * trampolined NVML functions (temperature, clocks, power, ECC, PCIe, field values, processes, etc.)
 * automatically work on the granted GPU with zero handle translation needed!
 * When unleased, nvmlDeviceGetHandleByIndex_v2 returns virtual handles MAKE_VIRT_DEV(i), and all
 * core functions below serve virtualized W idle GPUs while unsupported ones return NVML_ERROR_NOT_SUPPORTED! */

nvmlReturn_t nvmlInit(void) { return do_init_internal(0, 0); }
nvmlReturn_t nvmlInit_v2(void) { return do_init_internal(0, 0); }
nvmlReturn_t nvmlInitWithFlags(unsigned int flags) { return do_init_internal(flags, 1); }

nvmlReturn_t nvmlShutdown(void) {
    pthread_mutex_lock(&g_nvml_mu);
    if (g_inited <= 0) {
        pthread_mutex_unlock(&g_nvml_mu);
        return NVML_ERROR_UNINITIALIZED;
    }
    g_inited--;
    if (g_inited == 0) {
        if (g_real_inited && g_real_nvml) {
            typedef nvmlReturn_t (*fn_t)(void);
            fn_t f = (fn_t)dlsym(g_real_nvml, "nvmlShutdown");
            if (f) f();
            g_real_inited = 0;
        }
        __atomic_store_n(&g_is_leased, 0, __ATOMIC_RELEASE);
        g_granted_count = 0;
        memset(g_real_handles, 0, sizeof(g_real_handles));
    }
    pthread_mutex_unlock(&g_nvml_mu);
    return NVML_SUCCESS;
}

const char *nvmlErrorString(nvmlReturn_t result) {
    if (g_is_leased && g_real_nvml) {
        typedef const char *(*fn_t)(nvmlReturn_t);
        fn_t f = (fn_t)dlsym(g_real_nvml, "nvmlErrorString");
        if (f) return f(result);
    }
    switch (result) {
        case NVML_SUCCESS: return "Success";
        case NVML_ERROR_UNINITIALIZED: return "Uninitialized";
        case NVML_ERROR_INVALID_ARGUMENT: return "Invalid Argument";
        case NVML_ERROR_NOT_SUPPORTED: return "Not Supported";
        case NVML_ERROR_NOT_FOUND: return "Not Found";
        case NVML_ERROR_INSUFFICIENT_SIZE: return "Insufficient Size";
        default: return "Unknown Error";
    }
}

nvmlReturn_t nvmlSystemGetDriverVersion(char *version, unsigned int length) {
    if (!version || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    if (g_is_leased && g_real_nvml) {
        typedef nvmlReturn_t (*fn_t)(char *, unsigned int);
        fn_t f = (fn_t)dlsym(g_real_nvml, "nvmlSystemGetDriverVersion");
        if (f) return f(version, length);
    }
    snprintf(version, length, "%s", oversub_get_profile()->driver_version);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlSystemGetCudaDriverVersion(int *cudaDriverVersion) {
    if (!cudaDriverVersion) return NVML_ERROR_INVALID_ARGUMENT;
    if (g_is_leased && g_real_nvml) {
        typedef nvmlReturn_t (*fn_t)(int *);
        fn_t f = (fn_t)dlsym(g_real_nvml, "nvmlSystemGetCudaDriverVersion");
        if (f) return f(cudaDriverVersion);
    }
    *cudaDriverVersion = oversub_get_profile()->cuda_driver_version;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlSystemGetCudaDriverVersion_v2(int *cudaDriverVersion) {
    return nvmlSystemGetCudaDriverVersion(cudaDriverVersion);
}

nvmlReturn_t nvmlSystemGetNVMLVersion(char *version, unsigned int length) {
    if (!version || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    snprintf(version, length, "12.%s", oversub_get_profile()->driver_version);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int *deviceCount) {
    if (!deviceCount) return NVML_ERROR_INVALID_ARGUMENT;
    if (!g_inited) return NVML_ERROR_UNINITIALIZED;
    if (g_is_leased) {
        *deviceCount = (unsigned int)g_granted_count;
        return NVML_SUCCESS;
    }
    /* Real NVML ignores CUDA_VISIBLE_DEVICES (PyTorch/CUDA handle CVD filtering); report W virtual GPUs */
    *deviceCount = (unsigned int)oversub_get_profile()->logical_gpu_count;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetCount(unsigned int *deviceCount) {
    return nvmlDeviceGetCount_v2(deviceCount);
}

nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t *device) {
    if (!device) return NVML_ERROR_INVALID_ARGUMENT;
    if (!g_inited) return NVML_ERROR_UNINITIALIZED;
    if (g_is_leased) {
        if ((int)index >= g_granted_count) return NVML_ERROR_INVALID_ARGUMENT;
        *device = g_real_handles[index];
        return NVML_SUCCESS;
    }
    if ((int)index >= oversub_get_profile()->logical_gpu_count) return NVML_ERROR_INVALID_ARGUMENT;
    *device = MAKE_VIRT_DEV(index);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByIndex(unsigned int index, nvmlDevice_t *device) {
    return nvmlDeviceGetHandleByIndex_v2(index, device);
}

nvmlReturn_t nvmlDeviceGetIndex(nvmlDevice_t device, unsigned int *index) {
    if (!index) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        *index = VIRT_DEV_IDX(device);
        return NVML_SUCCESS;
    }
    for (int i = 0; i < g_granted_count; i++) {
        if (g_real_handles[i] == device) {
            *index = (unsigned int)i;
            return NVML_SUCCESS;
        }
    }
    if (g_is_leased && g_real_nvml) {
        typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, unsigned int *);
        fn_t f = (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetIndex");
        if (f) return f(device, index);
    }
    return NVML_ERROR_INVALID_ARGUMENT;
}

nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t device, char *name, unsigned int length) {
    if (!name || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        snprintf(name, length, "%s", oversub_get_profile()->name);
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, char *, unsigned int);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetName") : NULL;
    return f ? f(device, name, length) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t device, char *uuid, unsigned int length) {
    if (!uuid || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        unsigned int idx = VIRT_DEV_IDX(device);
        snprintf(uuid, length, "%s", oversub_get_profile()->virtual_uuids[idx % OVERSUB_MAX_GPUS]);
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, char *, unsigned int);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetUUID") : NULL;
    return f ? f(device, uuid, length) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetPciInfo_v3(nvmlDevice_t device, nvmlPciInfo_t *pci) {
    if (!pci) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        unsigned int idx = VIRT_DEV_IDX(device);
        memset(pci, 0, sizeof(*pci));
        pci->domain = 0;
        pci->bus = 0x10 + idx;
        pci->device = 0;
        pci->pciDeviceId = 0x26B910DE;
        pci->pciSubSystemId = 0x16C110DE;
        snprintf(pci->busId, sizeof(pci->busId), "00000000:%02X:00.0", pci->bus);
        snprintf(pci->busIdLegacy, sizeof(pci->busIdLegacy), "0000:%02X:00.0", pci->bus);
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, nvmlPciInfo_t *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetPciInfo_v3") : NULL;
    return f ? f(device, pci) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetPciInfo_v2(nvmlDevice_t device, nvmlPciInfo_t *pci) {
    return nvmlDeviceGetPciInfo_v3(device, pci);
}

nvmlReturn_t nvmlDeviceGetPciInfo(nvmlDevice_t device, nvmlPciInfo_t *pci) {
    return nvmlDeviceGetPciInfo_v3(device, pci);
}

nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t *memory) {
    if (!memory) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        uint64_t tot = oversub_get_profile()->total_mem_bytes;
        memory->total = tot;
        memory->used = 0;
        memory->free = tot;
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, nvmlMemory_t *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetMemoryInfo") : NULL;
    return f ? f(device, memory) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t device, nvmlMemory_v2_t *memory) {
    if (!memory) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        uint64_t tot = oversub_get_profile()->total_mem_bytes;
        memory->total = tot;
        memory->reserved = 0;
        memory->used = 0;
        memory->free = tot;
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, nvmlMemory_v2_t *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetMemoryInfo_v2") : NULL;
    return f ? f(device, memory) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t device, nvmlUtilization_t *utilization) {
    if (!utilization) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        utilization->gpu = 0;
        utilization->memory = 0;
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, nvmlUtilization_t *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetUtilizationRates") : NULL;
    return f ? f(device, utilization) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetTemperature(nvmlDevice_t device, int sensorType, unsigned int *temp) {
    if (!temp) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        *temp = 30;
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, int, unsigned int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetTemperature") : NULL;
    return f ? f(device, sensorType, temp) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetPowerUsage(nvmlDevice_t device, unsigned int *power) {
    if (!power) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        *power = 55000; /* 55 W idle */
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, unsigned int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetPowerUsage") : NULL;
    return f ? f(device, power) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetEnforcedPowerLimit(nvmlDevice_t device, unsigned int *limit) {
    if (!limit) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        *limit = (unsigned int)oversub_get_profile()->power_limit_mw;
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, unsigned int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetEnforcedPowerLimit") : NULL;
    return f ? f(device, limit) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetPowerManagementLimit(nvmlDevice_t device, unsigned int *limit) {
    return nvmlDeviceGetEnforcedPowerLimit(device, limit);
}

nvmlReturn_t nvmlDeviceGetPerformanceState(nvmlDevice_t device, int *pState) {
    if (!pState) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) { *pState = 8; return NVML_SUCCESS; } /* P8 idle */
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetPerformanceState") : NULL;
    return f ? f(device, pState) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetPersistenceMode(nvmlDevice_t device, int *mode) {
    if (!mode) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) { *mode = 1; return NVML_SUCCESS; }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetPersistenceMode") : NULL;
    return f ? f(device, mode) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetDisplayActive(nvmlDevice_t device, int *isActive) {
    if (!isActive) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) { *isActive = 0; return NVML_SUCCESS; }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetDisplayActive") : NULL;
    return f ? f(device, isActive) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetDisplayMode(nvmlDevice_t device, int *display) {
    return nvmlDeviceGetDisplayActive(device, display);
}

nvmlReturn_t nvmlDeviceGetComputeMode(nvmlDevice_t device, int *mode) {
    if (!mode) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) { *mode = 0; return NVML_SUCCESS; } /* DEFAULT */
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetComputeMode") : NULL;
    return f ? f(device, mode) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetMigMode(nvmlDevice_t device, unsigned int *currentMode, unsigned int *pendingMode) {
    if (IS_VIRT_DEV(device)) {
        if (currentMode) *currentMode = 0;
        if (pendingMode) *pendingMode = 0;
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, unsigned int *, unsigned int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetMigMode") : NULL;
    return f ? f(device, currentMode, pendingMode) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetMinorNumber(nvmlDevice_t device, unsigned int *minorNumber) {
    if (!minorNumber) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) { *minorNumber = VIRT_DEV_IDX(device); return NVML_SUCCESS; }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, unsigned int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetMinorNumber") : NULL;
    return f ? f(device, minorNumber) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetCudaComputeCapability(nvmlDevice_t device, int *major, int *minor) {
    if (!major || !minor) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        *major = oversub_get_profile()->compute_major;
        *minor = oversub_get_profile()->compute_minor;
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, int *, int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetCudaComputeCapability") : NULL;
    return f ? f(device, major, minor) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetClockInfo(nvmlDevice_t device, int type, unsigned int *clock) {
    if (!clock) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) { *clock = 210; return NVML_SUCCESS; }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, int, unsigned int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetClockInfo") : NULL;
    return f ? f(device, type, clock) : NVML_ERROR_NOT_SUPPORTED;
}

/* Zero running processes when unleased -> zero neighbor leakage! */
nvmlReturn_t nvmlDeviceGetComputeRunningProcesses_v3(nvmlDevice_t device, unsigned int *infoCount, void *infos) {
    if (!infoCount) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) { *infoCount = 0; return NVML_SUCCESS; }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, unsigned int *, void *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetComputeRunningProcesses_v3") : NULL;
    return f ? f(device, infoCount, infos) : NVML_ERROR_NOT_SUPPORTED;
}
nvmlReturn_t nvmlDeviceGetComputeRunningProcesses_v2(nvmlDevice_t device, unsigned int *infoCount, void *infos) {
    if (!infoCount) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) { *infoCount = 0; return NVML_SUCCESS; }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, unsigned int *, void *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetComputeRunningProcesses_v2") : NULL;
    return f ? f(device, infoCount, infos) : NVML_ERROR_NOT_SUPPORTED;
}
nvmlReturn_t nvmlDeviceGetComputeRunningProcesses(nvmlDevice_t device, unsigned int *infoCount, void *infos) {
    if (!infoCount) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) { *infoCount = 0; return NVML_SUCCESS; }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, unsigned int *, void *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetComputeRunningProcesses") : NULL;
    return f ? f(device, infoCount, infos) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses_v3(nvmlDevice_t device, unsigned int *infoCount, void *infos) {
    if (!infoCount) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) { *infoCount = 0; return NVML_SUCCESS; }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, unsigned int *, void *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetGraphicsRunningProcesses_v3") : NULL;
    return f ? f(device, infoCount, infos) : NVML_ERROR_NOT_SUPPORTED;
}
nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses_v2(nvmlDevice_t device, unsigned int *infoCount, void *infos) {
    if (!infoCount) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) { *infoCount = 0; return NVML_SUCCESS; }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, unsigned int *, void *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetGraphicsRunningProcesses_v2") : NULL;
    return f ? f(device, infoCount, infos) : NVML_ERROR_NOT_SUPPORTED;
}
nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses(nvmlDevice_t device, unsigned int *infoCount, void *infos) {
    if (!infoCount) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) { *infoCount = 0; return NVML_SUCCESS; }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, unsigned int *, void *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetGraphicsRunningProcesses") : NULL;
    return f ? f(device, infoCount, infos) : NVML_ERROR_NOT_SUPPORTED;
}

static void *ensure_real_nvml_for_lookup(void) {
    pthread_mutex_lock(&g_nvml_mu);
    void *h = open_real_nvml_locked();
    if (h && !g_real_inited) {
        typedef nvmlReturn_t (*fn_t)(void);
        fn_t f = (fn_t)dlsym(h, "nvmlInit_v2");
        if (!f) f = (fn_t)dlsym(h, "nvmlInit");
        if (f && f() == NVML_SUCCESS) {
            g_real_inited = 1;
        }
    }
    pthread_mutex_unlock(&g_nvml_mu);
    return (h && g_real_inited) ? h : NULL;
}

static void promote_to_leased_real_nvml(void) {
    pthread_mutex_lock(&g_nvml_mu);
    if (!g_is_leased && g_real_nvml && g_real_inited) {
        oversub_lease_state_t st;
        int has_lease = (oversub_peek_state(&st) == 0 && st.leased && st.num_gpus > 0);
        typedef nvmlReturn_t (*fn_cnt_t)(unsigned int *);
        typedef nvmlReturn_t (*fn_hdl_t)(unsigned int, nvmlDevice_t *);
        fn_cnt_t fc = (fn_cnt_t)dlsym(g_real_nvml, "nvmlDeviceGetCount_v2");
        fn_hdl_t fh = (fn_hdl_t)dlsym(g_real_nvml, "nvmlDeviceGetHandleByIndex_v2");
        unsigned int real_cnt = 0;
        int mapped = 0;
        if (fc && fh && fc(&real_cnt) == NVML_SUCCESS && real_cnt > 0) {
            if (has_lease) {
                const char *uh_env = getenv("OVERSUB_USE_HOST_GPUS");
                int in_shimmed_ctr = (access("/etc/oversub-real-libs.conf", F_OK) == 0) || (access("/.dockerenv", F_OK) == 0);
                int use_host = (uh_env && strcmp(uh_env, "1") == 0) ? 1 : (!in_shimmed_ctr);
                if (use_host) {
                    for (int i = 0; i < st.num_gpus; i++) {
                        if ((unsigned int)st.host_gpus[i] >= real_cnt) { use_host = 0; break; }
                    }
                }
                for (int i = 0; i < st.num_gpus && i < OVERSUB_MAX_GPUS; i++) {
                    unsigned int tidx = (unsigned int)(use_host ? st.host_gpus[i] : st.gpus[i]);
                    if (tidx < real_cnt && fh(tidx, &g_real_handles[mapped]) == NVML_SUCCESS) {
                        g_granted_gpus[mapped] = (int)tidx;
                        mapped++;
                    }
                }
            } else {
                for (unsigned int i = 0; i < real_cnt && i < OVERSUB_MAX_GPUS; i++) {
                    if (fh(i, &g_real_handles[mapped]) == NVML_SUCCESS) {
                        g_granted_gpus[mapped] = (int)i;
                        mapped++;
                    }
                }
            }
        }
        if (mapped > 0) {
            g_granted_count = mapped;
            __atomic_store_n(&g_is_leased, 1, __ATOMIC_RELEASE);
        }
    }
    pthread_mutex_unlock(&g_nvml_mu);
}

nvmlReturn_t nvmlDeviceGetHandleByUUID(const char *uuid, nvmlDevice_t *device) {
    if (!uuid || !device) return NVML_ERROR_INVALID_ARGUMENT;
    if (!__atomic_load_n(&g_is_leased, __ATOMIC_ACQUIRE)) {
        const oversub_gpu_profile_t *prof = oversub_get_profile();
        for (int i = 0; i < prof->logical_gpu_count; i++) {
            if (strcmp(uuid, prof->virtual_uuids[i]) == 0) {
                *device = MAKE_VIRT_DEV(i);
                return NVML_SUCCESS;
            }
        }
        /* Real GPU UUID passed after CUDA acquired a lease (e.g. NCCL/sglang/vLLM): upgrade NVML lazily */
        void *h = ensure_real_nvml_for_lookup();
        if (h) {
            typedef nvmlReturn_t (*fn_t)(const char *, nvmlDevice_t *);
            fn_t f = (fn_t)dlsym(h, "nvmlDeviceGetHandleByUUID");
            if (f) {
                nvmlReturn_t rc = f(uuid, device);
                if (rc == NVML_SUCCESS) {
                    promote_to_leased_real_nvml();
                }
                return rc;
            }
        }
        return NVML_ERROR_NOT_FOUND;
    }
    typedef nvmlReturn_t (*fn_t)(const char *, nvmlDevice_t *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetHandleByUUID") : NULL;
    return f ? f(uuid, device) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(const char *pciBusId, nvmlDevice_t *device) {
    if (!pciBusId || !device) return NVML_ERROR_INVALID_ARGUMENT;
    if (!__atomic_load_n(&g_is_leased, __ATOMIC_ACQUIRE)) {
        const oversub_gpu_profile_t *prof = oversub_get_profile();
        for (int i = 0; i < prof->logical_gpu_count; i++) {
            if (strcasecmp(pciBusId, prof->virtual_pci_bus_ids[i]) == 0) {
                *device = MAKE_VIRT_DEV(i);
                return NVML_SUCCESS;
            }
        }
        /* Real PCI bus ID passed after CUDA acquired a lease (fixes NCCL 2.30.7 HandleByPciBusId Not Found!) */
        void *h = ensure_real_nvml_for_lookup();
        if (h) {
            typedef nvmlReturn_t (*fn_t)(const char *, nvmlDevice_t *);
            fn_t f = (fn_t)dlsym(h, "nvmlDeviceGetHandleByPciBusId_v2");
            if (!f) f = (fn_t)dlsym(h, "nvmlDeviceGetHandleByPciBusId");
            if (f) {
                nvmlReturn_t rc = f(pciBusId, device);
                if (rc == NVML_SUCCESS) {
                    promote_to_leased_real_nvml();
                }
                return rc;
            }
        }
        return NVML_ERROR_NOT_FOUND;
    }
    typedef nvmlReturn_t (*fn_t)(const char *, nvmlDevice_t *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetHandleByPciBusId_v2") : NULL;
    return f ? f(pciBusId, device) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetHandleByPciBusId(const char *pciBusId, nvmlDevice_t *device) {
    return nvmlDeviceGetHandleByPciBusId_v2(pciBusId, device);
}

/* Virtual stubs so full stock `/usr/bin/nvidia-smi` renders its complete ASCII table unleased! */
nvmlReturn_t nvmlEventSetCreate(void **set) {
    if (!set) return NVML_ERROR_INVALID_ARGUMENT;
    if (!g_is_leased) {
        *set = (void *)(uintptr_t)0x4F56534556540001ULL;
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(void **);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlEventSetCreate") : NULL;
    return f ? f(set) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlEventSetFree(void *set) {
    if (!g_is_leased || set == (void *)(uintptr_t)0x4F56534556540001ULL) {
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(void *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlEventSetFree") : NULL;
    return f ? f(set) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetEccMode(nvmlDevice_t device, int *current, int *pending) {
    if (IS_VIRT_DEV(device)) {
        if (current) *current = 1;
        if (pending) *pending = 1;
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, int *, int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetEccMode") : NULL;
    return f ? f(device, current, pending) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetTemperatureV(nvmlDevice_t device, void *tempStruct) {
    if (!tempStruct) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        /* nvmlTemperature_v1: unsigned int version; int sensorType; int temperature; */
        int *p = (int *)tempStruct;
        p[2] = 30;
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, void *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetTemperatureV") : NULL;
    return f ? f(device, tempStruct) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetPciInfoExt(nvmlDevice_t device, void *pci) {
    if (!pci) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        /* nvmlPciInfoExt_t: unsigned int version; unsigned int domain, bus, device, pciDeviceId, pciSubSystemId; unsigned int baseClass, subClass; char busId[32]; */
        unsigned int idx = VIRT_DEV_IDX(device);
        unsigned int *u = (unsigned int *)pci;
        unsigned int ver = u[0];
        memset(pci, 0, 72);
        u[0] = ver;
        u[1] = 0;            /* domain */
        u[2] = 0x10 + idx;   /* bus */
        u[3] = 0;            /* device */
        u[4] = 0x26B910DE;   /* pciDeviceId */
        u[5] = 0x16C110DE;   /* pciSubSystemId */
        u[6] = 0x03;         /* baseClass */
        u[7] = 0x02;         /* subClass */
        snprintf((char *)(u + 8), 32, "00000000:%02X:00.0", u[2]);
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, void *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetPciInfoExt") : NULL;
    return f ? f(device, pci) : NVML_ERROR_NOT_SUPPORTED;
}

/* Driver 580+ nvidia-smi virtual-device compatibility (avoid NVML_ERROR_NOT_SUPPORTED rc=3) */
nvmlReturn_t nvmlDeviceIsMigDeviceHandle(nvmlDevice_t device, unsigned int *isMigDevice) {
    if (!isMigDevice) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        *isMigDevice = 0;
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, unsigned int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceIsMigDeviceHandle") : NULL;
    return f ? f(device, isMigDevice) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetMaxMigDeviceCount(nvmlDevice_t device, unsigned int *count) {
    if (!count) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        *count = 0;
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, unsigned int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetMaxMigDeviceCount") : NULL;
    return f ? f(device, count) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetTotalEccErrors(nvmlDevice_t device, int errorType, int counterType, unsigned long long *eccCounts) {
    if (!eccCounts) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        *eccCounts = 0;
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, int, int, unsigned long long *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetTotalEccErrors") : NULL;
    return f ? f(device, errorType, counterType, eccCounts) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetVirtualizationMode(nvmlDevice_t device, int *pVirtualMode) {
    if (!pVirtualMode) return NVML_ERROR_INVALID_ARGUMENT;
    if (IS_VIRT_DEV(device)) {
        *pVirtualMode = 0;
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t, int *);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceGetVirtualizationMode") : NULL;
    return f ? f(device, pVirtualMode) : NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceValidateInforom(nvmlDevice_t device) {
    if (IS_VIRT_DEV(device)) {
        return NVML_SUCCESS;
    }
    typedef nvmlReturn_t (*fn_t)(nvmlDevice_t);
    fn_t f = g_real_nvml ? (fn_t)dlsym(g_real_nvml, "nvmlDeviceValidateInforom") : NULL;
    return f ? f(device) : NVML_ERROR_NOT_SUPPORTED;
}
