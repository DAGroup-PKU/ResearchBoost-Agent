#ifndef OVERSUB_CLIENT_H
#define OVERSUB_CLIENT_H

#include <stddef.h>
#include <stdint.h>

#define OVERSUB_MAX_GPUS 16
#define OVERSUB_PATH_MAX 512

typedef struct {
    int loaded;
    int logical_gpu_count;
    char name[128];
    char driver_version[64];
    int cuda_driver_version;
    uint64_t total_mem_bytes;
    int compute_major;
    int compute_minor;
    int multi_processor_count;
    int clock_rate_khz;
    int mem_clock_rate_khz;
    int bus_width_bits;
    int l2_cache_bytes;
    int power_limit_mw;
    char real_libcuda_path[OVERSUB_PATH_MAX];
    char real_libnvml_path[OVERSUB_PATH_MAX];
    char virtual_pci_bus_ids[OVERSUB_MAX_GPUS][32];
    char virtual_uuids[OVERSUB_MAX_GPUS][64];
} oversub_gpu_profile_t;

typedef struct {
    int leased;
    int fd;
    char lease_id[64];
    char owner[128];
    long lease_epoch;
    double credited_wait_s;
    double owner_wait_total_s;
    int num_gpus;
    int gpus[OVERSUB_MAX_GPUS];
    int host_gpus[OVERSUB_MAX_GPUS];
    char cuda_visible_devices[128];
} oversub_lease_state_t;

/* Load boot-time /run/gpu-lease/gpu_profile.json (idempotent, 0 lease). */
const oversub_gpu_profile_t *oversub_get_profile(void);

/* Return broker Unix socket path ($GPU_LEASE_SOCK or /run/gpu-lease/broker.sock). */
const char *oversub_socket_path(void);

/* Non-blocking zero-lease peek of current container lease & epoch state. Returns 0 on success. */
int oversub_peek_state(oversub_lease_state_t *out);

/* Acquire a persistent FD_CLOEXEC session lease.
 * If wait_if_busy == 0 and GPUs are busy, returns 1 (BUSY) without queuing.
 * Returns 0 on GRANTED, -1 on transport/error. */
int oversub_session_acquire(int gpus, const char *kind, int wait_if_busy, oversub_lease_state_t *out);

/* Query current epoch & wait total on an open session FD. Returns 0 on success. */
int oversub_session_epoch(int fd, long *out_epoch, double *out_wait_total_s);

/* Explicitly release and close an open session FD. */
void oversub_session_release(int *pfd);

/* Snapshot original CUDA_VISIBLE_DEVICES before wrapper mutates it; compute virtual device count
 * and optional subset mapping. Returns virtual count (0 if CUDA_VISIBLE_DEVICES=""/"-1"). */
void oversub_reset_cvd_cache(void);
int oversub_get_virtual_device_map(int *logical_indices, int max_count, int *out_is_empty);

/* Compose remapped CUDA_VISIBLE_DEVICES from original env + granted broker GPU list. */
int oversub_compose_cvd(const int *granted_gpus, int num_granted, char *buf, size_t buflen);

#endif /* OVERSUB_CLIENT_H */
