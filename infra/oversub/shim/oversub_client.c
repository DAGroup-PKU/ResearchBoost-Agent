#define _GNU_SOURCE
#include "oversub_client.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

static oversub_gpu_profile_t g_profile;
static pthread_once_t g_profile_once = PTHREAD_ONCE_INIT;

static int g_orig_cvd_captured = 0;
static int g_orig_cvd_set = 0;
static char g_orig_cvd[256] = {0};
static pthread_mutex_t g_cvd_mu = PTHREAD_MUTEX_INITIALIZER;

static const char *json_find_key(const char *json, const char *key) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ':')) p++;
    return p;
}

static int json_get_str(const char *json, const char *key, char *out, size_t outsz) {
    const char *p = json_find_key(json, key);
    if (!p || *p != '"') return -1;
    p++;
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < outsz) {
        if (*p == '\\' && p[1]) p++;
        out[i++] = *p++;
    }
    out[i] = '\0';
    return 0;
}

static int json_get_i64(const char *json, const char *key, int64_t *out) {
    const char *p = json_find_key(json, key);
    if (!p) return -1;
    if (*p == 't') { *out = 1; return 0; }
    if (*p == 'f') { *out = 0; return 0; }
    char *end = NULL;
    long long v = strtoll(p, &end, 10);
    if (end == p) return -1;
    *out = (int64_t)v;
    return 0;
}

static int json_get_double(const char *json, const char *key, double *out) {
    const char *p = json_find_key(json, key);
    if (!p) return -1;
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p) return -1;
    *out = v;
    return 0;
}

static int json_get_int_array(const char *json, const char *key, int *arr, int max_n) {
    const char *p = json_find_key(json, key);
    if (!p || *p != '[') return 0;
    p++;
    int n = 0;
    while (*p && *p != ']' && n < max_n) {
        while (*p && !isdigit((unsigned char)*p) && *p != '-' && *p != ']') p++;
        if (!*p || *p == ']') break;
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        arr[n++] = (int)v;
        p = end;
    }
    return n;
}

static int json_get_str_array(const char *json, const char *key, char out[][64], int max_n, size_t stride) {
    const char *p = json_find_key(json, key);
    if (!p || *p != '[') return 0;
    p++;
    int n = 0;
    char *base = (char *)out;
    while (*p && *p != ']' && n < max_n) {
        while (*p && *p != '"' && *p != ']') p++;
        if (*p != '"') break;
        p++;
        char *dst = base + (size_t)n * stride;
        size_t i = 0;
        while (*p && *p != '"' && i + 1 < stride) {
            if (*p == '\\' && p[1]) p++;
            dst[i++] = *p++;
        }
        dst[i] = '\0';
        if (*p == '"') p++;
        n++;
    }
    return n;
}

static void init_default_profile(oversub_gpu_profile_t *p) {
    memset(p, 0, sizeof(*p));
    p->logical_gpu_count = 1;
    const char *ew = getenv("OVERSUB_LOGICAL_GPUS");
    if (ew && atoi(ew) > 0 && atoi(ew) <= OVERSUB_MAX_GPUS) {
        p->logical_gpu_count = atoi(ew);
    }
    snprintf(p->name, sizeof(p->name), "NVIDIA H200");
    snprintf(p->driver_version, sizeof(p->driver_version), "570.148.08");
    p->cuda_driver_version = 12080;
    p->total_mem_bytes = (uint64_t)143771ULL * 1024ULL * 1024ULL;
    p->compute_major = 8;
    p->compute_minor = 9;
    p->multi_processor_count = 142;
    p->clock_rate_khz = 2520000;
    p->mem_clock_rate_khz = 1800000;
    p->bus_width_bits = 384;
    p->l2_cache_bytes = 96 * 1024 * 1024;
    p->power_limit_mw = 350000;

    const char *cuda_cands[] = {
        "/usr/lib/x86_64-linux-gnu/libcuda.so.570.148.08",
        "/lib64/libcuda.so.570.148.08",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/lib64/libcuda.so.1",
        NULL
    };
    for (int i = 0; cuda_cands[i]; i++) {
        if (access(cuda_cands[i], R_OK) == 0) {
            snprintf(p->real_libcuda_path, sizeof(p->real_libcuda_path), "%s", cuda_cands[i]);
            break;
        }
    }
    const char *nvml_cands[] = {
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.570.148.08",
        "/lib64/libnvidia-ml.so.570.148.08",
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
        "/lib64/libnvidia-ml.so.1",
        NULL
    };
    for (int i = 0; nvml_cands[i]; i++) {
        if (access(nvml_cands[i], R_OK) == 0) {
            snprintf(p->real_libnvml_path, sizeof(p->real_libnvml_path), "%s", nvml_cands[i]);
            break;
        }
    }
    for (int i = 0; i < OVERSUB_MAX_GPUS; i++) {
        snprintf(p->virtual_pci_bus_ids[i], sizeof(p->virtual_pci_bus_ids[i]), "00000000:%02X:00.0", 0x10 + i);
        snprintf(p->virtual_uuids[i], sizeof(p->virtual_uuids[i]), "GPU-00000000-0000-0000-0000-0000000000%02d", i);
    }
}

static void load_profile_once(void) {
    init_default_profile(&g_profile);
    const char *path = getenv("OVERSUB_GPU_PROFILE");
    if (!path || !*path) path = "/run/gpu-lease/gpu_profile.json";
    FILE *f = fopen(path, "r");
    if (f) {
        char buf[16384];
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        buf[n] = '\0';

        int64_t iv = 0;
        if (json_get_i64(buf, "logical_gpu_count", &iv) == 0 && iv >= 1 && iv <= OVERSUB_MAX_GPUS)
            g_profile.logical_gpu_count = (int)iv;
        json_get_str(buf, "name", g_profile.name, sizeof(g_profile.name));
        json_get_str(buf, "driver_version", g_profile.driver_version, sizeof(g_profile.driver_version));
        if (json_get_i64(buf, "cuda_driver_version", &iv) == 0 && iv > 0)
            g_profile.cuda_driver_version = (int)iv;
        if (json_get_i64(buf, "total_mem_bytes", &iv) == 0 && iv > 0)
            g_profile.total_mem_bytes = (uint64_t)iv;
        if (json_get_i64(buf, "compute_major", &iv) == 0 && iv > 0)
            g_profile.compute_major = (int)iv;
        if (json_get_i64(buf, "compute_minor", &iv) == 0 && iv >= 0)
            g_profile.compute_minor = (int)iv;
        if (json_get_i64(buf, "multi_processor_count", &iv) == 0 && iv > 0)
            g_profile.multi_processor_count = (int)iv;
        if (json_get_i64(buf, "clock_rate_khz", &iv) == 0 && iv > 0)
            g_profile.clock_rate_khz = (int)iv;
        if (json_get_i64(buf, "mem_clock_rate_khz", &iv) == 0 && iv > 0)
            g_profile.mem_clock_rate_khz = (int)iv;
        if (json_get_i64(buf, "bus_width_bits", &iv) == 0 && iv > 0)
            g_profile.bus_width_bits = (int)iv;
        if (json_get_i64(buf, "l2_cache_bytes", &iv) == 0 && iv > 0)
            g_profile.l2_cache_bytes = (int)iv;
        if (json_get_i64(buf, "power_limit_mw", &iv) == 0 && iv > 0)
            g_profile.power_limit_mw = (int)iv;
        json_get_str(buf, "real_libcuda_path", g_profile.real_libcuda_path, sizeof(g_profile.real_libcuda_path));
        json_get_str(buf, "real_libnvml_path", g_profile.real_libnvml_path, sizeof(g_profile.real_libnvml_path));
        json_get_str_array(buf, "virtual_pci_bus_ids", (char (*)[64])g_profile.virtual_pci_bus_ids,
                           OVERSUB_MAX_GPUS, sizeof(g_profile.virtual_pci_bus_ids[0]));
        json_get_str_array(buf, "virtual_uuids", g_profile.virtual_uuids,
                           OVERSUB_MAX_GPUS, sizeof(g_profile.virtual_uuids[0]));
    }
    const char *env_cuda = getenv("OVERSUB_REAL_LIBCUDA");
    if (env_cuda && *env_cuda)
        snprintf(g_profile.real_libcuda_path, sizeof(g_profile.real_libcuda_path), "%s", env_cuda);
    const char *env_nvml = getenv("OVERSUB_REAL_LIBNVML");
    if (env_nvml && *env_nvml)
        snprintf(g_profile.real_libnvml_path, sizeof(g_profile.real_libnvml_path), "%s", env_nvml);
    /* Also honor container-boot /etc/oversub-real-libs.conf when gpu_profile.json didn't override */
    {
        FILE *rf = fopen("/etc/oversub-real-libs.conf", "r");
        if (rf) {
            char ln[480];
            while (fgets(ln, sizeof(ln), rf)) {
                size_t l = strlen(ln);
                while (l > 0 && (ln[l - 1] == '\n' || ln[l - 1] == '\r')) ln[--l] = '\0';
                if (strncmp(ln, "real_libcuda=", 13) == 0 && ln[13] && (!env_cuda || !*env_cuda)) {
                    snprintf(g_profile.real_libcuda_path, sizeof(g_profile.real_libcuda_path), "%s", ln + 13);
                } else if (strncmp(ln, "real_libnvml=", 13) == 0 && ln[13] && (!env_nvml || !*env_nvml)) {
                    snprintf(g_profile.real_libnvml_path, sizeof(g_profile.real_libnvml_path), "%s", ln + 13);
                } else if (strncmp(ln, "cuda_driver_version=", 20) == 0 && atoi(ln + 20) > 0) {
                    g_profile.cuda_driver_version = atoi(ln + 20);
                }
            }
            fclose(rf);
        }
    }
    const char *ew = getenv("OVERSUB_LOGICAL_GPUS");
    if (ew && atoi(ew) > 0 && atoi(ew) <= OVERSUB_MAX_GPUS)
        g_profile.logical_gpu_count = atoi(ew);
    g_profile.loaded = 1;
}

const oversub_gpu_profile_t *oversub_get_profile(void) {
    pthread_once(&g_profile_once, load_profile_once);
    return &g_profile;
}

const char *oversub_socket_path(void) {
    const char *s = getenv("GPU_LEASE_SOCK");
    if (s && *s) return s;
    return "/run/gpu-lease/broker.sock";
}

static int connect_uds_cloexec(const char *path) {
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof(addr.sun_path)) {
        close(fd);
        return -1;
    }
    strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int write_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = send(fd, buf + off, len - off, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        off += (size_t)n;
    }
    return 0;
}

static int read_line_timeout(int fd, char *buf, size_t bufsz, int timeout_ms, int notify_after_60s) {
    size_t off = 0;
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int notified = 0;
    const char *silent_env = getenv("OVERSUB_SILENT_WAIT");
    int silent = (silent_env && strcmp(silent_env, "1") == 0);

    while (off + 1 < bufsz) {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        int wait_ms = timeout_ms;
        if (timeout_ms < 0) wait_ms = 5000;
        int rc = poll(&pfd, 1, wait_ms);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (rc == 0) {
            if (timeout_ms >= 0) return -1;
            if (notify_after_60s && !silent && !notified) {
                struct timespec now;
                clock_gettime(CLOCK_MONOTONIC, &now);
                double elapsed = (double)(now.tv_sec - t0.tv_sec) + 1e-9 * (double)(now.tv_nsec - t0.tv_nsec);
                if (elapsed >= 60.0) {
                    fprintf(stderr, "[bench] waiting for GPU availability; not a hang\n");
                    fflush(stderr);
                    notified = 1;
                }
            }
            continue;
        }
        char ch = 0;
        ssize_t n = recv(fd, &ch, 1, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        buf[off++] = ch;
        if (ch == '\n') break;
    }
    buf[off] = '\0';
    return (int)off;
}

static void parse_state_json(const char *line, oversub_lease_state_t *out) {
    int64_t iv = 0;
    double dv = 0.0;
    if (json_get_i64(line, "leased", &iv) == 0) out->leased = (int)iv;
    char st[32] = {0};
    if (json_get_str(line, "status", st, sizeof(st)) == 0 && strcmp(st, "GRANTED") == 0)
        out->leased = 1;
    json_get_str(line, "lease_id", out->lease_id, sizeof(out->lease_id));
    json_get_str(line, "owner", out->owner, sizeof(out->owner));
    if (json_get_i64(line, "lease_epoch", &iv) == 0) out->lease_epoch = (long)iv;
    if (json_get_double(line, "credited_wait_s", &dv) == 0) out->credited_wait_s = dv;
    if (json_get_double(line, "owner_wait_total_s", &dv) == 0) out->owner_wait_total_s = dv;
    out->num_gpus = json_get_int_array(line, "gpus", out->gpus, OVERSUB_MAX_GPUS);
    json_get_int_array(line, "host_gpus", out->host_gpus, OVERSUB_MAX_GPUS);
    json_get_str(line, "cuda_visible_devices", out->cuda_visible_devices, sizeof(out->cuda_visible_devices));
}

static void json_sanitize_token(const char *src, char *dst, size_t dstsz) {
    size_t j = 0;
    if (!dstsz) return;
    if (src) {
        for (size_t i = 0; src[i] && j + 2 < dstsz; i++) {
            unsigned char c = (unsigned char)src[i];
            if (c < 0x20 || c == '"' || c == '\\') continue;
            dst[j++] = (char)c;
        }
    }
    dst[j] = '\0';
}

int oversub_peek_state(oversub_lease_state_t *out) {
    memset(out, 0, sizeof(*out));
    out->fd = -1;
    const char *sp = oversub_socket_path();
    int fd = connect_uds_cloexec(sp);
    if (fd < 0) return -1;

    char req[512], safe_owner[192];
    const char *owner = getenv("GPU_CLAIM_OWNER");
    json_sanitize_token(owner, safe_owner, sizeof(safe_owner));
    if (safe_owner[0])
        snprintf(req, sizeof(req), "SESSION {\"action\":\"peek\",\"owner\":\"%s\"}\n", safe_owner);
    else
        snprintf(req, sizeof(req), "SESSION {\"action\":\"peek\"}\n");

    if (write_all(fd, req, strlen(req)) != 0) {
        close(fd);
        return -1;
    }
    char line[4096];
    int n = read_line_timeout(fd, line, sizeof(line), 2000, 0);
    close(fd);
    if (n <= 0) return -1;
    parse_state_json(line, out);
    return 0;
}

int oversub_session_acquire(int gpus, const char *kind, int wait_if_busy, oversub_lease_state_t *out) {
    memset(out, 0, sizeof(*out));
    out->fd = -1;
    const char *sp = oversub_socket_path();
    int fd = connect_uds_cloexec(sp);
    if (fd < 0) return -1;

    const char *owner = getenv("GPU_CLAIM_OWNER");
    const char *task = getenv("RBB_SVC_TASK");
    if (!kind || !*kind) kind = "auto";
    if (gpus <= 0) gpus = oversub_get_profile()->logical_gpu_count;

    char req[1024], safe_kind[64], safe_task[128], safe_owner[192];
    json_sanitize_token(kind, safe_kind, sizeof(safe_kind));
    json_sanitize_token((task && *task) ? task : "default", safe_task, sizeof(safe_task));
    json_sanitize_token(owner, safe_owner, sizeof(safe_owner));
    snprintf(req, sizeof(req),
             "SESSION {\"action\":\"acquire\",\"gpus\":%d,\"kind\":\"%s\",\"task\":\"%s\","
             "\"owner\":\"%s\",\"wait\":%s}\n",
             gpus, safe_kind[0] ? safe_kind : "auto", safe_task[0] ? safe_task : "default",
             safe_owner,
             wait_if_busy ? "true" : "false");

    if (write_all(fd, req, strlen(req)) != 0) {
        close(fd);
        return -1;
    }
    char line[4096];
    int n = read_line_timeout(fd, line, sizeof(line), wait_if_busy ? -1 : 3000, wait_if_busy ? 1 : 0);
    if (n <= 0) {
        close(fd);
        return -1;
    }
    char st[32] = {0};
    json_get_str(line, "status", st, sizeof(st));
    if (strcmp(st, "BUSY") == 0) {
        close(fd);
        return 1;
    }
    if (strcmp(st, "GRANTED") != 0) {
        close(fd);
        return -1;
    }
    parse_state_json(line, out);
    out->leased = 1;
    out->fd = fd;
    return 0;
}

int oversub_session_epoch(int fd, long *out_epoch, double *out_wait_total_s) {
    if (fd < 0) return -1;
    if (write_all(fd, "EPOCH\n", 6) != 0) return -1;
    char line[2048];
    int n = read_line_timeout(fd, line, sizeof(line), 2000, 0);
    if (n <= 0) return -1;
    int64_t ep = 0;
    double wt = 0.0;
    if (json_get_i64(line, "lease_epoch", &ep) != 0) return -1;
    json_get_double(line, "owner_wait_total_s", &wt);
    if (out_epoch) *out_epoch = (long)ep;
    if (out_wait_total_s) *out_wait_total_s = wt;
    return 0;
}

void oversub_session_release(int *pfd) {
    if (!pfd || *pfd < 0) return;
    int fd = *pfd;
    *pfd = -1;
    (void)write_all(fd, "RELEASE\n", 8);
    char line[512];
    (void)read_line_timeout(fd, line, sizeof(line), 1500, 0);
    close(fd);
}

void oversub_reset_cvd_cache(void) {
    g_orig_cvd_captured = 0;
    g_orig_cvd_set = 0;
    g_orig_cvd[0] = '\0';
}

static void capture_orig_cvd_locked(void) {
    const char *v = getenv("CUDA_VISIBLE_DEVICES");
    if (v != NULL) {
        g_orig_cvd_set = 1;
        snprintf(g_orig_cvd, sizeof(g_orig_cvd), "%s", v);
    } else {
        g_orig_cvd_set = 0;
        g_orig_cvd[0] = '\0';
    }
    g_orig_cvd_captured = 1;
}

int oversub_get_virtual_device_map(int *logical_indices, int max_count, int *out_is_empty) {
    const oversub_gpu_profile_t *prof = oversub_get_profile();
    int W = prof->logical_gpu_count;
    if (W > max_count) W = max_count;
    if (out_is_empty) *out_is_empty = 0;

    pthread_mutex_lock(&g_cvd_mu);
    capture_orig_cvd_locked();
    int is_set = g_orig_cvd_set;
    char copy[256];
    snprintf(copy, sizeof(copy), "%s", g_orig_cvd);
    pthread_mutex_unlock(&g_cvd_mu);

    if (!is_set) {
        for (int i = 0; i < W; i++) {
            if (logical_indices) logical_indices[i] = i;
        }
        return W;
    }

    /* Empty string, "-1", or "NoDevFiles" -> 0 devices, 0 lease */
    const char *t = copy;
    while (*t && isspace((unsigned char)*t)) t++;
    if (*t == '\0' || strcmp(t, "-1") == 0 || strcmp(t, "NoDevFiles") == 0) {
        if (out_is_empty) *out_is_empty = 1;
        return 0;
    }

    int count = 0;
    char *saveptr = NULL;
    char *tok = strtok_r(copy, ",", &saveptr);
    while (tok && count < max_count) {
        while (*tok && isspace((unsigned char)*tok)) tok++;
        if (*tok == '\0') { tok = strtok_r(NULL, ",", &saveptr); continue; }
        char *end = NULL;
        long idx = strtol(tok, &end, 10);
        if (end != tok && idx >= 0 && idx < W) {
            if (logical_indices) logical_indices[count] = (int)idx;
            count++;
        } else if (strncmp(tok, "GPU-", 4) == 0) {
            /* Match virtual UUID first; otherwise map real hardware GPU-* UUID sequentially within 0..W-1 */
            int matched = 0;
            for (int i = 0; i < W; i++) {
                if (strcmp(tok, prof->virtual_uuids[i]) == 0) {
                    if (logical_indices) logical_indices[count] = i;
                    count++;
                    matched = 1;
                    break;
                }
            }
            if (!matched && count < W) {
                if (logical_indices) logical_indices[count] = count;
                count++;
            }
        }
        tok = strtok_r(NULL, ",", &saveptr);
    }
    if (count == 0 && out_is_empty) *out_is_empty = 1;
    return count;
}

int oversub_compose_cvd(const int *granted_gpus, int num_granted, char *buf, size_t buflen) {
    int logical[OVERSUB_MAX_GPUS];
    int is_empty = 0;
    int n = oversub_get_virtual_device_map(logical, OVERSUB_MAX_GPUS, &is_empty);
    if (is_empty || n <= 0) {
        if (buflen > 0) buf[0] = '\0';
        return 0;
    }
    size_t pos = 0;
    int emitted = 0;
    for (int i = 0; i < n; i++) {
        int li = logical[i];
        if (li < 0 || li >= num_granted) continue;
        int phys = granted_gpus[li];
        int w = snprintf(buf + pos, buflen - pos, "%s%d", emitted > 0 ? "," : "", phys);
        if (w < 0 || (size_t)w >= buflen - pos) break;
        pos += (size_t)w;
        emitted++;
    }
    return emitted;
}
