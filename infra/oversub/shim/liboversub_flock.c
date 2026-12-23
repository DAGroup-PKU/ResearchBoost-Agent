/*
 * liboversub_flock.so — Tiny /etc/ld.so.preload hook for flock() ONLY.
 *
 * Intercepts flock() on registered `/tmp/<*gpu*>.lock` paths (verified via /proc/self/fd):
 *   - On blocking LOCK_EX: acquires container-cgroup W-GPU broker lease BEFORE returning,
 *     records (lease_epoch_t0, wait_total_t0), and holds the persistent lease FD until LOCK_UN.
 *   - On non-blocking LOCK_EX|LOCK_NB: probes broker without waiting; returns EWOULDBLOCK if busy.
 *   - On LOCK_UN: queries broker EPOCH BEFORE release and asserts:
 *       epoch(t0) == epoch(t1) AND owner_wait_delta == 0
 *     Zero-patch compatibility for all existing frozen bench.py + formulation.json task packs!
 */
#define _GNU_SOURCE
#include "oversub_client.h"

#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <unistd.h>

typedef int (*real_flock_t)(int, int);
static real_flock_t g_real_flock = NULL;

#define MAX_TRACKED_LOCKS 32
typedef struct {
    int in_use;
    int lock_fd;
    int session_fd;
    long epoch_t0;
    double wait_t0;
    char lease_id[64];
} tracked_lock_t;

static tracked_lock_t g_locks[MAX_TRACKED_LOCKS];
static pthread_mutex_t g_locks_mu = PTHREAD_MUTEX_INITIALIZER;
static volatile int g_active_lock_count = 0;
static pid_t g_tracker_pid;

static void reset_child_locks(void) {
    /* A fork child owns no tracked locks. Its copies of the session sockets
     * are CLOEXEC. Sending RELEASE on them would revoke the parent's lease. */
    g_tracker_pid = getpid();
    g_active_lock_count = 0;
    memset(g_locks, 0, sizeof(g_locks));
    g_locks_mu = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
}

__attribute__((constructor))
static void init_lock_tracker(void) {
    g_tracker_pid = getpid();
    pthread_atfork(NULL, NULL, reset_child_locks);
}

static real_flock_t get_real_flock(void) {
    if (!g_real_flock) g_real_flock = (real_flock_t)dlsym(RTLD_NEXT, "flock");
    return g_real_flock;
}

static int is_gpu_lock_fd(int fd) {
    char proc_path[64], target[512];
    snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", fd);
    ssize_t n = readlink(proc_path, target, sizeof(target) - 1);
    if (n <= 0) return 0;
    target[n] = '\0';
    if (strncmp(target, "/tmp/", 5) != 0) return 0;
    size_t len = strlen(target);
    if (len < 13 || strcmp(target + len - 5, ".lock") != 0) return 0;
    return strstr(target + 5, "gpu") != NULL;
}

static void record_assert_result(int ok, const tracked_lock_t *tl, long ep1, double w1) {
    const char *logp = getenv("OVERSUB_TIMING_ASSERT_LOG");
    if (logp && *logp) {
        FILE *f = fopen(logp, "a");
        if (f) {
            fprintf(f, "{\"ok\":%s,\"lease_id\":\"%s\",\"epoch_t0\":%ld,\"epoch_t1\":%ld,"
                       "\"wait_t0\":%.4f,\"wait_t1\":%.4f,\"wait_delta\":%.4f}\n",
                    ok ? "true" : "false", tl->lease_id, tl->epoch_t0, ep1,
                    tl->wait_t0, w1, w1 - tl->wait_t0);
            fclose(f);
        }
    }
    if (!ok) {
        fprintf(stderr, "[oversub_flock] TIMING INVARIANT VIOLATION: epoch %ld->%ld wait_delta=%.4fs\n",
                tl->epoch_t0, ep1, w1 - tl->wait_t0);
        fflush(stderr);
    }
}

int flock(int fd, int operation) {
    real_flock_t rf = get_real_flock();
    if (!rf) { errno = ENOSYS; return -1; }

    if (getpid() != g_tracker_pid || !is_gpu_lock_fd(fd)) {
        return rf(fd, operation);
    }

    int op_type = operation & (LOCK_SH | LOCK_EX | LOCK_UN);
    if (op_type == LOCK_EX && access(oversub_socket_path(), F_OK) != 0) {
        if (getenv("GPU_LEASE_SOCK") || getenv("OVERSUB_SHIM_DIR")) {
            errno = EIO;
            return -1;
        }
        return rf(fd, operation);
    }
    int nonblock = (operation & LOCK_NB) != 0;

    if (op_type == LOCK_EX) {
        if (__atomic_load_n(&g_active_lock_count, __ATOMIC_RELAXED) > 0 && getpid() == g_tracker_pid) {
            int already = 0;
            pthread_mutex_lock(&g_locks_mu);
            for (int i = 0; i < MAX_TRACKED_LOCKS; i++) {
                if (g_locks[i].in_use && g_locks[i].lock_fd == fd) {
                    already = 1;
                    break;
                }
            }
            pthread_mutex_unlock(&g_locks_mu);
            if (already) return rf(fd, operation);
        }
        if (nonblock) {
            if (rf(fd, LOCK_EX | LOCK_NB) != 0) return -1;
            int nb_wait = (getenv("OVERSUB_FLOCK_NB_BUSY") && strcmp(getenv("OVERSUB_FLOCK_NB_BUSY"), "1") == 0) ? 0 : 1;
            oversub_lease_state_t st;
            int rc = oversub_session_acquire(0, "time", nb_wait, &st);
            if (rc == 1) {
                rf(fd, LOCK_UN);
                errno = EWOULDBLOCK;
                return -1;
            }
            if (rc != 0) {
                rf(fd, LOCK_UN);
                errno = EIO;
                return -1;
            }
            int placed = 0;
            pthread_mutex_lock(&g_locks_mu);
            for (int i = 0; i < MAX_TRACKED_LOCKS; i++) {
                if (!g_locks[i].in_use) {
                    g_locks[i].in_use = 1;
                    __atomic_add_fetch(&g_active_lock_count, 1, __ATOMIC_RELAXED);
                    g_locks[i].lock_fd = fd;
                    g_locks[i].session_fd = st.fd;
                    g_locks[i].epoch_t0 = st.lease_epoch;
                    g_locks[i].wait_t0 = st.owner_wait_total_s;
                    snprintf(g_locks[i].lease_id, sizeof(g_locks[i].lease_id), "%s", st.lease_id);
                    placed = 1;
                    break;
                }
            }
            pthread_mutex_unlock(&g_locks_mu);
            if (!placed) {
                oversub_session_release(&st.fd);
                rf(fd, LOCK_UN);
                errno = ENOLCK;
                return -1;
            }
            return 0;
        }

        /* Blocking LOCK_EX: acquire pre-timer broker lease FIRST, then local flock */
        oversub_lease_state_t st;
        if (oversub_session_acquire(0, "time", 1, &st) != 0) {
            errno = EIO;
            return -1;
        }
        if (rf(fd, operation) != 0) {
            int saved = errno;
            oversub_session_release(&st.fd);
            errno = saved;
            return -1;
        }
        int placed = 0;
        pthread_mutex_lock(&g_locks_mu);
        for (int i = 0; i < MAX_TRACKED_LOCKS; i++) {
            if (!g_locks[i].in_use) {
                g_locks[i].in_use = 1;
                __atomic_add_fetch(&g_active_lock_count, 1, __ATOMIC_RELAXED);
                g_locks[i].lock_fd = fd;
                g_locks[i].session_fd = st.fd;
                g_locks[i].epoch_t0 = st.lease_epoch;
                g_locks[i].wait_t0 = st.owner_wait_total_s;
                snprintf(g_locks[i].lease_id, sizeof(g_locks[i].lease_id), "%s", st.lease_id);
                placed = 1;
                break;
            }
        }
        pthread_mutex_unlock(&g_locks_mu);
        if (!placed) {
            oversub_session_release(&st.fd);
            rf(fd, LOCK_UN);
            errno = ENOLCK;
            return -1;
        }
        return 0;
    }

    if (op_type == LOCK_UN) {
        tracked_lock_t tl;
        memset(&tl, 0, sizeof(tl));
        tl.session_fd = -1;
        pthread_mutex_lock(&g_locks_mu);
        for (int i = 0; i < MAX_TRACKED_LOCKS; i++) {
            if (g_locks[i].in_use && g_locks[i].lock_fd == fd) {
                tl = g_locks[i];
                g_locks[i].in_use = 0;
                __atomic_sub_fetch(&g_active_lock_count, 1, __ATOMIC_RELAXED);
                break;
            }
        }
        pthread_mutex_unlock(&g_locks_mu);

        int assert_ok = 1;
        if (tl.in_use && tl.session_fd >= 0) {
            long ep1 = tl.epoch_t0;
            double w1 = tl.wait_t0;
            if (oversub_session_epoch(tl.session_fd, &ep1, &w1) == 0) {
                assert_ok = (ep1 == tl.epoch_t0) && (fabs(w1 - tl.wait_t0) < 1e-6);
                record_assert_result(assert_ok, &tl, ep1, w1);
            }
            oversub_session_release(&tl.session_fd);
        }
        int rc = rf(fd, operation);
        if (!assert_ok && getenv("OVERSUB_FLOCK_STRICT") && strcmp(getenv("OVERSUB_FLOCK_STRICT"), "1") == 0) {
            errno = EIO;
            return -1;
        }
        return rc;
    }

    return rf(fd, operation);
}

typedef int (*fn_close_t)(int);
static fn_close_t g_real_close = NULL;

int close(int fd) {
    if (!g_real_close) g_real_close = (fn_close_t)dlsym(RTLD_NEXT, "close");
    /* Python subprocess can use vfork: no atfork callbacks, shared memory,
     * and a separate fd table. Never touch the parent's tracker there. */
    if (__atomic_load_n(&g_active_lock_count, __ATOMIC_RELAXED) > 0 && getpid() == g_tracker_pid) {
        tracked_lock_t tl;
        memset(&tl, 0, sizeof(tl));
        tl.session_fd = -1;
        pthread_mutex_lock(&g_locks_mu);
        for (int i = 0; i < MAX_TRACKED_LOCKS; i++) {
            if (g_locks[i].in_use && g_locks[i].lock_fd == fd) {
                tl = g_locks[i];
                g_locks[i].in_use = 0;
                __atomic_sub_fetch(&g_active_lock_count, 1, __ATOMIC_RELAXED);
                break;
            }
        }
        pthread_mutex_unlock(&g_locks_mu);
        if (tl.in_use && tl.session_fd >= 0) {
            long ep1 = tl.epoch_t0;
            double w1 = tl.wait_t0;
            if (oversub_session_epoch(tl.session_fd, &ep1, &w1) == 0) {
                int assert_ok = (ep1 == tl.epoch_t0) && (fabs(w1 - tl.wait_t0) < 1e-6);
                record_assert_result(assert_ok, &tl, ep1, w1);
            }
            oversub_session_release(&tl.session_fd);
        }
    }
    return g_real_close(fd);
}
