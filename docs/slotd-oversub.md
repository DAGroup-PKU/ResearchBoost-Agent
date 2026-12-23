# GPU Slot Scheduling & Transparent Oversubscription (`slotd` + `oversub-v2`)

[← Back to README](../README.md#how-to-run) · [How To Run](how-to-run.md) · [Leaderboard Reproduction Guide](reproduction.md)

Coding agents spend most of a 10-hour trial reading code, thinking, or compiling on CPU, and only burst onto GPUs
during `bench.py` profiling, timing, or verification. `infra/` ships our two-layer GPU scheduler so multiple trials
can share a multi-GPU host safely **with zero modifications to `tasks/*`**:

- **`infra/slotd/`** — L1 per-host NUMA slot daemon (`slotd` + `slotctl`). Partitions the host into NUMA-aligned
  `1/2/4/8`-GPU slots, isolates CPUs/cgroups (auto-detecting cgroup v1 vs. cgroup v2), queues jobs by priority,
  supports both **`EXCLUSIVE`** (`1:1`, with HMAC-SHA256 signed `exclusive_receipt.json` for final verification) and
  **`OVERSUB`** (`2:1` concurrent slot sharing), and resets locked Nsight Compute clocks between runs.
- **`infra/oversub/` (`oversub-v2` v2.3)** — L2 dynamic GPU lease broker (`lease_broker_v2.py`) + transparent
  `LD_PRELOAD` CUDA/NVML/flock shim (`shim/`) + explicit Python/CLI SDK (`sdk/svc_gpu_acquire.py`, `gpu_claim.py`,
  `oversub_run.py`).

## How `oversub-v2` works (100% task-transparent)

Unlike v1 (which patched `bench.py`), `oversub-v2` intercepts GPU usage transparently at the driver boundary:

1. **Zero-lease metadata queries**: `shim/install_container_shims.sh` installs lightweight `libcuda.so.1`,
   `libnvidia-ml.so.1` (compatible with NVIDIA Driver 550–580+, NVML refcounting, and `NCCL_LAZY_NVML_UPGRADE`), and
   `liboversub_flock.so` wrappers. NVML and CUDA Driver metadata queries (`nvidia-smi`, `cuDeviceGetCount`/`cuDeviceGetName`/`cuDeviceGetAttribute`,
   and `torch.cuda.is_available()` / `torch.cuda.device_count()` with `PYTORCH_NVML_BASED_CUDA_CHECK=1`) answer
   directly from a static `gpu_profile.json` (`sdk/gpu_profile_gen.py`) **without acquiring a GPU lease**.
2. **On-demand exclusive VRAM leases**: the instant a subprocess creates a CUDA context (`cuCtxCreate` /
   `cuDevicePrimaryCtxRetain`) or acquires the judge's GPU `flock`, the shim opens a persistent Unix Domain Socket
   `SESSION` to `lease_broker_v2.py`, receives `world_size` physical GPUs with unshared VRAM, and remaps them to
   logical `0..world_size-1`.
3. **Crash-proof `EPOLLHUP` reclaim & `auto_unquarantine`**: when the GPU subprocess exits (or crashes with `SIGKILL`),
   the kernel closes its socket FD; `lease_broker_v2.py` detects `EPOLLHUP` immediately, verifies `< 256 MiB` VRAM and
   `0` compute processes across consecutive samples before handing the GPUs to the next waiter, and automatically
   unquarantines any transiently delayed GPU once hardware drains clean for ≥ 5 s.
4. **Decoupled GPU-wait pause credit**: `lease_broker_v2.py` records a 1-second monotonic wait ledger per trial
   (`/v1/owner/<owner>/state`). `agents/rba_harness.py` and `scripts/run_trials.py` compute the exact interval union
   `|P_api ∪ C_gpu_wait|` (up to 4 hours of GPU queue wait, decoupled from API-retry pauses) so waiting for a peer
   trial's GPU run never eats into an agent's 10-hour working budget.

> **Final-verification rule**: always run final leaderboard scoring (`--final` / Harbor verifier) in **1:1 exclusive
> mode** on a quiet NUMA slot (`slotctl submit --timing ...`), never oversubscribed.

---

## 1. Install `slotd` & build the `oversub-v2` C shims

```bash
sudo bash infra/slotd/install.sh infra/slotd/config.example.json
make -C infra/oversub/shim
slotctl slots
```

*(If `make -C infra/oversub/shim` is skipped beforehand, `oversub_run.py` builds `shim/build/*.so*` automatically on
first launch using `gcc` or a throwaway `ubuntu:22.04` container.)*

## 2. Run an isolated Harbor trial via `slotd` (1:1 exclusive)

```bash
slotctl submit --name llava-run --gpus 2 --timing -- \
  bash -lc 'python3 scripts/run_trials.py --env-file researchboost.env --secrets-env-file keys.env \
    --extra-docker-compose "$SLOTD_COMPOSE" --harness rba \
    --trial llava:agents.codex_rba:CodexRBA:openai/<model> -- --ak reasoning_effort=max'
```

## 3. Run an oversubscribed multi-trial pool (`oversub_run.py`)

Share a 4-GPU (or 8-GPU) slot across `--workers 2` (or more) concurrent RBA trials — each trial gets its own CPU slice
and isolated `/tmp` scratch directory, while `tasks/*` stays untouched:

```bash
slotctl submit --name oversub-4g --gpus 4 -- \
  python3 infra/oversub/oversub_run.py \
    --tasks llava,yoco,nanochat,gaussian_splatting \
    --workers 2 \
    --env-file researchboost.env \
    --secrets-env-file keys.env \
    -a agents.codex_rba:CodexRBA -m openai/<model> \
    -- --ak reasoning_effort=max --disable-verification
```

Standalone without `slotd`: pass `--gpus 0,1,2,3` directly to `oversub_run.py`.

You can also run a persistent per-NUMA-half broker daemon and submit individual oversubscribed jobs directly through
`slotd` (`--oversub`), followed by a 1:1 exclusive final-verification job once the agent phase completes:

```bash
# 1) Start a persistent Lease Broker v2 daemon for NUMA half g0-3 (physical GPUs 0,1,2,3):
python3 infra/oversub/lease_broker_v2.py \
  --socket /run/oversub-v2/g0-3/broker.sock \
  --gpus 0,1,2,3 \
  --state-dir /run/oversub-v2/g0-3/state &

# 2) Submit up to 2 concurrent 4-GPU agent trials onto g0-3 using --oversub:
for tag in runA runB; do
  slotctl submit --name "bagel-${tag}" --gpus 4 --slot g0-3 --oversub -- \
    python3 infra/oversub/oversub_run.py \
      --tasks bagel_sft --workers 1 \
      --broker-socket /run/oversub-v2/g0-3/broker.sock \
      --work-dir "./oversub-${tag}" \
      --env-file researchboost.env --secrets-env-file keys.env \
      -a agents.codex_npm:CodexNpm -m openai/<model> \
      -- --ak version=0.162.1 --ak reasoning_effort=max --disable-verification --no-delete
done

# 3) Score each preserved container in 1:1 EXCLUSIVE mode (never oversubscribed) with automatic rollback enabled:
slotctl submit --name "bagel-runA-final" --gpus 4 --slot g0-3 --timing -- \
  python3 scripts/auto_rollback.py --container <runA_trial>__env-main-1 --task bagel_sft --out ./final-runA
```

## 4. Explicit SDK / CLI GPU borrowing (`svc_gpu_acquire.py` & `gpu_claim.py`)

To borrow GPUs cleanly from an active `lease_broker_v2.py` pool for ad-hoc commands or external workers without
interrupting running trials:

```bash
# CLI one-liner (acquires 2 GPUs, sets CUDA_VISIBLE_DEVICES, releases on exit)
python3 infra/oversub/gpu_claim.py run \
  --socket <work_dir>/sock/broker.sock \
  --gpus 2 --kind eval -- bash -c 'echo "Assigned GPUs: $CUDA_VISIBLE_DEVICES"; nvidia-smi -L'

# Or in Python:
# from infra.oversub.sdk.svc_gpu_acquire import svc_gpu_acquire
# with svc_gpu_acquire(gpus=1, kind="eval", task="my_job") as lease: ...
```

## 5. Broker & `slotd` inspection commands

```bash
slotctl slots                 # NUMA slot topology and live occupancy (EXCLUSIVE vs OVERSUB)
slotctl ls                    # queued / running / finished jobs
slotctl logs <id> -f          # stream job output (accepts numeric <id> or j<id>)
slotctl cancel <id>           # cancel a job
python3 infra/oversub/gpu_claim.py health       --socket /run/oversub-v2/g0-3/broker.sock
python3 infra/oversub/gpu_claim.py status       --socket /run/oversub-v2/g0-3/broker.sock
python3 infra/oversub/gpu_claim.py unquarantine --socket /run/oversub-v2/g0-3/broker.sock
```
