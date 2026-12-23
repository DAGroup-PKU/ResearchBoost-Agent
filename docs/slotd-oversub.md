# GPU Slot Scheduling & Task-Transparent Oversubscription (`slotd` + `oversub-v2` v2.3)

[← Back to README](../README.md#how-to-run) · [How To Run](how-to-run.md) · [Leaderboard Reproduction Guide](reproduction.md) · [Eval Protocol](eval-protocol.md)

During a 10-hour optimization trial, coding agents spend ~70–85% of wall-clock time reading code, reasoning via LLM
APIs, or compiling C++/CUDA extensions on CPU, and burst onto GPUs only during `bench.py` profiling, timing, or
correctness checks.

`infra/` provides our two-layer GPU scheduling and **task-transparent 2:1 GPU oversubscription** stack (`oversub-v2`
v2.3), allowing multiple concurrent trials to share physical GPUs **with zero modifications to `tasks/*`** while
preserving unshared physical VRAM during every GPU execution and crediting GPU queue-wait time back to the agent's
10-hour budget.

> **Golden Rule for Leaderboard Scoring:** Always run final benchmark verification (`bench.py check --final` / Harbor
> verifier) in **1:1 `EXCLUSIVE` mode** on a quiet NUMA slot (`slotctl submit --timing ...`), never oversubscribed.
> Use `oversub-v2` for the 10-hour agent exploration phase (verification is disabled automatically), then
> [replay the saved submission on an exclusive slot](#exclusive-replay).

---

## 1. Architecture & Component Map

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ L1: Host NUMA Slot Daemon (`infra/slotd/`)                                 │
│  • Partitions host GPUs, CPUs & NUMA memory into 1/2/4/8-GPU slots         │
│  • Supports EXCLUSIVE (1:1 + signed exclusive_receipt.json) & OVERSUB (2:1)│
│  • Resets Nsight Compute locked GPU clocks between jobs                    │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ Physical GPU pool (e.g. g0-3 or g4-7)
┌───────────────────────────────▼────────────────────────────────────────────┐
│ L2: Lease Broker v2 & 1s Monotonic Wait Ledger (`lease_broker_v2.py`)      │
│  • Single Unix Domain Socket serving persistent FD_CLOEXEC `SESSION`       │
│    connections + HTTP/1.1 (`/v1/health`, `/v1/status`, `/v1/owner/...`)    │
│  • Instant kernel `EPOLLHUP` reclaim on subprocess exit or `SIGKILL`       │
│  • Verified `< 256 MiB` VRAM & `0`-process drain + `>= 5 s` auto-unquarantine│
└───────────▲───────────────────────────────────────────▲────────────────────┘
            │ Transparent C Shims (`LD_PRELOAD`/ldconfig)│ Explicit Python/CLI SDK
┌───────────┴───────────────────────────┐   ┌───────────┴────────────────────┐
│ Container Trial A (`world_size` GPUs) │   │ Container Trial B / Ad-hoc CLI │
│  • `libnvidia-ml.so.1` (Driver 550–580)│  │  • `sdk/svc_gpu_acquire.py`    │
│  • `libcuda.so.1` + `liboversub_flock`│   │  • `gpu_claim.py`              │
│  • `gpu_profile.json` (0-lease probe) │   │  • `sdk/wrappers/{ncu,nsys}`   │
└───────────────────────────────────────┘   └────────────────────────────────┘
```

| Path | Role |
| --- | --- |
| [`infra/slotd/slotd.py`](../infra/slotd/slotd.py), [`slotctl`](../infra/slotd/slotctl), [`runner.py`](../infra/slotd/runner.py) | L1 NUMA-aware GPU/CPU/cgroup slot scheduler daemon, CLI client, and detached per-attempt runner (`install.sh` + `config.example.json`). |
| [`infra/oversub/lease_broker_v2.py`](../infra/oversub/lease_broker_v2.py) | L2 GPU Lease Broker & 1-second monotonic wait-credit ledger (SQLite WAL state persistence, FIFO + 60s head-of-line backfill stop, 120s sticky queue position retention). |
| [`infra/oversub/oversub_run.py`](../infra/oversub/oversub_run.py) | Turnkey multi-worker Harbor RBA trial orchestrator (auto-compiles shims if missing, generates `gpu_profile.json`, isolates per-worker CPU slices & `/tmp` scratch dirs). |
| [`infra/oversub/oversub_entrypoint.sh`](../infra/oversub/oversub_entrypoint.sh) | Container entrypoint wrapper that activates C shims and guards `/usr/local/cuda*/compat/libcuda.so.1` across `ldconfig` calls before handing off to `/opt/researchboost/entrypoint.sh`. |
| [`infra/oversub/shim/`](../infra/oversub/shim/) | Transparent C wrappers (`libcuda_wrapper.c`, `libnvml_wrapper.c`, `liboversub_flock.c`, `oversub_client.c`, `gen_trampolines.py`, `install_container_shims.sh`, `Makefile`). |
| [`infra/oversub/sdk/gpu_profile_gen.py`](../infra/oversub/sdk/gpu_profile_gen.py) | Captures host GPU hardware attributes (`name`, `uuid`, `total_memory`, `cc_major`/`cc_minor`, clocks, PCIe) into a static `gpu_profile.json` for zero-lease queries. |
| [`infra/oversub/sdk/svc_gpu_acquire.py`](../infra/oversub/sdk/svc_gpu_acquire.py) | Python context manager & CLI lease wrapper with `[t0, t1]` epoch/zero-wait timing invariance checks (`exit 86` on violation). |
| [`infra/oversub/sdk/wrappers/ncu`](../infra/oversub/sdk/wrappers/ncu), [`nsys`](../infra/oversub/sdk/wrappers/nsys) | Drop-in Nsight Compute / Nsight Systems wrappers acquiring a `kind="profile"` lease before launching the real profiler. |
| [`infra/oversub/gpu_claim.py`](../infra/oversub/gpu_claim.py) | Operator & ad-hoc CLI (`health`, `status`, `unquarantine`, `run --gpus N --kind eval -- <cmd>`). |
| [`infra/oversub/gateway_span_reporter.py`](../infra/oversub/gateway_span_reporter.py) | Optional HTTP proxy sidecar tracking in-flight LLM API requests (`L(u, t)`) per container owner for exact idle-wait accounting. |

---

## 2. How Task-Transparent Interception Works

Unlike v1 approaches that patch benchmark scripts, `oversub-v2` operates transparently at the driver/syscall boundary:

1. **Zero-lease hardware & topology discovery**:
   - `install_container_shims.sh` installs `libnvidia-ml.so.1`, `libcuda.so.1`, and `liboversub_flock.so` inside the
     container and reads `/run/gpu-lease/gpu_profile.json` (`OVERSUB_GPU_PROFILE`).
   - Pure metadata calls — `nvidia-smi -L`, `nvmlDeviceGetCount_v2`, `cuInit`, `cuDeviceGetCount`, `cuDeviceGetName`,
     `cuDeviceTotalMem_v2`, `cuDeviceGetAttribute`, and PyTorch's `torch.cuda.is_available()` /
     `torch.cuda.device_count()` (with `PYTORCH_NVML_BASED_CUDA_CHECK=1`, exported automatically by `oversub_run.py`) —
     answer immediately from `gpu_profile.json` **without acquiring a GPU lease**. *(Calling
     `torch.cuda.get_device_properties()` initializes the CUDA runtime primary context and therefore acquires a lease as
     expected.)*
2. **On-demand exclusive physical GPU lease**:
   - The moment a process creates a CUDA context (`cuCtxCreate*`, `cuDevicePrimaryCtxRetain`) or acquires the judge's
     GPU `flock`, the shim opens a persistent `FD_CLOEXEC` Unix Domain Socket `SESSION` to `lease_broker_v2.py`, blocks
     until `world_size` physical GPUs are completely drained and free, and remaps virtual devices `0..W-1` onto the
     granted physical GPUs.
   - Each GPU subprocess receives **100% of each granted GPU's physical VRAM** (no MPS/MIG memory slicing), so 140 GiB
     H200 workloads (`bagel_sft`, `slime_grpo`, `slime_opd`) run with identical memory headroom as 1:1 hardware.
3. **Driver 550–580+, CUDA 12–13 & NCCL compatibility**:
   - **NVML reference counting**: `nvmlInit*` / `nvmlShutdown` are reference-counted so nested library teardown inside
     PyTorch/vLLM/SGLang never drops active virtual device handles prematurely.
   - **Lazy NVML handle upgrade**: when NCCL initializes NVML topology discovery before CUDA context creation and later
     creates a CUDA context in the same process, the NVML wrapper transparently upgrades virtual device handles to the
     leased physical GPUs.
   - **Driver 580 MIG/ECC/Virtualization stubs**: virtual NVML handles implement `nvmlDeviceIsMigDeviceHandle`,
     `nvmlDeviceGetMaxMigDeviceCount`, `nvmlDeviceGetTotalEccErrors`, `nvmlDeviceGetVirtualizationMode`, and
     `nvmlDeviceValidateInforom` so `nvidia-smi` exits `0` on Driver 580+.
4. **Crash-proof `EPOLLHUP` reclaim, verified drain & `auto_unquarantine`**:
   - Because the lease is bound to an open `FD_CLOEXEC` socket descriptor, even an uncatchable `kill -9` (`SIGKILL`) or
     segfault closes the socket immediately in the kernel.
   - `lease_broker_v2.py` wakes on `EPOLLHUP`, resets GPU clocks, and verifies `< 256 MiB` VRAM usage and `0` compute
     processes before granting the GPUs to the next queued trial (~`1.5 s` end-to-end reclaim).
   - If a dying driver context takes extra seconds to finish kernel-side VRAM teardown and transiently enters
     `quarantined`, `lease_broker_v2.py`'s background loop **automatically unquarantines** the GPU and dispatches queued
     waiters once hardware stays `< 256 MiB` and `0` processes for `>= 5 s` (`auto_unquarantine`).

---

## 3. Lease Classes, Wait-Credit Ledger & Timing Invariance

### Lease priority & settle classes

| `--kind` | Base Priority | Default TTL | Hard Max | Quiet Settle (`settle_s`) | Default Scope | Typical Caller |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `final` | `100` | `300 s` | `7200 s` | `10.0 s` | `all` | Authoritative final checks |
| `check` *(or `eval`)* | `80` | `300 s` | `5400 s` | `3.0 s` | `gpu` | `bench.py check`, correctness verification |
| `time` | `80` | `300 s` | `3600 s` | `3.0 s` | `gpu` | `bench.py time`, `svc_gpu_acquire` default |
| `profile` | `50` | `300 s` | `2400 s` | `0.0 s` | `gpu` | `bench.py profile`, `ncu` / `nsys` wrappers |
| `auto` | `45` | `300 s` | `3600 s` | `0.0 s` | `gpu` | Implicit `LD_PRELOAD` CUDA context creation |
| `smoke` | `40` | `180 s` | `1800 s` | `0.0 s` | `gpu` | Quick smoke tests |
| `compile` | `20` | `180 s` | `1800 s` | `0.0 s` | `gpu` | CUDA extension compilation |

*(Session-bound leases never expire via `ttl` while the client socket remains connected; `hard_deadline` is the safety
ceiling.)*

### 1-second monotonic GPU-wait pause credit

Waiting in the broker queue for another trial's GPU burst must not penalize an agent's 10-hour working budget — nor
should an agent earn "free time" by spawning a background waiter while actively running CPU builds or LLM turns. Every
second, `lease_broker_v2.py` integrates:

$$\text{IdleWait}(u, t) = 1 \iff Q(u,t) \ge 1 \;\land\; A(u,t) = 0 \;\land\; L(u,t) = 0 \;\land\; \text{cpu}_{1\text{s}}(u,t) \le 0.25$$

where $Q(u,t)$ is an actively connected queued session for container owner $u$, $A(u,t)$ is an active GPU lease,
$L(u,t)$ is an active LLM request (optional `gateway_span_reporter.py`), and $\text{cpu}_{1\text{s}}(u,t)$ is the
container cgroup's CPU utilization rate (supporting both cgroup v1 and cgroup v2).

`agents/rba_harness.py` queries `/v1/owner/<owner>/state`, merges credited GPU-wait intervals `C_intervals` with
transient API-error pause intervals `P_api` via **exact interval union** `|P_api ∪ C_intervals|` (preventing
double-counting). GPU credit starts when the agent starts and is capped at 4 hours. The runner applies
a separate API pause cap (6 hours by default). The combined allowance extends the work deadline.

---

## 4. Deployment Workflows

### Workflow A — Turnkey standalone oversubscribed pool (no `slotd` required)

Start from the [reproduction setup](reproduction.md) with Python 3.12, Harbor 0.24.0, a recent Docker Compose
with `!override` support, and a prepared environment and assets. Use an idle pool on a single Linux x86-64 host.
All GPUs in a pool must match in model, CUDA capability and memory. The profile generator queries
the host CUDA driver by PCI address without creating a compute context. Some L20X systems report 8.9
through `nvidia-smi` and 9.0 through CUDA. Regenerate old profiles before starting new containers.
Only one broker may control a physical GPU. Independent standalone launches must have disjoint GPU sets.
For an offline preview add `--dry-run` before `--`. This generates synthetic profiles without launching a broker
or contacting a model. Use a fresh, short `--work-dir` for each launch, including previews.

Build the C shims once (or let `oversub_run.py` auto-build them on first run) and share physical GPUs `0,1,2,3` across
`--workers 2` concurrent RBA trials:

```bash
make -C infra/oversub/shim

python3 infra/oversub/oversub_run.py \
  --gpus 0,1,2,3 \
  --tasks bagel_sft,slime_grpo \
  --workers 2 \
  --env-file researchboost.env \
  --secrets-env-file keys.env \
  -a agents.codex_npm:CodexNpm -m openai/gpt-5.4 \
  -- --ak version=0.162.1 --ak reasoning_effort=high
```

The runner splits the available CPUs between workers. Pass `--cpus` to limit them to a NUMA node.
Each trial has its own owner and scratch directory. See `<work-dir>/jobs-wN/` for individual jobs
and `<work-dir>/summary.txt` and `<work-dir>/results.jsonl` for combined results.

### Workflow B — Two slotd jobs sharing one broker

Use a trusted, dedicated host with a four-GPU slot named `g0-3`. Confirm the topology with `slotctl slots`.
The following example assumes a checkout with an activated `.venv` and sufficient permission to operate the host.
The service runs submitted commands as its service user. Only allow trusted operators to submit jobs.
Skip installation on an existing deployment. Reuse an existing broker for this slot if one is already running.

```bash
sudo bash infra/slotd/install.sh infra/slotd/config.example.json
make -C infra/oversub/shim
slotctl slots

sudo install -d -m 700 -o "$(id -un)" /run/oversub-v2/g0-3 /var/lib/oversub-v2/g0-3
python infra/oversub/lease_broker_v2.py \
  --socket /run/oversub-v2/g0-3/broker.sock --gpus 0,1,2,3 \
  --state-dir /var/lib/oversub-v2/g0-3 &
```

Once the broker is ready, submit two independent jobs. Use a unique work directory per attempt.
The slot sets `SLOTD_GPUS`. All jobs sharing it must declare the same absolute broker socket.
The scheduler reads `--broker-socket` from the command line. For a trusted shell wrapper, pass
`--env RBB_HOST_LEASE_SOCK=/run/oversub-v2/g0-3/broker.sock` to `slotctl` and forward that value
as `--broker-socket` to `oversub_run.py`. Without a declaration the job runs alone.
The declaration is a scheduling check. Verify that each main container actually mounts that
socket at `/run/gpu-lease/broker.sock` before sharing a slot on an existing installation.
Restart an older broker and rebuild the shims only after draining the slot to pick up the
fixes for rapid reacquisition and subprocess descriptor cleanup.

```bash
python infra/oversub/gpu_claim.py status --socket /run/oversub-v2/g0-3/broker.sock
for tag in runA runB; do
  slotctl submit --name "bagel-$tag" --gpus 4 --slot g0-3 --oversub \
    --cwd "$PWD" --env "PATH=$PATH" -- \
    "$PWD/.venv/bin/python" infra/oversub/oversub_run.py \
      --tasks bagel_sft --workers 1 \
      --broker-socket /run/oversub-v2/g0-3/broker.sock \
      --work-dir "$PWD/jobs-oversub-$tag" \
      --env-file researchboost.env --secrets-env-file keys.env \
      -a agents.codex_npm:CodexNpm -m openai/gpt-5.4 \
      -- --ak version=0.162.1 --ak reasoning_effort=high
done
slotctl ls
```

### Exclusive replay

After exploration succeeds, check the saved artifacts and submit a new trial for verification.
This example uses runA. Repeat for runB with a separate output directory. Harbor 0.24 can remove a container
even with `--no-delete`. Replay uses the submission, git history, switches and candidate environment from
the trial artifacts. It does not transfer the original container’s local stable snapshots or arbitrary scratch files.
Keep the same task revision and assets. A missing artifact is a reason to investigate before scoring.

```bash
set -e
trial=$(python - <<'PYTHON'
import json
from pathlib import Path
root = Path("jobs-oversub-runA/jobs-w0").resolve()
r = json.loads((root / "results.jsonl").read_text().splitlines()[-1])
assert r["task"] == "bagel_sft" and r["harbor_exit"] == 0 and not r["exception"], r
p = root / r["job"] / r["trial"]
assert (p / "artifacts/submission/switches.json").is_file()
assert (p / "artifacts/opt/candidate-env/bin").is_dir()
print(p)
PYTHON
)
slotctl submit --name bagel-runA-final --gpus 4 --slot g0-3 --timing \
  --cwd "$PWD" --env "PATH=$PATH" -- \
  "$PWD/.venv/bin/python" scripts/run_trials.py --env-file researchboost.env \
    --jobs-dir "$PWD/jobs-final-runA" --trial bagel_sft:agents.replay:Replay \
    -- --ak "submission=$trial/artifacts/submission" \
       --ak "candidate_env=$trial/artifacts/opt/candidate-env"
```

Wait for completion and inspect `jobs-final-runA/results.jsonl` and the trial’s `verifier/reward.json`.
Run `scripts/auto_rollback.py --container` only against a running container with exclusive GPUs.

### Workflow C — Attaching `oversub-v2` to custom Docker containers or Kubernetes pods

You can integrate `lease_broker_v2.py` + `shim/` with **any** CUDA container orchestrator (including Kubernetes pods
with `--cgroup-parent=/kubepods.slice/...`):

Set `CUDA_IMAGE` to your image and create the profiles directory first.

1. Generate a static `gpu_profile.json` on the host for the desired logical GPU count $W$:

   ```bash
   python3 infra/oversub/sdk/gpu_profile_gen.py \
     --gpus 2 --host-gpu 0 --out /run/oversub-v2/profiles/gpu_profile_2g.json
   ```

2. Mount the shim directory, broker socket, and `gpu_profile.json` into the container and invoke
   `install_container_shims.sh` at container startup:

   ```bash
   docker run --gpus '"device=0,1,2,3"' \
     -v "$(pwd)/infra/oversub:/opt/oversub-v2:ro" \
     -v /run/oversub-v2/g0-3:/run/gpu-lease \
     -v /run/oversub-v2/profiles/gpu_profile_2g.json:/run/gpu-lease/gpu_profile.json:ro \
     -e GPU_LEASE_SOCK=/run/gpu-lease/broker.sock \
     -e OVERSUB_GPU_PROFILE=/run/gpu-lease/gpu_profile.json \
     -e OVERSUB_LOGICAL_GPUS=2 \
     -e GPU_CLAIM_OWNER="pod-worker-a" \
     -e PYTORCH_NVML_BASED_CUDA_CHECK=1 \
     "$CUDA_IMAGE" \
     bash -lc '/opt/oversub-v2/shim/install_container_shims.sh && python3 train.py'
   ```

3. Or borrow GPUs explicitly from host or container scripts using the SDK / CLI:

   ```bash
   # CLI wrapper (sets host CUDA_VISIBLE_DEVICES on the host, or logical 0..W-1 inside shimmed containers):
   python3 infra/oversub/gpu_claim.py run \
     --socket /run/oversub-v2/g0-3/broker.sock \
     --gpus 2 --kind eval -- python3 eval_job.py
   ```

   ```python
   # Python context manager with strict [t0, t1] epoch & zero-wait timing invariance:
   from infra.oversub.sdk.svc_gpu_acquire import svc_gpu_acquire

   with svc_gpu_acquire(gpus=2, kind="time", task="custom_bench") as lease:
       run_timed_steps()  # raises TimingInvariantViolation if epoch changed or wait_delta > 0
   ```

---

## 5. Broker Wire Reference & Operations Commands

`lease_broker_v2.py` multiplexes both protocols over the **same** Unix Domain Socket:

- **Persistent `SESSION` line protocol** (used by `libcuda.so.1`, `liboversub_flock.so`, and `svc_gpu_acquire.py`):
  - Client sends `SESSION {"action":"acquire","gpus":2,"kind":"time","owner":"...","wait":true}\n` (or `"action":"peek"`).
  - Broker replies `{"status":"GRANTED","lease_id":"ls_...","lease_epoch":3,"gpus":[0,1],"host_gpus":[4,5],"cuda_visible_devices":"0,1",...}\n`.
  - Over the open session, client may send `EPOCH\n` (returns current `lease_epoch` and `owner_wait_total_s`) or
    `RELEASE\n` (graceful release); abrupt FD closure triggers instant `EPOLLHUP` reclaim.
- **HTTP/1.1 endpoints over UDS** (used by `gpu_claim.py`, `rba_harness.py`, and cluster monitors):
  - `GET /v1/health` — liveness check (`{"ok": true, ...}`).
  - `GET /v1/status` — active leases, queued tickets, free/quarantined GPUs, P95 wait time, and idle-hog alerts.
  - `GET /v1/owner/<url_encoded_owner>/state` — owner's `credited_wait_s`, `total_queued_s`, `C_intervals`, and
    `lease_epoch` (supports URL-encoded Kubernetes cgroup owners containing `/`).
  - `POST /v1/unquarantine` (`{"gpus": [0,1]}` or `{}`) — manually clear clean quarantined GPUs (`--force` supported).
  - `POST /v1/gateway/span` (`{"owner": "...", "delta": 1|-1}`) — active LLM span push from `gateway_span_reporter.py`.

### Common operator commands

```bash
slotctl slots                 # NUMA slot topology and live occupancy (EXCLUSIVE vs OVERSUB)
slotctl ls                    # queued / running / finished jobs
slotctl show "${JOB_ID:?set JOB_ID from slotctl ls}"             # full job spec, placement check, attempt exit code, and events (accepts 42 or j42)
slotctl logs "$JOB_ID" -f          # stream live job output
# slotctl cancel "$JOB_ID"           # cancel a queued or running job

python3 infra/oversub/gpu_claim.py health       --socket /run/oversub-v2/g0-3/broker.sock
python3 infra/oversub/gpu_claim.py status       --socket /run/oversub-v2/g0-3/broker.sock
# python3 infra/oversub/gpu_claim.py unquarantine --socket /run/oversub-v2/g0-3/broker.sock
```
