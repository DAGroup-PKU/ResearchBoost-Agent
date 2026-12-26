# `rba_fast_sandbox`: Unified Fast Inner-Loop & Rollout Sandbox SDK

`rba_fast_sandbox` is ResearchBoost-Agent's **zero-external-dependency (pure Python 3.10+ standard library)** execution acceleration package. It eliminates the four inner-loop cold-start bottlenecks—repository checkout/teardown, cold `import torch, triton` + `cuInit(0)`, redundant Triton/Inductor/CUDA JIT compilation, and coarse GPU lock contention—across all four execution lines while keeping official benchmark verdicts 100% cold-isolated.

---

## 1. The Hard Cold-Judge Red Line

Before using any fast-sandbox primitive, enforce one invariant:

> **Inner-loop probing may be warm; official judging is ALWAYS cold.**
>
> `goal/clawo/judge.sh` (`bench.py check --final`), `ev submit` / `svcjudge`, and `scripts/verify_case.py --final` **never** execute inside a warm worker, **never** read content-addressed result or reference-timing caches, and **always** stop active warm daemons (`WarmProbeDaemon.stop_all()`) and run in a fresh, cold OS subprocess (`RBA_FINAL_COLD=1`).

`goal/sandbox/sandbox.sh` enforces this automatically by inspecting `$WORK/<task>/ws/task/final-evaluation` (written outside the sandbox by `goal/clawo/judge.sh`):
- **Normal inner-loop session (`final-evaluation` absent):** binds `$LOCAL/compile-cache`, exports `rba-sandbox env`, and exposes `rba-sandbox` (`cow`, `warm`, `check`) inside the sandbox.
- **Official final check (`final-evaluation` present):** shuts down any warm daemons on `$LOCAL/tmp/rba-warm-*.sock`, sets `RBA_FINAL_COLD=1`, omits the shared inner-loop cache mount, and runs `bench.py check --final` completely cold.

---

## 2. Package Architecture (`rba_fast_sandbox/`)

| Module | Public Classes & Functions | Key Guarantees |
|---|---|---|
| `rba_fast_sandbox/cow.py` | `SparseCOWCache` (`BaseTreeCache`), `create_sparse_cow_workspace`, `ensure_writable_path`, `extract_workspace_diff`, `destroy_workspace` | `<2ms` Sparse COW checkout, `<0.3ms` teardown, `<1ms` O(modified_dirs) unified diff, `/dev/shm` → `/tmp` `<2 GiB` auto-fallback, LRU eviction, multi-repo `real_top_dirs`, on-demand symlink breaking so `ro_base` stays 100% immutable, sidecar metadata outside `ws` so `tree_digest(ws)` is untouched |
| `rba_fast_sandbox/warm_slot.py` | `WarmProbeSlot` (`WarmWorkerSlot`), `WarmProbeDaemon`, `compute_content_sha1` | `cpu` POSIX `os.fork()` Zygote (0 GPU lease, ~5ms startup, OS memory isolation) + `gpu` persistent Warm-CUDA worker (45s idle auto-exit), PEP-420 `_NamespacePath`-safe reverse-depth `sys.modules` candidate eviction (preserving `site-packages`/stdlib C++ `TORCH_LIBRARY` extensions), `linecache.clearcache()` + `torch._dynamo.reset()` + `cuda.empty_cache()`, SHA1 result cache, crash/timeout auto-respawn |
| `rba_fast_sandbox/cache_env.py` | `NVMeCompileCache`, `configure_compile_cache_env` | Unified `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH`, `CCACHE_DIR`, `TORCH_EXTENSIONS_DIR` setup + stampede-safe (`fcntl.flock`) `G=8` / multi-round reference baseline timing cache (`get_or_compute_ref_timing`) |
| `rba_fast_sandbox/lease.py` | `TwoStageMicroLease`, `ManagedLease`, `TimingWindowGuard`, `TrainerDrainCoordinator`, `resolve_stage_lease_policy` | Stage A (0-GPU syntax/AST/compile) → Stage B (functional / VRAM-gated `≤60 GiB` shared sub-slot) → Stage C (`[t0, t1]` exclusive GPU timing micro-lease via Bench-Service v2 UDS broker or local `fcntl.flock`), RLVR Trainer active-step drain hooks, and strict `--cold` / `--final` subprocess guardrail |
| `rba_fast_sandbox/engine.py` | `FastSandboxEngine`, `serve_unix_socket` | Unified 4-pillar Python engine & Unix-socket RPC server (`TRITON_INTERPRET` auto-detection, content-addressed rollout cache, drop-in compatible with `fast_sandbox_daemon.py`) |
| `rba_fast_sandbox/cli.py` + `bin/rba-sandbox` | `rba-sandbox env\|cow\|warm\|check` | 1-line CLI for shell harnesses (`sandbox.sh`, `ev`, `bench.py`, formulation scripts) |

---

## 3. How All Four Lines Use `rba_fast_sandbox`

### Line 1: Single-Agent RBA (`goal/sandbox/sandbox.sh` & `goal/init_task.sh`)
- `sandbox.sh` automatically exports task-private NVMe compile caches (`$LOCAL/compile-cache`) and puts `bin/rba-sandbox` + `PYTHONPATH` inside both bubblewrap and direct sandboxes.
- Agents use `rba-sandbox cow checkout` for disposable scratch rewrites, `rba-sandbox warm run` for `<50ms` syntax/shape/kernel checks, and `rba-sandbox warm stop --mode all` before formal `bench.py` runs.
- `scripts/verify_case.py` supports `--fast-cow` and `--compile-cache-dir` for rapid local formulation checks while defaulting `--final` and standard CI verification to cold materialization.

### Line 2: RBA Async Swarm
- Concurrent worker agents share one immutable `ro_base` per `(repo, commit)` in `/dev/shm` and spawn isolated `<2ms` Sparse COW workspaces (including multi-repo `real_top_dirs=("slime", "sglang", "Megatron-LM")`).
- `TwoStageMicroLease` & `resolve_stage_lease_policy` ensure syntax/compile errors (`Stage A`) consume **0.0 ms** of GPU lock time, functional checks (`Stage B`) share sub-slots only when `vram_budget_gib <= 60 GiB`, and `[t0, t1]` timing (`Stage C`) holds an exclusive quiet lease verified by `TimingWindowGuard` (`lease_epoch(t0) == lease_epoch(t1)` and `wait_delta_s == 0.0`).
- `ev submit` and `integrator.py` invoke `rba-sandbox check --final` (cold subprocess).

### Line 3: Batch Task Formulation
- `SparseCOWCache.ensure_ro_base()` materializes commits from bare mirror pools (`mirrors_dir`), local git repositories, plain directories, or embedded `base_files` dicts (including `.so` wheel symlinking for heavy C++/CUDA repos like `vllm` and `triton`).
- `apply_edits_cow()` calls `ensure_writable_path()` before every edit or new file so unexpected nested edits break symlinks on demand without ever mutating `ro_base`.

### Line 4: Multi-Turn RLVR Rollouts
- `FastSandboxEngine` maintains pools of CPU Zygote workers and GPU Warm-CUDA workers per device (`cuda_visible_devices`).
- Within each `G=8` GRPO group, `NVMeCompileCache.get_or_compute_ref_timing()` deduplicates Turn-0 / reference baseline measurements via `fcntl.flock`, and `FastSandboxEngine.verify_workspace(..., cache_key=sha1)` deduplicates identical candidate edits in `<0.1ms`.
- When colocated with training, `TrainerDrainCoordinator.trainer_active_step()` pauses new Stage-C GPU micro-leases and drains active verifiers to zero before `forward_backward + optimizer.step()`.

---

## 4. Python Quick Reference & Drop-In Compatibility

```python
from rba_fast_sandbox import (
    FastSandboxEngine,
    SparseCOWCache,
    WarmProbeSlot,
    WarmProbeDaemon,
    NVMeCompileCache,
    TwoStageMicroLease,
    TrainerDrainCoordinator,
    configure_compile_cache_env,
    # Drop-in aliases for fast_sandbox_daemon.py / sparse_cow.py / gpu_claim_uds.py:
    BaseTreeCache,
    WarmWorkerSlot,
    ManagedLease,
    TimingWindowGuard,
    create_sparse_cow_workspace,
    ensure_writable_path,
    extract_workspace_diff,
    destroy_workspace,
)

# 1) <2ms Sparse COW checkout + safe symlink breaking + <1ms diff + <0.3ms destroy
cache = SparseCOWCache()
ro_base, hit = cache.ensure_ro_commit("/path/to/repo", "HEAD")
ws = cache.create_sparse_cow_workspace(ro_base, target_rel_paths=["kernels/attn.py"])
p = cache.ensure_writable_path(ws, "kernels/unannounced_helper.py")
open(p, "w").write("SCALE = 0.125\n")
patch_txt = cache.extract_workspace_diff(ws)
cache.destroy_workspace(ws)

# 2) Two-Stage Micro-Lease (0 GPU lock on compile failure; exclusive lock only on Stage C)
lease = TwoStageMicroLease(lock_file="/tmp/rba-gpu.lock")
receipt = lease.run_pipeline(
    syntax_files=["kernels/attn.py"],
    stage_b_func=["python3", "-m", "unittest", "tests/test_attn.py"],
    stage_c_timing=["python3", "bench/bench.py", "time"],
)
```
