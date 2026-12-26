---
name: fast-sandbox-inner-loop
description: Sub-second inner-loop iteration with `rba-sandbox` (`rba_fast_sandbox`): `<2ms` Sparse Copy-on-Write scratch workspaces, pre-warmed CPU Zygote / GPU Warm-CUDA probe workers, persistent NVMe Triton/Inductor/CUDA caches, and Two-Stage GPU Micro-Leases — without ever bypassing the cold frozen judge.
---

# Fast inner-loop probing with `rba-sandbox`

Use when: testing candidate edits, validating shapes/numerics of a custom Triton/CUDA kernel, exploring risky multi-file rewrites in disposable branches, or splitting CPU compile checks from GPU timing windows on shared hardware.

## Hard red line: inner loop vs. official verdict

`rba-sandbox` accelerates **your inner-loop hypothesis testing only**:

- **The frozen judge (`python bench/bench.py check`) remains the sole official verdict.** Never report numbers from `rba-sandbox warm run` as a benchmark speedup, and never use a warm daemon to bypass `bench.py`.
- Before running a formal timing evaluation or final check (`bench.py time`, `bench.py check`, or writing `FINAL.json`), **always shut down warm GPU workers** (`rba-sandbox warm stop --mode all`) so zero background CUDA context holds VRAM or perturbs clocks. `goal/sandbox/sandbox.sh` also enforces this automatically whenever `ws/task/final-evaluation` is active (`RBA_FINAL_COLD=1`).

## 1. Persistent NVMe compile cache (`rba-sandbox env`)

Inside `goal/sandbox/sandbox.sh`, task-local persistent compile caches (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH`, `CCACHE_DIR`, `TORCH_EXTENSIONS_DIR`) are automatically exported during optimization sessions. In custom subshells, load them in one line:

```bash
eval "$(rba-sandbox env)"
```

This eliminates repeated 30–180s Triton/Inductor/nvcc cold recompilations across turns when unchanged kernels are re-imported.

## 2. Disposable `<2ms` Sparse COW scratch workspaces (`rba-sandbox cow`)

Instead of copying a multi-gigabyte candidate repository or polluting your `opt` branch during exploratory edits, create an instant zero-privilege Sparse Copy-on-Write overlay:

```bash
# 1) Create a <2ms COW overlay with pre-materialized writable target files
WS=$(rba-sandbox cow checkout --base ./my_repo --writable model/attention.py)

# 2) If you decide to edit another file later, break its symlink first so the base stays 100% immutable
rba-sandbox cow ensure-writable --ws "$WS" model/layers/mlp.py

# 3) Extract a clean unified git patch in <1ms (skips untouched symlinked subtrees in O(1))
rba-sandbox cow diff --ws "$WS" > trial.patch

# 4) Tear down the scratch tree in <0.3ms
rba-sandbox cow destroy --ws "$WS"
```

Multi-repository workspaces (for example `slime` + `sglang` + `Megatron-LM`) can materialize top-level roots via `--real-top-dir slime --real-top-dir sglang`.

## 3. Sub-second pre-warmed probes (`rba-sandbox warm`)

Cold `python -c "import torch, triton"` + `cuInit(0)` costs 3.5–5.5s on every turn. `rba-sandbox warm` keeps `torch`, `numpy`, and (optionally) `triton` + CUDA context warm while safely evicting candidate modules (including PEP-420 namespace packages) and clearing `linecache` + `torch._dynamo.reset()` between edits:

```bash
# CPU Zygote probe (default: os.fork() per call, 0 GPU lease, ~5-15ms startup, 100% OS memory isolation)
rba-sandbox warm run --mode cpu --tree "$WS" --code "import model.attention as a; print('syntax & shapes ok')"

# Opt-in GPU Warm-CUDA probe for micro-kernel unit/numerics checks (45s idle auto-exit)
rba-sandbox warm run --mode gpu --tree "$WS" --script probe_kernel.py

# Always stop warm GPU workers before running bench.py time / bench.py check!
rba-sandbox warm stop --mode all
```

## 4. Two-stage GPU micro-lease checks (`rba-sandbox check`)

When several workers or sweep arms share GPUs, never hold a GPU lock during syntax checking, AST validation, or C++/CMake/Triton AOT compilation. Split verification into Stage A (0-GPU compile), Stage B (functional check), and Stage C (brief exclusive `[t0, t1]` GPU timing micro-lease):

```bash
rba-sandbox check --stage auto \
  --tree "$WS" \
  --syntax-file "$WS/model/attention.py" \
  --compile-cmd "python3 -m py_compile model/attention.py" \
  --func-cmd "python3 tests/test_attention_numerics.py" \
  --timing-cmd "python3 bench/bench.py time --tree $WS"
```

If Stage A or Stage B fails, `rba-sandbox check` exits immediately with **0.0 ms of exclusive GPU timing lock held**. For official cold checks, `--final` (or `--stage cold`) shuts down all warm daemons, sets `RBA_FINAL_COLD=1`, and runs the command in a fresh cold subprocess.
