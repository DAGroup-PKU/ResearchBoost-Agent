# `emu v2` Tutorial

`emu` is a 479-line pure-Python multi-GPU execution simulator. Instead of fitting a coarse analytical formula over a few hyperparameters, you write **PyTorch/torch.distributed-style Python code** (`solution.py`), and `emu` runs one thread per GPU rank on a deterministic virtual clock.

---

## 1. Quickstart: Run a Task Locally

Requirements: Python 3.10+ (tested on 3.14) and `numpy`.

```bash
# Run the baseline on ep2 (seed 7141)
python3 eval/run_local.py ep2 tasks/ep2/solution.py 7141

# Run the reference solution on ep2
python3 eval/run_local.py ep2 refs/ep2_real.py 7141

# Grade all baselines and reference solutions across all 8 tasks
python3 eval/grade_v2.py
```

To grade your own solutions placed under `<runs_dir>/<model_tag>/<task>/solution.py`:

```bash
python3 eval/grade_v2.py --runs-dir /path/to/runs --models my_model --out results/my_scores.json
```

---

## 2. How `emu` Works

1. **One Thread per Rank (`emu.run(fn, R, ...)`)**:
   Each rank runs `fn()` independently in its own thread with rank-local state (`host` clock, `streams` clocks, `mem` / `peak`, and `rng`).
2. **Asynchronous Kernel Queuing (`emu.kernel(...)`)**:
   Kernels enqueue on the current stream at `max(stream, host)` and return immediately to Python. Launch-bound small kernels advance `host` by `host_us`.
3. **Collectives & P2P (`emu.dist`)**:
   - Collectives (`all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`) wait until all participating ranks arrive, start at `max(arrival_times)`, and take calibrated network time (`net.py` / `gpu.py`).
   - `async_op=True` returns an `AsyncWork` handle; `.wait()` blocks only the current stream.
   - `isend` / `irecv` start when both sides have posted; mismatched orders raise `emu.DeadlockError` with exact rank diagnostics.
4. **SM Preemption Overlap (`emu.py` + `net.py`)**:
   - Collectives occupy a calibrated number of SMs (`22–24` intra-node, `8–16` cross-node, `1–2` for P2P swap) out of `SMS = 132`.
   - Concurrent static cuBLAS GEMMs (128-block grids) suffer wave-quantization slowdowns (`1.2×–1.99×`) when free SMs drop below 128; dynamic/fine kernels scale by `132 / (132 - sms)`.
5. **PCIe, Disk IO & Background Workers**:
   - `emu.h2d(nbytes)` / `emu.d2h(nbytes)` contend on shared per-GPU PCIe intervals.
   - `with emu.Worker(): emu.disk_write(nbytes)` models an asynchronous host write thread (like `O_DIRECT` checkpointing) that `cuda.synchronize()` does not wait on unless joined.
6. **Memory & Numerical Verification**:
   - `emu.alloc` / `emu.transient` / `emu.free` track live and peak bytes; exceeding `capacity` raises `emu.cuda.OutOfMemoryError`.
   - Every task runs small numpy stand-in tensors so numerical bugs (wrong reductions, missing syncs, corrupted splits) fail correctness immediately.

---

## 3. PyTorch / TorchDist API Mapping

| PyTorch / TorchDist | `emu` Equivalent | Notes |
|---|---|---|
| `torchrun --nproc_per_node R` | `emu.run(fn, R, ...)` | One thread per rank |
| `dist.all_reduce(x, group, async_op)` | `emu.dist.all_reduce(...)` | Supports `async_op=True` |
| `dist.all_gather` / `reduce_scatter` | `emu.dist.all_gather` / `reduce_scatter` | Supports subgroups & SM preemption |
| `dist.all_to_all` | `emu.dist.all_to_all` | Fluid-bandwidth per-rank completion |
| `dist.isend` / `irecv` + `.wait()` | `emu.dist.isend` / `irecv` + `.wait()` | Automatic `DeadlockError` detection |
| `torch.cuda.Stream` / `Event` / `synchronize` | `emu.cuda.Stream` / `Event` / `synchronize` | Stream-level deps & `elapsed_time()` |
| `x.to('cuda'/'cpu', non_blocking=True)` | `emu.h2d(nbytes)` / `emu.d2h(nbytes)` | Shared PCIe channel |
| Background `O_DIRECT` writer thread | `with emu.Worker(): emu.disk_write(...)` | Independent disk channel |
| `torch.profiler` | `prof.table()` / `export_chrome_trace()` | Operator table & `chrome://tracing` JSON |
| `OutOfMemoryError` / `max_memory_allocated` | `emu.cuda.OutOfMemoryError` / `max_memory_allocated` | Byte-accurate OOM check |

---

## 4. Standalone Autograd Memory Engine (`mem/memgraph.py`)

For full PyTorch models (including Megatron-Core `schedules.py`), `mem/memgraph.py` uses `FakeTensorMode` + `TorchDispatchMode` + a `CachingAllocator` simulation to predict `allocated` and `reserved` peak memory on CPU with zero GPU memory:
- 88-rank Megatron pipeline configurations: peak error `<= 0.1%`
- 8 complex training workloads (recompute, MoE, varlen attention, mixed precision): `allocated <= 0.3%`, `reserved <= 0.7%`

---

## 5. Adding a New Task

1. Create `tasks/<name>/` with:
   - `TASK.md`: clear problem statement, constraints, and editable entrypoints.
   - `task.py`: builds `emu.World`, loads `gpu.py` / `net.py` tables, defines hidden/public test cases, checks numerical correctness & memory limits, and runs `emu.run(...)`.
   - `solution.py`: working baseline implementation.
2. Add a reference solution in `refs/` and register it in `eval/grade_v2.py`.
3. Verify determinism across seeds with `python3 eval/run_local.py <name> tasks/<name>/solution.py 7141`.
