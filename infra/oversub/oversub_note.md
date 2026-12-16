## Shared GPU Host Note (Dynamic Lease Mode)

This environment shares its physical GPUs across concurrent agents via an atomic lease broker:
- Outside of `bench/bench.py` (while reading code, planning, or compiling on CPU), `CUDA_VISIBLE_DEVICES` is intentionally empty (`""`).
- Whenever you invoke `bench/bench.py` (`check`, `time`, `profile`, `record`), the bench harness automatically acquires an exclusive GPU lease for all GPUs required by this task, sets `CUDA_VISIBLE_DEVICES` to the leased GPU(s), runs your workload with full VRAM and zero GPU sharing, and releases the lease on exit.
- If you need to run a custom standalone GPU probe/microbenchmark outside `bench/bench.py`, wrap it with `gpu-claim run --gpus "$GPU_CLAIM_DEFAULT_GPUS" --kind smoke -- <your command>` so it acquires an exclusive lease cleanly.
- Time spent waiting in the GPU lease queue is automatically credited back and does not reduce your optimization budget.
- Final scoring is always performed in a clean, unshared exclusive environment using the official unpatched benchmark harness.
