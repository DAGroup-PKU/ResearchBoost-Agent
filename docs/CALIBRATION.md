# Real-GPU Calibration, Validation & Boundaries

All `cost.json` and `io.json` tables in `pkg/` are calibrated on real Hopper-class GPUs and validated under a **freeze-first** discipline: model parameters are frozen before running unseen configurations on real hardware.

## 1. Real-GPU Validation Summary (6 Frameworks, 230+ Runs)

| Target / Framework | Scale | Relative Error (Sim / Real − 1) | Rank-Order Accuracy | Notes |
|---|---|---|---|---|
| **EP Decode** (SGLang 35B/122B/397B) | 15 cases | −4.8% ~ +2.1% | **15 / 15** | Unseen routing distributions |
| **EP Train** (Megatron MoE Dispatcher) | 10 cases | −3.4% ~ +0.9% | **20 / 20** | Fwd + bwd, fluid all-to-all |
| **CP Attention** (TE / FA3 varlen causal) | 28 new (+56 old) | −9.3% ~ +5.4% | **39 / 39** | All >10 ms cases within ±4% |
| **PP Pipeline** (Megatron `schedules.py`) | 8 new (+14 old) | −3.3% ~ +1.0% | **28 / 28** | Includes duty-cycle throttling |
| **ViT Balance** (LLaVA-OV-2.1) | 16 new (4 groups) | +0.7% ~ +3.4% | **22 / 22** | After 440 µs fixed GPU overhead |
| **PyTorch FSDP2** (`fully_shard`) | 10 new configs | −6.2% ~ −1.1% | **5 / 5** | Frozen; ignoring SM preemption = −38% |
| **SGLang 397B 2-Node 16-GPU** (bs=128) | 2 topologies | −1.5% / +2.9% | **1 / 1** | TP16 25.46 vs 25.85 ms; DP2 27.93 vs 27.15 ms |
| **2-Node 16-GPU Compute + Comm** | 22 runs | −3.6% ~ +4.7% (GPU-bound) | **18 / 20** | 3 ultra-short eager runs under-predict 12%–33% |
| **Compute/Comm Overlap** (2×4 GPUs) | 12 serial + 12 overlap | Serial −2.4% ~ +6.9%<br>Overlap −8.9% ~ +14.6% | **10 / 12** gain sign | 2 missed cases differ by only 1% and 4% |
| **PCIe Optimizer Stream Offload** (4 GPUs) | 10 runs | +0.5% ~ +6.9% | — | Sequential vs 3-buffer streaming |
| **NVMe Async Checkpoint** (4 GPUs) | 9 runs | Train −4.4% ~ +4.0%<br>Disk −16.0% ~ −0.2% | — | Concurrent `O_DIRECT` RAID0 |
| **Autograd Memory (`memgraph.py`)** | 88 ranks + 8 programs | 88 ranks **≤ 0.1%**<br>8 progs **≤ 0.3% / 0.7%** | — | `FakeTensorMode` + `CachingAllocator` |

## 2. Six Calibration Pitfalls

1. **Never use all-ones upstream gradients for FA3 backward**: calls >20 ms appear 4%–6% artificially faster; always use random gradients.
2. **Single-GPU calibration ≠ multi-GPU full load**: sustained multi-GPU power triggers thermal/power throttling (τ ≈ 50 ms); calibrate with all GPUs loaded.
3. **Creating extra CUDA streams changes MoE Graph latency**: adds ~3.5 µs/layer; match the target runtime's stream state.
4. **Measure NCCL tables at every power of 2**: protocol-switch knees make 4 MiB (161 µs) slower than 8 MiB (142 µs).
5. **Do not extrapolate 4-GPU/node cross-node tables to 8-GPU/node**: doubled NICs & channels drop 1 MiB `flat_all_reduce` from 110 µs to 93.9 µs, flipping `flat` vs `hierarchical` winners.
6. **Separate host launch from GPU execution**: pre-queue ~8 ms of GPU work before timing short ops (ViT, grouped GEMM) to isolate pure GPU duration.

## 3. Known Boundaries

- **Black-box kernels**: cannot write or benchmark new CUDA/Triton kernels; new kernels must be calibrated on real GPUs first.
- **Margins < 5%**: single-call error is ±4%–±9%, and real-GPU short-kernel jitter can reach 5%–13%; validate small margins on real hardware.
- **Ultra-short eager multi-process host contention**: <200 µs non-CUDA-Graph ops across 8 processes/node can under-predict by 12%–33% (CUDA Graph workloads are unaffected).
- **Not yet modeled**: multi-tenant cluster network congestion, shared parallel filesystem jitter, and arbitrary SM-count partitioning beyond NCCL collective SM preemption (`SMS = 132`).
