# Embodied AI

[← All results](README.md) · [ResearchBoost-Agent](../../README.md#results)

6 projects · [RoboTwin](#faster-robotwin) · [Motus](#faster-motus) · [FastWAM](#faster-fastwam) · [OpenWAM](#openwam) · [SuperMimic](#faster-supermimic) · [RLinf](#faster-rlinf)

## Faster-RoboTwin

**π0.5 policy evaluation · RoboTwin 2.0**

| Item | Result |
|---|---|
| Speedup | **4.38×** (est.) |
| Hardware | 8 × H20 |
| Measurement scope | Estimated 73.5 → 16.8 h benchmark wall-clock |
| Validation | Compared episodes match bitwise |

Full-benchmark time is extrapolated from sampled jobs. Compared episodes match bitwise.

[Code & project README ↗](https://github.com/AI4AI-for-Anything/Faster-RoboTwin) · [Detailed evidence ↗](https://github.com/AI4AI-for-Anything/Faster-RoboTwin/blob/main/docs/measurement.md)

## Faster-Motus

**RoboTwin 2.0 fine-tuning · 27,244 episodes**

| Item | Result |
|---|---|
| Speedup | **9.59×** |
| Hardware | 8 × B200 |
| Measurement scope | 7.468 → 0.779 s/iteration |
| Validation | Bitwise identical · 1,100 iterations |

Validation covers all eight ranks across two epoch boundaries, including losses, batches, validation metrics, final parameters and optimizer state.

[Code & project README ↗](https://github.com/AI4AI-for-Anything/Faster-Motus) · [Detailed evidence ↗](https://github.com/AI4AI-for-Anything/Faster-Motus/blob/main/docs/full-data-results.md)

## Faster-FastWAM

**FastWAM-LIBERO training recipe**

| Item | Result |
|---|---|
| Speedup | **3.46×** |
| Hardware | 8 × B200 |
| Measurement scope | 1,541.4 → 445.7 ms/iteration |
| Validation | LIBERO evaluation reproduced |

LIBERO overall success: 96.90% for Faster-FastWAM and 97.15% for the released checkpoint.

[Code & project README ↗](https://github.com/AI4AI-for-Anything/Faster-FastWAM) · [Detailed evidence ↗](https://github.com/AI4AI-for-Anything/Faster-FastWAM/blob/main/docs/training.md)

## OpenWAM

**OpenWAM-α fine-tuning · seven SFT benchmarks** · by [@GONGSHUKAI](https://github.com/GONGSHUKAI), merged upstream in [OpenWAM#58](https://github.com/OpenWAM-Official/OpenWAM/pull/58)

| Item | Result |
|---|---|
| Speedup | **2.54–2.77×** |
| Hardware | 4 × H200 |
| Measurement scope | Warmed-up training throughput on seven SFT benchmarks, against the original `main` |
| Validation | LIBERO evaluation reproduced |

The original `main` recomputed every layer (all-layer gradient checkpointing); the measured configuration used no checkpointing and no 80 GiB memory cap, so the speedups include the recomputation it avoids. Each change was kept only if training stayed bitwise identical to `main` or within its seed-to-seed variation. LIBERO success after a full Sim-LIBERO fine-tuning run with the speed preset: 99.05%, against 99.2% for the released OpenWAM-Alpha-Sim-LIBERO checkpoint under the same evaluation. OpenWAM now loads the speed preset by default and keeps all-layer checkpointing on by default.

[Code & project README ↗](https://github.com/OpenWAM-Official/OpenWAM#training-acceleration) · [Pull request & review ↗](https://github.com/OpenWAM-Official/OpenWAM/pull/58)

## Faster-SuperMimic

**SuperMimic world-model + BPTT training · 40 LAFAN1 clips** · by [@hwbhwbhwb](https://github.com/hwbhwbhwb)

| Item | Result |
|---|---|
| Speedup | **1.38×** |
| Hardware | 1 × GPU |
| Measurement scope | 0.0852 → 0.0617 s/iteration, steady state (reference → candidate → reference) |
| Validation | Statistical judge PASS · 20k-iteration training reproduced |

The official [SuperMimic](https://github.com/HybridRobotics/supermimic) with [mjlab_research](https://github.com/HybridRobotics/mjlab_research), task `SuperMimic-GenCoord-G1` on 4096 MuJoCo Warp envs, code defaults. Nine commits remove host syncs in the env step, replay sampling and normalizers, compile and horizontally fuse small kernels, skip unread observation groups and align a TF32 GEMM; precision, simulator and random-draw order are unchanged. The reference itself is not bitwise reproducible across processes, so the judge compares 20 training endpoints of an 800-iteration run against six reference seeds (largest deviation 1.53σ). Trained for 20,000 iterations with two seeds per arm and evaluated with the original code on all 40 clips, the benchmark return is 0.860 for the original and 0.862 for the optimized code.

[Code & project README ↗](https://github.com/hwbhwbhwb/Faster-SuperMimic) · [Detailed evidence ↗](https://github.com/hwbhwbhwb/Faster-SuperMimic/blob/main/docs/measurement.md)

## Faster-RLinf

**RLinf embodied RL training · π0.5, GR00T N1.5, OpenVLA-OFT on LIBERO** · by [@xiwen1](https://github.com/xiwen1)

| Item | Result |
|---|---|
| Speedup | **1.57–2.18×** |
| Hardware | 1 × NVIDIA B200 per run, at the per-GPU load of the stock 8-GPU configuration |
| Measurement scope | End-to-end steady-state training iteration (same-node simultaneous pair): π0.5 331.0 → 151.8 s (2.18×), GR00T N1.5 342.9 → 194.9 s (1.76×), OpenVLA-OFT 1,087.3 → 692.2 s (1.57×). Policy inference alone under four frozen judges (rollout-step P50, hidden offset): 1.59–2.97× |
| Validation | Four frozen rollout judges PASS (Tier N0, bitwise identical) · changes made outside the judge loop checked bit for bit, component by component |

The headline number is end-to-end: upstream RLinf (`2348ece`, release v0.4) and Faster-RLinf ran at the same time on two idle GPUs of one node, each with the per-GPU share of the stock 8-GPU configuration (PPO for π0.5 on LIBERO-Object and GR00T N1.5 on LIBERO-Spatial, GRPO for OpenVLA-OFT on LIBERO-10). Not measured: runs on eight GPUs (cross-GPU communication of the trainer).

**Inside the judge loop: policy inference.** Claude Code agents (Claude Opus 5.5) optimized one RLinf rollout step per model, each under a judge frozen before the agent started (this repository's `numerics/` at `f27b8ff`, interleaved R C C R timing, and a bitwise N0 gate on every rollout output, the random-number state, and the trainer-side replay). Final verdicts on the published code, on a hidden observation offset: π0.5 **2.97×** (LIBERO `flow_sde`, batch 8; `eea0af04…`), π0.5 **1.59×** (ManiSkill `flow_noise`, batch 40; `ac3a4fcb…`), GR00T N1.5 **2.82×** (`03c948b7…`), and OpenVLA-OFT **1.70×** (`5000db98…`, batch 8). The published judges reproduce all four recorded hashes offline (`fetch_numerics.sh` + `localize.py verify`).

**Outside the judge loop: environment, terminal values, weight sync, offload.** These changes came afterwards, from profiling end-to-end training with the same kind of agent: a vectorized LIBERO step, parallel reset and reset prefetch, training videos composed off the critical path, reuse of repeated terminal value requests, dense GPU patch weight sync, and page-locked FSDP offload. All but the two offload changes are checked bit for bit against the upstream code path by dedicated scripts: environment observations, rewards, and training videos (5,392 SHA-256 digests over four epochs), reused terminal values with Python/NumPy/torch CPU/CUDA RNG state, and synced weights (including ±0.0 flips and NaN). In training, policy inference became 2.6–4.2× faster, environment stepping about 1.5× faster, environment resets moved off the critical path (78–161 s → under 1 s per iteration), OpenVLA-OFT weight sync went 54.6 → 29.2 s, and the training phase is unchanged. RLinf training is not reproducible run to run, so correctness rests on these component checks rather than on training curves.

[Code & project README ↗](https://github.com/xiwen1/faster-rlinf) · [Work log ↗](https://github.com/xiwen1/faster-rlinf/blob/main/rba-trace/WORK_LOG.md) · [Optimization trace ↗](https://github.com/xiwen1/faster-rlinf/tree/main/rba-trace) · [Detailed evidence ↗](https://github.com/xiwen1/faster-rlinf/blob/main/FASTER_RLINF.md) · [Frozen judges ↗](https://github.com/xiwen1/faster-rlinf/tree/main/faster_rlinf_bench/judges) · [Trace summary ↗](https://github.com/xiwen1/faster-rlinf/blob/main/rba-trace/TRACE.md) · [RBA case #26](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/26)
