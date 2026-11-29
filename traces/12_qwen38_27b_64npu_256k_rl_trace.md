# Qwen3.8-27B Full 256K End-to-End Agentic RL Report — Track 3 Phase 2 RBA Optimization (64 × Ascend 910C)

## 1. Executive Summary

- **Workload**: Real end-to-end multi-turn Agentic RL (`Qwen3.8-27B`, `Partial Rollout + TIS (cap=8.0) + GRPO`, **`max_seq_len=262,144`**, real Docker sandbox execution & grading, `max_turns=300`, `total_steps=3` Steps 0–2, reached `Finish learn!` cleanly at `2026-11-28 21:57:13`).
- **Cluster & Topology**:
  - **RBA Optimized (`output_r1`)**: 4 Pods × 16 = **64 × Ascend 910C** (Pods 0–3: `<cluster-node>`, `<cluster-node>`, `<cluster-node>`, `<cluster-node>`); Colocated Actor (`DP1 × TP4 × PP16`, non-uniform PP16 split `[4×12, 5×3, 1]`, `recompute_granularity=full`, `recompute_num_layers=1`) + vLLM Generator (`DP16 × TP4 × PP1`, `max_model_len=262144`, `max_num_batched_tokens=16384`, `gpu_memory_utilization=0.80`, lazy `ACLGraph` + Fast GDN + Fused Norm); `train_groups=8 × group_size=8` (`GBS=64`, **1.0 sample/NPU**, identical per-NPU workload to 128-NPU baseline).
  - **Baseline (`qwen38_128npu_256k_tis_grpo_16x8_10steps`)**: 8 Pods × 16 = **128 × Ascend 910C**; Colocated Actor (`DP2 × TP4 × PP16`) + Eager vLLM Generator (`DP32 × TP4 × PP1`, `max_num_batched_tokens=4096`, `gpu_memory_utilization=0.83`); `train_groups=16 × group_size=8` (`GBS=128`, **1.0 sample/NPU**).
  - *Methodological note*: Baseline Step 0 replayed cached rollout samples from `sample_cache/step_0.pt`, so live end-to-end rollout / wall-clock comparisons use **Steps 1–2** (100% live rollouts in both runs). Actor Train & numerics are compared across both **Steps 0–2** and **Steps 1–2**, including token-normalized per-NPU throughput (since RBA Opt trajectories averaged **98.3K tokens** on Steps 1–2 vs **78.0K** in Baseline, +26.0% longer).
- **Patches Active**: All 3 Track 3 Phase 2 RBA patches (`vLLM lazy ACLGraph + Fast GDN + Fused Norm + b=16384`, `Megatron Actor GDN zero-recompute N0-exact M=64 NPUGraph`, `HCCL_OP_EXPANSION_MODE=AIV`) + both colocated RL production fixes (`NPUGraph` offload `untyped_storage().resize_(0)` + lazy capture; `torch.is_grad_enabled()` + object-identity guard on GDN recompute caches), running zero-modification out of `runs/qwen38_rl_rba/ares_cand`.

### Headline Apples-to-Apples Comparison (Identical 1.0 Sample/NPU Workload)

| Metric | Baseline 128-NPU 256K (Eager) | **RBA Opt 64-NPU 256K** | **Speedup / Delta** |
|---|---:|---:|---:|
| **End-to-End Step Wall Time** (Live Steps 1–2 mean) | 23,408.5s (390.1 min) | **8,299.0s (138.3 min)** | **2.82× faster** (-64.5%) |
| **Multi-Turn Rollout Time** (Live Steps 1–2 mean) | 19,865.5s (331.1 min) | **5,529.0s (92.2 min)** | **3.59× faster** (-72.2%) |
| **Weight Sync + vLLM Reload** (Steps 1–2 mean) | 476.0s | **431.0s** | **1.10× faster** (-9.5%) |
| **MakeExp (Actor Logprobs Fwd)** (Steps 1–2 mean) | 563.0s | **396.0s** (384.7s Steps 0–2) | **1.42× faster** (**1.79×** tok/s/NPU) |
| **Actor Train Step (Fwd+Bwd+Opt)** (Steps 0–2 mean) | 2,471.6s (2,467.6s S1–2) | **1,806.4s** (1,942.6s S1–2) | **1.37× faster** (**1.65×** tok/s/NPU) |
| **Token-Normalized Actor Train Throughput** (Steps 0–2) | 31.3 tok/s/NPU | **51.5 tok/s/NPU** | **1.65× higher** |
| **vLLM Live Decode (`bs=1` / `bs=2` / `bs=4` p50)** | 5.2 / 9.8 / 19.4 tok/s | **25.1 / 44.3 / 72.7 tok/s** | **4.83× / 4.52× / 3.75×** |
| **vLLM Live Decode (`bs=6` p50 / max)** | 57.9 / 63.4 tok/s | **87.4 / 97.9 tok/s** | **1.51× / 1.54×** |
| **vLLM Live Prefill (p50 / p90)** | 11,524 / 20,882 tok/s | **11,589 / 25,018 tok/s** | **1.01× / 1.20×** |
| **Lazy ACLGraph Capture Overhead** (Steps 0 / 1 / 2) | N/A (eager) | **0.21 / 0.06 / 0.06 GiB** (4–6s) | **Flat, negligible HBM** |
| **vLLM `Restore Done` Allocated HBM** (Steps 1 → 2) | 47,576 → 47,576 MB | **44,303 → 44,303 MB** | **0 MB drift** (-3.27 GiB vs base) |
| **`actor_train_vs_infer` Max Diff** (7.80M tokens) | `0.0` (0 nonzero) | **`0.0` (0 nonzero)** | **Bit-for-bit N0 exact** |
| **`train_infer_mismatch` `same_ver_approx_kl`** (S0–2) | `0.000384` mean | **`0.000375` mean** | **Matches baseline** (`nonfinite=0`) |

---

## 2. Per-Step Timing Breakdown

### RBA Optimized 64-NPU 256K (`GBS=64`, 100% live rollout on Steps 0–2)
| Step | Wall Time | Weight Sync | Rollout | MakeExp | Actor Train | Mean / Med / Max Total Tokens | Natural Finish (`FINISHED`) | Truncated (`EXCEEDED_MAX_TOKEN`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 10,982.0s (183.0m) | 0.0s | 9,085.0s | 362.0s | 1,534.1s | 82,368 / 82,738 / 150,971 | 64/64 (100.0%) | 0/64 (0.0%) |
| 1 | 8,862.0s (147.7m) | 433.0s | 6,095.0s | 393.0s | 1,940.3s | 97,406 / 71,046 / **262,144** | 56/64 (87.5%) | 8/64 (12.5%) |
| 2 | 7,736.0s (128.9m) | 429.0s | 4,963.0s | 399.0s | 1,944.8s | 99,115 / 62,216 / **262,144** | 58/64 (90.6%) | 6/64 (9.4%) |
| **Mean (S0–2)** | **9,193.3s** | **431.0s** (S1–2) | **6,714.3s** | **384.7s** | **1,806.4s** | **92,963 / 72,000 / 262,144** | **178/192 (92.7%)** | **14/192 (7.3%)** |
| **Mean (S1–2)** | **8,299.0s** | **431.0s** | **5,529.0s** | **396.0s** | **1,942.6s** | **98,261 / 66,631 / 262,144** | **114/128 (89.1%)** | **14/128 (10.9%)** |

### Baseline 128-NPU 256K (`GBS=128`, Step 0 replayed from `sample_cache`, live rollout on Steps 1–2)
| Step | Wall Time | Weight Sync | Rollout | MakeExp | Actor Train | Mean / Med / Max Total Tokens | Natural Finish (`FINISHED`) | Truncated (`EXCEEDED_MAX_TOKEN`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0* | 3,042.0s* | 0.0s | *(replayed)* | *(replayed)* | 2,479.8s | 75,837 / 66,165 / **262,144** | — | — |
| 1 | 30,426.0s (507.1m) | 475.0s | 26,957.0s | 529.0s | 2,392.2s | 74,040 / 58,998 / **262,144** | 120/128 (93.8%) | 8/128 (6.2%) |
| 2 | 16,391.0s (273.2m) | 477.0s | 12,774.0s | 597.0s | 2,542.9s | 82,029 / 63,207 / **262,144** | 125/128 (97.7%) | 3/128 (2.3%) |
| **Mean (S1–2)** | **23,408.5s** | **476.0s** | **19,865.5s** | **563.0s** | **2,467.6s** | **78,035 / 61,103 / 262,144** | **245/256 (95.7%)** | **11/256 (4.3%)** |

---

## 3. RL Convergence, Numerics & TIS Health (`output_r1`)

| Step | Action Tokens | `scores_mean` | `pass_at_1` | Policy Loss | Grad Norm | `actor_train_vs_infer` Max (nz) | `same_ver` KL | `all_valid` KL | TIS Mean | TIS Max | TIS ClipFrac | Non-Finite |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2,658,291 | 0.4219 | 0.6250 | -0.000021 | 0.3110 | `0.0` (0) | `0.000380` | `0.000380` | 0.999985 | 4.3809 | 0.0000 | 0 |
| 1 | 2,289,330 | 0.7812 | 0.8750 | -0.000004 | 0.1479 | `0.0` (0) | `0.000392` | `0.000370` | 1.000007 | 3.5681 | 0.0000 | 0 |
| 2 | 2,848,369 | 0.6875 | 0.8750 | -0.000000 | 0.1846 | `0.0` (0) | `0.000353` | `0.000403` | 1.000014 | 4.0259 | 0.0000 | 0 |

---

## 4. Memory Stability & 256K Production Verification

1. **vLLM 256K KV Cache & Lazy ACLGraph (`gpu_memory_utilization=0.80`, `b=16384`)**:
   - KV cache allocated **1,963,008 tokens** (**7.49× concurrency** at `262,144` tokens/req) with **16,295 MiB free HBM** after initial `Restore Done`.
   - Lazy `ACLGraph` captured `[8, 4, 2, 1]` on first decode of each step in `6.0s / 4.0s / 5.0s`, consuming only **`0.21 / 0.06 / 0.06 GiB`**.
   - `Restore Done` allocated HBM stayed **byte-identical across training steps**: `44,303 MB -> 44,303 MB` (`44,462 MB` reserved), confirming zero CANN 8.2 `NPUGraph` offload leak at 256K.
2. **Megatron PP16 Actor HBM (`recompute_granularity=full`, `recompute_num_layers=1`)**:
   - Verified zero OOM across full `262,144`-token packed micro-batches (`259,428` packed tokens observed on PP14/PP15):
     - **PP0 (rank 0)**: max allocated `45,654 MB`, max reserved `47,554 MB`, min free `6,582 MiB`
     - **PP14 (rank 56, 5 layers)**: max allocated `45,654 MB`, max reserved `47,594 MB`, min free `6,616 MiB`
     - **PP15 (rank 60, 1 layer + 248,320 vocab head)**: max allocated `45,654 MB`, max reserved `57,392 MB`, min free `935 MiB`
   - `_FWD_H_ONE_SHOT_CACHE` & `_WU_ONE_SHOT_CACHE` (`torch.is_grad_enabled()` + object-identity guard) interacted cleanly with `recompute_num_layers=1`: `0.0` max diff (`0` nonzero across `7.80M` tokens) and **1.65×** higher token-normalized Actor Train throughput per NPU.
3. **Cluster Cleanup**:
   - Stopped all ARES / Mooncake / vLLM processes on Pods 0–3 via `stop_4pods_64npu_256k_opt.sh` and verified `residual_procs=0` on all 4 pods.
