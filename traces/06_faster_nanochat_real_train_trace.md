# NanoChat D24 Full Real-Data Training Verification Report (ClimbMix-400B, 8 × Ascend 910C)

## 1. Executive Summary
- **Model**: NanoChat D24 (`n_layer=24`, `n_embd=1536`, `n_head=12`, `n_kv_head=12`, `seq_len=2048`, `vocab_size=32768`, `window_pattern=SSSL`, **1,384,122,122 params**)
- **Hardware**: Pod 1 (`<NPU_POD_IP>`), **8 × Ascend 910C-64G** (`ASCEND_RT_VISIBLE_DEVICES=0..7`, HCCL)
- **Precision & Config**: BF16 compute (`allow_hf32=False`), FP32 optimizer state (`MuonAdamW` with muP scaling), `device_batch_size=8`, `grad_accum=8`, **GBS = 1,048,576 tokens/update**, identical `seed=42`, identical 500-step warmup (25 steps) + cosine LR decay (`1.0 -> 0.1`) schedule, identical sequential ClimbMix data stream.
- **Real-Data Speedup (Steady-State)**: **`1.6207×`** (`4584.01 ms/update` vs `7429.53 ms/update`)
- **Real-Data Throughput**: **`228,746 tokens/s`** vs **`141,136 tokens/s`** (`+62.07%`)
- **Peak HBM per NPU**: **`40.38 GB`** vs **`46.19 GB`** (`-5.81 GB`)
- **BF16 MFU (vs 376 TFLOPS/die)**: **`65.3%`** (`245.55 TFLOPS/NPU` at `6N + attn`) / **`63.2%`** (`237.46 TFLOPS/NPU` at `6N`) vs Baseline **`40.3%`** / **`39.0%`**
- **Paired Convergence Fidelity (Steps 1–200, 209.7M tokens)**: **PASS** — Held-out Val Loss at Step 200 is **`3.41219`** (Optimized) vs **`3.41264`** (Baseline), `Δ = -0.00045` (`ΔBPB = -0.00014`); across all 200 paired updates, mean `|Δtrain_loss| = 0.00757`, max `|Δtrain_loss| = 0.07598` (at step 8).
- **Full 500-Update Convergence (Optimized `c650076`, 524.3M real tokens)**: Held-out Val Loss drops smoothly from **`10.39707` (`3.28021 BPB`)** at init to **`2.91363` (`0.91923 BPB`)** in `38.25 min` pure train time (`all_finite=True`).

## 2. Dataset & Tokenizer Statistics (`karpathy/climbmix-400b-shuffle`)
| Split / Artifact | Value |
|---|---|
| Tokenizer | 32,768-vocab ByteLevel BPE trained on `shard_00000` + `shard_00001` (`<|endoftext|>` = ID 0) |
| Train Shards | 20 shards (`shard_00000.parquet` .. `shard_00019.parquet`) |
| Train Documents | `1,693,696` |
| Train Real Tokens | **`1,099,561,775`** (~1.10B tokens; 100% single-epoch for 500 updates = 524.3M tokens) |
| Train UTF-8 Bytes / Token | `4.587142` |
| Held-out Val Shard | `shard_06542.parquet` (`84,992` docs) |
| Held-out Val Tokens | **`55,126,175`** (55.1M tokens; `2,097,152` tokens evaluated per checkpoint) |
| Held-out Val UTF-8 Bytes / Token | `4.572814` (`BPB = loss / (ln(2) * 4.572814)`) |

## 3. Performance & Efficiency Comparison (Real ClimbMix Data, 8 × Ascend 910C)
| Metric | Baseline (`targets/reference`) | Optimized (`candidate@c650076`) | Delta / Ratio |
|---|---:|---:|---:|
| Steady-State Step Time (mean, steps >= 4) | `7429.53 ms` | **`4584.01 ms`** | **`1.6207×`** (`-2845.52 ms`) |
| Steady-State Step Time (median) | `7429.41 ms` | **`4582.98 ms`** | **`1.6211×`** |
| Real-Data Throughput | `141,136 tok/s` | **`228,746 tok/s`** | **`+62.07%`** |
| Wall-Clock Train Time (Steps 1–200, 209.7M tok) | `24.84 min` (`1490.5s`) | **`15.33 min`** (`919.9s`) | **`1.6202×`** (`-9.51 min`) |
| Wall-Clock Train Time (Steps 1–500, 524.3M tok) | `~61.91 min` (proj.) | **`38.25 min`** (`2295.0s`) | **`-23.66 min`** saved |
| Peak HBM per NPU | `46.19 GB` | **`40.38 GB`** | **`-5.81 GB`** |
| Achieved BF16 TFLOPS/NPU (`6N + attn`) | `151.51` | **`245.55`** | **`1.6207×`** |
| BF16 MFU (`6N + attn` / 376 TFLOPS) | `40.3%` | **`65.3%`** | **`+25.0 pp`** |
| BF16 MFU (`6N` / 376 TFLOPS) | `39.0%` | **`63.2%`** | **`+24.2 pp`** |
| `model.estimate_flops()` TFLOPS/NPU | `84.24` | **`136.54`** | **`1.6207×`** |

## 4. Per-50-Step Paired Train Loss & Held-Out Validation Loss / BPB Progression
| Step | Tokens Seen | Ref Train Loss | Opt Train Loss | ΔTrain | Ref Val Loss | Opt Val Loss | ΔVal Loss | Ref Val BPB | Opt Val BPB | ΔVal BPB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0M | — | — | — | 10.39707 | 10.39707 | -0.00001 | 3.28021 | 3.28021 | -0.00000 |
| 50 | 52.4M | 5.07004 | 5.07992 | +0.00987 | 5.02196 | 5.02743 | +0.00547 | 1.58440 | 1.58612 | +0.00173 |
| 100 | 104.9M | 4.20513 | 4.22108 | +0.01595 | 4.23240 | 4.24206 | +0.00967 | 1.33530 | 1.33835 | +0.00305 |
| 150 | 157.3M | 3.67781 | 3.67754 | -0.00026 | 3.69249 | 3.69346 | +0.00097 | 1.16496 | 1.16526 | +0.00031 |
| 200 | 209.7M | 3.36425 | 3.36783 | +0.00359 | 3.41264 | 3.41219 | -0.00045 | 1.07667 | 1.07653 | -0.00014 |
| 250 | 262.1M | — | 3.25130 | — | — | 3.24185 | — | — | 1.02278 | — |
| 300 | 314.6M | — | 3.12617 | — | — | 3.12855 | — | — | 0.98704 | — |
| 350 | 367.0M | — | 3.06533 | — | — | 3.04767 | — | — | 0.96152 | — |
| 400 | 419.4M | — | 2.94493 | — | — | 2.98370 | — | — | 0.94134 | — |
| 450 | 471.9M | — | 2.98364 | — | — | 2.94099 | — | — | 0.92786 | — |
| 500 | 524.3M | — | 2.89823 | — | — | 2.91363 | — | — | 0.91923 | — |

## 5. Artifacts & Logs
- Tokenizer & Metadata: `<WORK_DIR>`, `<WORK_DIR>`
- Pre-tokenized Memmaps: `<WORK_DIR>`, `<WORK_DIR>`
- Run A (Optimized `c650076`, 500 updates): `<WORK_DIR>`, `runA_optimized_500.log`
- Run B (Baseline `targets/reference`, 200 paired updates): `<WORK_DIR>`, `runB_baseline_200.log`
