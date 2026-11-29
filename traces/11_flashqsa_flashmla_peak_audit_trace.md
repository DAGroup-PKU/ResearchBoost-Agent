# GPU-Aligned Qwen3.8-Flash-Next (176.7B) & Flash-QSA DeepSeek FlashMLA-Style Peak Utilization Audit

**Cluster**: Ascend 910C Node, Ascend 910C-64G (`Ascend910_9382`, 24 AIC Cube cores @ `376 TFLOPS` BF16, 48 AIV Vector cores, `1,600 GB/s` HBM peak per die)
**Isolation**: Strictly `ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15` (Task A) and `ASCEND_RT_VISIBLE_DEVICES=8` (Task B). NPUs 0–7 untouched.
**CANN Versions Tested**: `CANN 8.2.RC1` (baseline) and `CANN 8.5.1` (`/tmp/cann851_clean/use_cann851.sh`)

---

## 1. Parallelism Verification (`qwen4_exp_npu.py`)

Verified directly in `runs/flash_next_105b_rba/targets/candidate/qwen4_exp_npu.py` (and `runs/flash_next_64k_flashqsa/targets/candidate/qwen4_exp_npu.py`):

- **Exact Parallelism**: **`TP=8, EP=8`** across the 8 Ascend 910C dies (NOT `EP=4, TP=8`):
  - **Routed MoE (`Qwen4ExpSparseMoeEP`)**: `512` routed experts partitioned across `world_size=8` → **`64` local experts per rank** (`expert_start = tp_rank * 64`, `top_k = 10`, zero-sync AiCore `argsort` + `npu_grouped_matmul` + `dist.all_reduce`).
  - **Shared Expert**: `shared_expert_intermediate_size = 640` sharded `TP=8` → `80` local intermediate dim/rank.
  - **Full Attention / QSA (12 layers, `Qwen4ExpAttentionTP`)**: `24` Q heads sharded `TP=8` → **`3` local Q heads/rank**; `2` KV heads replicated across 4-rank subgroups (`ranks 0–3` hold KV0, `ranks 4–7` hold KV1 → **`1` local KV head/rank**, GQA `3:1`).
  - **Linear Attention / GDN (36 layers, `Qwen4ExpGatedDeltaNetTP`)**: `16` K heads → `2`/rank; `48` V heads → `6`/rank (`TP=8`).
  - **PLE N-gram Table (layer 2, `Qwen4ExpPLELayerTP`)**: `128` shards → `16` shards/rank (`TP=8`).
  - **LM Head**: `vocab_size = 248,320` sharded `TP=8` → `31,040` vocab/rank + `all_gather`.
- **Why `EP=4, TP=8` is NOT applicable on 8 cards**:
  1. An orthogonal 2D `EP=4 × TP=8` mesh requires `32` NPUs (`4 × 8 = 32`), not `8`.
  2. Overlaying `EP=4` on 8 cards would force 2-way expert weight replication (`128` local experts/rank instead of `64`), inflating per-card BF16 weights from **`43.51 GiB`** to **`~75+ GiB`**, which exceeds the `64 GiB` (`61.28 GiB` usable) HBM capacity of Ascend 910C.

---

## 2. Task A — Real `Qwen3.8-Flash-Next` (176.7B / 6.033B Active) GPU-Aligned Benchmark

**Workload**: Real 131-shard (`360 GB`) BF16 weights, **`batch_size = 8`**, **`prefill_len = 8,192`** (`65,536` prefill tokens, chunked at `chunk=2048` / `16,384` batched tokens per chunk so transient MoE buffers fit cleanly inside 64 GiB HBM), **`decode_len = 1,024`** (`8,192` decode tokens, total `max_seq_len = 9,216` per request), `8 × Ascend 910C` (`TP=8, EP=8`), 1 full warmup + 3 timed repeats.
**NPUGraph Decode Status**: **CAPTURED & REPLAYED CLEANLY** (`use_graph_sparse=True`, FlashQSA Ascend C `sparse_attn_splitk+reduce`) for all `1,024` decode steps at `bs=8, max_seq_len=9,216` on **both CANN 8.2.RC1 and CANN 8.5.1**.

### 2.1 End-to-End Throughput, Latency & Memory (`8 × 910C`)

| Metric | CANN 8.2.RC1 | CANN 8.5.1 | Delta (8.5.1 vs 8.2.RC1) |
|---|---:|---:|---:|
| **Prefill / TTFT (s)** (`8 × 8,192 = 65,536 tok`) | `7.5742 s` | **`7.3013 s`** | **`-3.60%` faster** |
| **Prefill Throughput — Total (`tok/s`)** | `8,652.51 tok/s` | **`8,975.96 tok/s`** | **`+3.74%`** |
| **Prefill Throughput — Per-Request (`tok/s/req`)** | `1,081.56 tok/s` | **`1,121.99 tok/s`** | **`+3.74%`** |
| **Decode Total Time (s)** (`8 × 1,024 = 8,192 tok`) | `58.6999 s` | **`57.6967 s`** | **`-1.71%` faster** |
| **Decode TPOT (`ms/tok`)** | `57.324 ms` | **`56.344 ms`** | **`-0.98 ms` (`-1.71%`)** |
| **Decode Throughput — Total (`tok/s`)** | `139.56 tok/s` | **`141.98 tok/s`** | **`+1.74%`** |
| **Decode Throughput — Per-Request (`tok/s/req`)** | `17.44 tok/s` | **`17.75 tok/s`** | **`+1.74%`** |
| **End-to-End Wall Time (s)** (Prefill 8K + Decode 1024) | `66.2742 s` | **`64.9980 s`** | **`-1.28 s` (`-1.93%`)** |
| **Peak HBM per Card (`GiB`)** (of `64 GiB`) | `49.45 GiB` | `49.45 GiB` | Identical (`14.5 GiB` headroom) |
| **NPUGraph Decode (`bs=8, max_seq=9216`)** | `True` (sparse) | `True` (sparse) | Zero-sync replay |

*Per-run stability*: CANN 8.2.RC1 Prefill `[7.582, 7.570, 7.570] s`, Decode `[58.737, 58.804, 58.559] s`; CANN 8.5.1 Prefill `[7.287, 7.344, 7.273] s`, Decode `[57.746, 57.644, 57.700] s`.

### 2.2 Exact Model-Level MFU & MBU (`8 × 910C` Peaks: `3,008 TFLOPS` BF16, `12,800 GB/s` HBM)

Exact repo-canonical active parameters (`exact_active_params` in `qwen4_exp_npu.py`):
- **Backbone Active**: `6,033,397,760` (`6.033B`) | **LM Head**: `635,699,200` (`0.636B`) | **Total Active**: `6,669,096,960` (`6.669B`).
- **Decode (`bs=8`, `top_k=10/512`) Unique Active Experts/Layer**: `E_unique = 512 × (1 − (502/512)^8) = 74.74` experts/layer → **`43.886 GB`** active BF16 weights + **`3.850 GB`** KV/GDN/Indexer state = **`47.736 GB`** total HBM read per decode step across 8 cards.

| Model-Level Efficiency Metric | Formula / Basis | CANN 8.2.RC1 | CANN 8.5.1 |
|---|---|---:|---:|
| **Prefill Achieved TFLOPS (Backbone 6.033B)** | `2 × 6.033B × 65,536 / T_pre` | `104.41 TFLOPS` | **`108.31 TFLOPS`** |
| **Prefill MFU — Backbone (`% of 3,008 TFLOPS`)** | `TFLOPS_bb / 3,008` | `3.47%` | **`3.60%`** |
| **Prefill MFU — Total Linear (`6.669B`)** | `2 × 6.669B × 65,536 / (T_pre × 3,008)` | `3.84%` | **`3.98%`** |
| **Prefill MFU — Backbone + QSA/GDN Attn** | `(Linear_bb + Attn_FLOPs) / (T_pre × 3,008)` | `3.66%` | **`3.79%`** |
| **Decode Achieved HBM BW (`GB/s`, `bs=8`)** | `47.736 GB / TPOT` | `832.74 GB/s` | **`847.22 GB/s`** |
| **Decode MBU (`% of 12,800 GB/s`)** | `BW_achieved / 12,800` | **`6.51%`** | **`6.62%`** |
| **Decode MBU (`1-tok 6.669B` lower-bound ref)** | `13.338 GB / (TPOT × 12,800)` | `1.82%` | `1.85%` |
| **Decode MFU (`% of 3,008 TFLOPS`)** | `2 × 6.669B × 8 / (TPOT × 3,008)` | `0.062%` | `0.063%` |

*(Note: Why is 8-card `Qwen3.8-Flash-Next` MFU ~3.6–4.0% and Decode MBU ~6.6%? Because the model is an ultra-sparse `512`-expert MoE (`640` intermediate dim) with `36` GDN linear-attention layers and `TP=8` `all_reduce` synchronization twice per layer × 48 layers = 96 HCCL all-reduces/step, where small per-expert GEMMs `[M_e, 2560] × [2560, 1280]` and HCCL latency dominate over raw Cube/HBM saturation.)*

---

## 3. Task B — `Flash-QSA-Ascend` DeepSeek FlashMLA-Style Theoretical Peak Utilization Audit

### 3.1 Single-Die Ascend 910C Hardware Ceilings (Ascend 910C Node NPU 8)

| Hardware Metric | Datasheet Peak | CANN 8.2.RC1 Measured | CANN 8.5.1 Measured |
|---|---:|---:|---:|
| **BF16 Cube GEMM (`4096 × 4096 × 4096`)** | `376.00 TFLOPS` | `306.16 TFLOPS` (`81.43%`) | **`319.19 TFLOPS` (`84.89%`)** |
| **BF16 Cube GEMM (`8192 × 8192 × 8192`)** | `376.00 TFLOPS` | `273.47 TFLOPS` (`72.73%`) | **`294.75 TFLOPS` (`78.39%`)** |
| **HBM STREAM Copy (`256 MB`, 1R+1W)** | `1,600.00 GB/s` | `1,260.99 GB/s` (`78.81%`) | `1,260.52 GB/s` (`78.78%`) |
| **HBM STREAM Copy (`512 MB`, 1R+1W)** | `1,600.00 GB/s` | `1,265.58 GB/s` (`79.10%`) | **`1,268.54 GB/s` (`79.28%`)** |
| **HBM STREAM Triad (`256 MB`, 2R+1W)** | `1,600.00 GB/s` | `1,189.15 GB/s` (`74.32%`) | `1,189.38 GB/s` (`74.34%`) |
| **HBM STREAM Triad (`512 MB`, 2R+1W)** | `1,600.00 GB/s` | `1,193.27 GB/s` (`74.58%`) | `1,194.14 GB/s` (`74.63%`) |
| **Hardware Ridge Point** | **`235.0 FLOPs/Byte`** | `241.9 FLOPs/Byte` (emp.) | `251.6 FLOPs/Byte` (emp.) |

### 3.2 FlashMLA-Style Roofline Audit — Custom Ascend C `sparse_attn_fwd` / `sparse_attn_splitk`

Shape: `Hq = 3, Hkv = 1, D = 256, block_size = 4, topk = 512` (`≤ 2,048` active KV tokens/query, **GQA `3×` KV reuse**).
Exact per-query traffic at `K_active = 2,048`: `Q (1.5 KB) + K_active (1,024 KB) + V_active (1,024 KB) + top_blocks (2 KB) + O (1.5 KB) = 2.005 MB`, `FLOPs = 6.291 MFLOPs` → **Arithmetic Intensity `AI = 2.993 FLOPs/Byte` (`<< 235.0` Ridge Point, strictly HBM Memory-Bound; Roofline Compute Ceiling = `AI × 1,600 GB/s = 4.788 TFLOPS`)**.

#### CANN 8.5.1 Results (`Empirical STREAM = 1,268.54 GB/s`)

| Regime | Kernel Path | `K_active` (avg) | Latency (ms) | FLOPs (GFLOP) | HBM Bytes (MB) | AI (FLOP/B) | Achieved TFLOPS (% of 376) | Achieved HBM (GB/s) | % of 1,600 GB/s | % of STREAM | **Roofline Peak Util %** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64K Decode `B=1` | `sparse_attn_splitk+reduce` | 2048.0 | 0.0394 | 0.006 | 2.10 | 2.99 | 0.160 (0.04%) | 53.42 | 3.34% | 4.21% | **3.34%** |
| 64K Decode `B=8` | `sparse_attn_splitk+reduce` | 2048.0 | 0.1518 | 0.050 | 16.82 | 2.99 | 0.332 (0.09%) | 110.77 | 6.92% | 8.73% | **6.92%** |
| 64K Decode `B=16` | `sparse_attn_splitk+reduce` | 2048.0 | 0.2908 | 0.101 | 33.64 | 2.99 | 0.346 (0.09%) | 115.68 | 7.23% | 9.12% | **7.23%** |
| 64K Decode `B=32` | `sparse_attn_fwd` | 2048.0 | 0.8341 | 0.201 | 67.27 | 2.99 | 0.241 (0.06%) | 80.66 | 5.04% | 6.36% | **5.04%** |
| Prefill `B=1, L=4,096` | `sparse_attn_fwd` | 1536.2 | 53.4854 | 19.331 | 6464.47 | 2.99 | 0.361 (0.10%) | 120.86 | 7.55% | 9.53% | **7.55%** |
| Prefill `B=1, L=16,384` | `sparse_attn_fwd` | 1920.1 | 265.5667 | 96.640 | 32297.19 | 2.99 | 0.364 (0.10%) | 121.62 | 7.60% | 9.59% | **7.60%** |
| Prefill `B=1, L=65,536` | `sparse_attn_fwd` | 2016.0 | 1114.9414 | 405.878 | 135628.06 | 2.99 | 0.364 (0.10%) | 121.65 | 7.60% | 9.59% | **7.60%** |
| Prefill `B=8, L=8,192` | `sparse_attn_fwd` | 1792.1 | 993.9667 | 360.802 | 120603.02 | 2.99 | 0.363 (0.10%) | 121.34 | 7.58% | 9.56% | **7.58%** |

#### CANN 8.2.RC1 Results (`Empirical STREAM = 1,265.58 GB/s`)

| Regime | Kernel Path | `K_active` (avg) | Latency (ms) | FLOPs (GFLOP) | HBM Bytes (MB) | AI (FLOP/B) | Achieved TFLOPS (% of 376) | Achieved HBM (GB/s) | % of 1,600 GB/s | % of STREAM | **Roofline Peak Util %** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64K Decode `B=1` | `sparse_attn_splitk+reduce` | 2048.0 | 0.0395 | 0.006 | 2.10 | 2.99 | 0.159 (0.04%) | 53.21 | 3.33% | 4.20% | **3.33%** |
| 64K Decode `B=8` | `sparse_attn_splitk+reduce` | 2048.0 | 0.1524 | 0.050 | 16.82 | 2.99 | 0.330 (0.09%) | 110.36 | 6.90% | 8.72% | **6.90%** |
| 64K Decode `B=16` | `sparse_attn_splitk+reduce` | 2048.0 | 0.2923 | 0.101 | 33.64 | 2.99 | 0.344 (0.09%) | 115.08 | 7.19% | 9.09% | **7.19%** |
| 64K Decode `B=32` | `sparse_attn_fwd` | 2048.0 | 0.8351 | 0.201 | 67.27 | 2.99 | 0.241 (0.06%) | 80.56 | 5.03% | 6.37% | **5.03%** |
| Prefill `B=1, L=4,096` | `sparse_attn_fwd` | 1536.2 | 53.5308 | 19.331 | 6464.47 | 2.99 | 0.361 (0.10%) | 120.76 | 7.55% | 9.54% | **7.55%** |
| Prefill `B=1, L=16,384` | `sparse_attn_fwd` | 1920.1 | 265.4488 | 96.640 | 32297.19 | 2.99 | 0.364 (0.10%) | 121.67 | 7.60% | 9.61% | **7.60%** |
| Prefill `B=1, L=65,536` | `sparse_attn_fwd` | 2016.0 | 1115.1917 | 405.878 | 135628.06 | 2.99 | 0.364 (0.10%) | 121.62 | 7.60% | 9.61% | **7.60%** |
| Prefill `B=8, L=8,192` | `sparse_attn_fwd` | 1792.1 | 993.0614 | 360.802 | 120603.02 | 2.99 | 0.363 (0.10%) | 121.45 | 7.59% | 9.60% | **7.59%** |

### 3.3 Custom Ascend C `indexer_relu_sum_mask` Kernel (CANN 8.5.1)

| Regime | `B` | `S` | `N_blk` | Latency (ms) | HBM Traffic (MB) | Achieved HBM (GB/s) | % of 1,600 GB/s | % of STREAM (`1,268.5`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `idx_decode_64k_B1` | 1 | 1 | 16384 | 0.0208 | 0.33 | **15.73** | **0.98%** | **1.24%** |
| `idx_decode_64k_B8` | 8 | 1 | 16384 | 0.0205 | 2.62 | **127.79** | **7.99%** | **10.07%** |
| `idx_decode_64k_B16` | 16 | 1 | 16384 | 0.0189 | 5.24 | **277.56** | **17.35%** | **21.88%** |
| `idx_decode_64k_B32` | 32 | 1 | 16384 | 0.0205 | 10.49 | **510.59** | **31.91%** | **40.25%** |
| `idx_prefill_B1_L4096` | 1 | 4096 | 1024 | 0.2814 | 83.89 | **298.15** | **18.63%** | **23.50%** |
| `idx_prefill_B1_L16384` | 1 | 4096 | 4096 | 0.3997 | 335.54 | **839.52** | **52.47%** | **66.18%** |
| `idx_prefill_B1_L65536_chunk4k` | 1 | 4096 | 16384 | 0.9964 | 1342.18 | **1347.05** | **84.19%** | **106.19%** |
| `idx_prefill_B8_L8192_chunk2k` | 8 | 2048 | 2048 | 0.8725 | 671.09 | **769.17** | **48.07%** | **60.63%** |

### 3.4 Full QSA Layer (`Qwen4ExpAttentionTP`, CANN 8.5.1)

| Regime | Latency (ms) | Sparse Attn GFLOP | Achieved TFLOPS (% of 376) | Effective HBM BW (GB/s) | Unshared-KV Roofline % | Peak HBM (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| 64K Decode `B=1` (eager) | 1.4013 | 0.01 | 0.004 (0.00%) | 1.50 | 0.09% | 0.18 |
| 64K Decode `B=8` (eager) | 1.3874 | 0.05 | 0.036 (0.01%) | 12.12 | 0.76% | 1.44 |
| 64K Decode `B=16` (eager) | 1.5808 | 0.10 | 0.064 (0.02%) | 21.28 | 1.33% | 2.85 |
| 64K Decode `B=32` (eager) | 2.3765 | 0.20 | 0.085 (0.02%) | 28.31 | 1.77% | 5.67 |
| Prefill `B=1, L=4,096` (Cube FIA) | 3.3154 | 19.33 | 5.830 (1.55%) | 1949.83 | 121.86% | 0.14 |
| Prefill `B=1, L=16,384` (Cube FIA) | 19.1521 | 96.64 | 5.046 (1.34%) | 1686.35 | 105.40% | 0.43 |
| Prefill `B=1, L=65,536` (Cube FIA) | 212.7272 | 405.88 | 1.908 (0.51%) | 637.57 | 39.85% | 1.54 |
| Prefill `B=8, L=8,192` (Cube FIA) | 48.6769 | 360.80 | 7.412 (1.97%) | 2477.62 | 154.85% | 1.57 |

### 3.5 Roofline Diagnosis (Why `indexer_relu_sum_mask` hits `84.2%` Peak while `sparse_attn_fwd` sits at `7.2–7.6%`)

1. **`indexer_relu_sum_mask` reaches `1,347.05 GB/s` (`84.19%` of 1,600 GB/s datasheet peak / `106.19%` of STREAM copy)**: Contiguous 1D streaming reads over `[B, S, 4, 16384]` saturate Ascend 910C HBM burst transactions across all 48 AIV cores.
2. **Custom `sparse_attn_fwd` / `sparse_attn_splitk` reaches `115.68–121.65 GB/s` (`7.23%–7.60%` of theoretical roofline / `9.12%–9.59%` of STREAM)**:
   - Each query gathers `512` non-contiguous 4-token blocks (`4 × 256 × 2 = 2 KB` per block) via AIV `DataCopy` + FP32 Vector `Mul/ReduceSum/Axpy` (zero AIC Cube usage).
   - At `64K Decode B=1` (`0.0394 ms`, `2.10 MB`), execution is additionally bounded by kernel launch + `splitk_reduce` synchronization overhead (`53.42 GB/s`, `3.34%` roofline).
   - **Next-step optimization ceiling (~8–10× headroom)**: Coalescing/prefetching double-buffered 4-token KV gathers in UB/L1 and/or dispatching QK^T & PV on the AIC Cube units (like DeepSeek FlashMLA's warp-specialized TMA+WGMMA pipeline) can push 64K Decode `B=16` from `115.7 GB/s` toward `800–1,000+ GB/s` (`60–80%` of STREAM).
3. **Full QSA Layer Prefill (`layer_prefill_B8_L8192`: `48.68 ms`, `2,477.6 GB/s` effective / `154.85%` of unshared-KV roofline)**: In prefill, `Qwen4ExpAttentionTP` uses `expand_bool_mask` + **Cube-accelerated chunked `npu_fused_infer_attention_score`**, which shares K/V blocks across queries in L1/L2, exceeding the unshared per-query HBM ceiling! Conversely, eager 64K Decode (`1.39–2.38 ms`) is dominated by Python/op-dispatch overhead (which `NPUGraph` eliminates in Task A).
