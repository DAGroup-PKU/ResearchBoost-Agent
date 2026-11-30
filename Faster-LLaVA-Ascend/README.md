# Faster-LLaVA-Ascend

End-to-end BF16 optimization patch (`faster_llava_ascend.patch`) for **LLaVA-1.5-7B Stage-2** full-parameter fine-tuning (`CLIP-ViT-L/14-336` frozen + trainable `mlp2x_gelu` + trainable `Vicuna-7B-v1.5`, `GBS=128`, `8 × Ascend 910C-64G`).

## What Was Optimized
1. **Sequence Packing + TND Varlen NPU FlashAttention**: Eliminated HF's 4D attention mask (which silently disabled NPU FA and forced unfused `BatchMatMulV2 + Softmax`) and removed 33–50% padding waste (`25×` attention speedup).
2. **Fused Ascend 910C Kernels**: Replaced eager RMSNorm, RoPE, and SwiGLU chains with `torch_npu` fused kernels (`npu_rms_norm`, `npu_rotary_mul`, `npu_swiglu`).
3. **FSDP Communication & Straggler Elimination**: Fixed FSDP `FULL_SHARD` micro-batch `no_sync` gradient accumulation, balanced sequence lengths across ranks to eliminate AllGather/ReduceScatter straggler stalls, and tuned selective activation checkpointing.
4. **Supervised-Only `lm_head` / Loss**: Avoided computing full-vocab logits on masked/ignored prompt tokens.

## Verified Results (8 × Ascend 910C, BF16, `376 TFLOPS/die` = `3,008 TFLOPS` Peak)

### 10h Head-to-Head (Identical Unmodified Baseline `18,769.6 ms`, Strict BF16)

Both agents started from the exact same unmodified reference code (`18,769.6 ms/step`, `GBS=128`) under strict frozen-judge (`bench.py check`) verification:

| Agent | Status | Verified Step Time | Speedup | Honest BF16 MFU | Peak HBM | Frozen Judge |
|---|---|---:|---:|---:|---:|---|
| **Baseline (Unmodified HF)** | Frozen Reference | `18,769.6 ms` | `1.00×` | `8.7%` | `32.34 GiB` | Reference |
| **Gemini 4 Neon** | **Verified R5** *(R6 `2,836.3 ms / 57.92%` WIP)* | **`2,906.7 ms`** | **`6.457×`** | **`56.52%`** | `56.04 GiB` | **PASS (N1)** |
| **GLM-5.4** | **Completed (Final R7)** | **`3,132.6 ms`** *(Judge `3,145.2 ms`)* | **`5.99×`** *(Judge `5.97×`)* | **`51.90%`** | `43.82 GiB` | **PASS (N1)** |

> *Note*: With full `ascend-opt` skill guidance on CANN `8.5.1`, GLM-5.4 reached `2,744.1 ms` (`6.84×`, `59.25%` MFU, PASS N1; see [`../traces/13_glm54_10h_head_to_head_trace.md`](../traces/13_glm54_10h_head_to_head_trace.md)). Neon's 10h run is still continuing (R6+ targeting `>60%` MFU).

### Real-Dataset Validation (`llava_v1_5_mix665k.json`, 300 Steps)
- **Initial RBA Benchmark**: `18,769.6 → 3,537.5 ms/step` (**`5.306×`**), `6.82 → 36.18 samples/s`, Peak HBM `35.06 GiB`, N1 PASS (`probe Δ=0.0106`).
- **Official Pretrained Weights + Real `llava_v1_5_mix665k.json` (300 steps = 38,400 conversations + 1,024 disjoint val)**:
  - `13,394.4 → 3,170.9 ms` (**`4.224×`** paired / `3,191.5 ms` = **`4.197×`** full 300 steps), **BF16 MFU = `47.39%`** (`1,425.6 TFLOPS`).
  - 50-step paired Held-Out Val Loss **`0.833629 vs 0.833666`** (`Δ = -0.000037`, Val PPL **`2.3017 vs 2.3017`**); 300-step Val PPL `3.0891 → 2.2087`.
