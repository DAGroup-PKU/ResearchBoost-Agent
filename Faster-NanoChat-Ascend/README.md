# Faster-NanoChat-Ascend

BF16 pretraining optimization patches for **NanoChat D24** (`1.384B` total / `729.8M` true matmul params excluding lookup-only `wte` + 12 `value_embeds`, `n_layer=24`, `n_embd=1536`, `seq_len=2048`, `GBS=1,048,576 tokens`, `8 × Ascend 910C-64G`). Includes both our **Neon** patch (`faster_nanochat_ascend.patch`, `1.623×`) and the independent **GLM-5.4** head-to-head patch (`glm54_nanochat_ascend.patch`, `1.699×`).

## What Was Optimized
- **Core Operator Fusion**: `npu_rms_norm` replacing 10-kernel fp32 RMSNorm chain, custom bitwise `relu²` (`r*r` / `g*(2r)`) avoiding slow bf16 `Pow`, `npu_rotary_mul` fused RoPE, native `BSND` `npu_fusion_attention` with sliding-window band `sparse_mode=4`, fused cross-entropy & single-kernel softcap backward.
- **Advanced Micro-Optimizations (GLM-5.4 R4–R6)**:
  - Forward-only `torchair`-compiled in-place AdamW (discovered fwd+bwd graph compilation corrupts rotary grads on CANN `8.2.RC1`, while forward-only AdamW is bitwise exact).
  - Direct `(out, in)` weight-grad GEMM (`g.T @ x`) removing per-Linear `Transpose` before cast + 4-chunk `lm_head` forward (`-7.63 GB` peak HBM).
  - Custom `_ResidualMix` with cached Python scalars (avoiding 0-d fp32 tensor `Mul+Cast` → single bf16 `Muls`) + optimizer-step epoch fix for `torch._foreach_copy_` not bumping `Tensor._version` on NPU.

## Verified Results (8 × Ascend 910C, Exact BF16 MFU @ `729.8M` Matmul Params, `376 TFLOPS/die`)
| Implementation | Step Time | Speedup | Throughput | Exact BF16 MFU (`w=512` / `w=1024`) | Peak HBM | Parity |
|---|---:|---:|---:|---:|---:|---|
| Baseline | `7,448.18 ms` | `1.000×` | `140,783 tok/s` | `22.41%` / `23.20%` | `46.19 GB` | Reference |
| **Neon (`faster_nanochat_ascend.patch`)** | `4,588.19 ms` | `1.623×` | `228,538 tok/s` | `36.31%` / `37.61%` | `40.38 GB` | N1 PASS |
| **GLM-5.4 (`glm54_nanochat_ascend.patch`)** | **`4,383.1 ms`** | **`1.699×`** | **`239,231 tok/s`** | **`38.01%` / `39.37%`** | **`38.56 GB`** | **N1 PASS** |

- **Real `ClimbMix-400B` Full Training Verification (Neon)**: 200-step paired `1.6207×`, Held-Out Val Loss `3.41264 vs 3.41219` (`Δ = -0.00045`, BPB `Δ = -0.00014`); 500-step (`524.3M` tok) converged smoothly `10.397 → 2.91363` (`0.91923 BPB`).
