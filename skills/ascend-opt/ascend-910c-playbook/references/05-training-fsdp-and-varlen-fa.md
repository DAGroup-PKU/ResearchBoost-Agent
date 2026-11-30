# 05 — Training: TND Varlen FlashAttention, FSDP & Straggler Balancing

## 1. Bypass HF 4D Masks with TND Varlen `npu_fusion_attention`
- HuggingFace Llama/Qwen models pass a 4D causal/padding mask to SDPA, which **silently disables NPU FlashAttention** and falls back to unfused `BatchMatMulV2 + Softmax + SelectV2` (`25×` slower!).
- **Fix**: Pack variable-length sequences in the micro-batch into a single flat `TND` tensor `(T_total, H, D)` with `actual_seq_qlen` / `actual_seq_kvlen` (`cu_seqlens`) and call `torch_npu.npu_fusion_attention(..., input_layout="TND", sparse_mode=2/3)` with a compressed `2048×2048` lower-triangular mask (`1 = masked, 0 = attend`).
- **Impact**: Eliminates 33–50% padding waste AND delivers **`25×`** attention fwd+bwd speedup (`138.7 → 5.5 ms`).

## 2. FSDP `FULL_SHARD` Communication & Straggler Fixes
- **Micro-batch `no_sync`**: Ensure FSDP does NOT run `ReduceScatter` on intermediate gradient accumulation micro-batches (cuts exposed comm nearly in half).
- **Cross-rank Token Balancing**: Variable-length multimodal batches cause 1.5×–2× token-count skew across ranks, stalling all 7 fast ranks at every layer's `AllGather` / `ReduceScatter`. Balance packed tokens across ranks (preserving exact global loss weighting `1 / n_origin`).
- **Selective Activation Checkpointing**: Full checkpointing adds `33%` extra GEMM work; with TND packing freeing `~11 GiB` HBM, checkpointing only every other layer recovers significant throughput while staying well inside `64 GiB`.

## 3. Fused Training Kernels & Memory Savings
- Replace eager chains with `npu_rms_norm`, `npu_rotary_mul` (note: inverse rotary via `npu_rotary_mul(g, cos, +sin)` is bitwise-identical and faster than `RotaryPositionEmbeddingGrad`), `npu_swiglu`, and `npu_cross_entropy_loss`.
- Compute `lm_head` only on supervised tokens (`labels != -100`) or chunk `lm_head` forward (`chunk=2048` avoids L2 spilling) to cut peak HBM by `4–8 GiB`.
- Direct `(out, in)` weight-grad GEMM (`g.T @ x`) removes per-Linear `Transpose` before cast.
- Breaking past the ~36–37% pure-PyTorch MFU plateau on dense pretraining requires double-buffered `TQue<2>` Ascend C kernels for the remaining memory-bound chains (`Softcap+CE`, `Save-Only-H ReLU²`, `QKV+RoPE+Norm`, `ResMix+RMSNorm`, `SetAtomicAdd<float>` embedding backward) — reaching `44.6%` Strict MFU (`92.6%` physical roofline) on 8×910C NanoChat D24.
