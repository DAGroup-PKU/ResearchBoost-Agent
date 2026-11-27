# 03 — AiCPU Fallbacks & CANN 8.2.RC1 / `torch_npu` Pitfalls

Consult this table whenever profiling shows an unexpected cliff or numerical mismatch on `Ascend910_9382` + CANN `8.2.RC1`:

| Pitfall | Symptom | Fix / Verified Workaround |
|---|---|---|
| **`bool.scatter_` AiCPU fallback** | 100×–2000× slowdown (e.g., `2,513 ms/layer` on 4K QSA) | Scatter into `torch.float32` (`block_mask_f.scatter_(-1, idx, 1.0)`), then compare `> 0.5` — runs on AI Core (**`1,933×` faster**). |
| **`int64` `torch.argsort` & `repeat_interleave` AiCPU fallback** | Massive stalls in 3DGS binning or MoE routing | Sort in `float32` / split keys on AI Core, or write a custom Ascend C `bin_expand` kernel. |
| **MC2 (`npu_mm_all_reduce_base`)** | `EZ1001: socVersion [ascend910_93] does not support opType [MatmulAllReduce]` | Do not attempt MC2 on CANN `8.2.RC1`; overlap comm via `HCCL_OP_EXPANSION_MODE=AIV` or `NPUGraph`. |
| **`npu_apply_rotary_pos_emb` `D=64`** | `E89999: last dims is not 128` | Use `torch_npu.npu_rotary_mul` with `[cos, cos]` / `[-sin, -sin]` tables instead. |
| **`torchair` `torch.compile` on fwd+bwd** | Forward bitwise, but **backward numerically wrong** (rotary grad diff `~400`) | Use `torchair` **ONLY for forward-only graphs** (e.g., in-place AdamW step — bitwise exact for bf16). Do not compile fwd+bwd graphs. |
| **`torch._foreach_copy_` & `Tensor._version`** | Stale bf16 weight caches (silent loss divergence!) | On `torch_npu`, `_foreach_copy_` does **NOT** increment `Tensor._version`. Key weight caches on an explicit optimizer-step epoch counter. |
| **0-d FP32 tensor × BF16 tensor** | Emits two kernels (`fp32 Mul + Cast-to-bf16`) per op | Extract cached Python `float` scalar once per step → emits single BF16 `Muls` kernel (bitwise equivalent). |
| **GDN 64×64 WY inverse** | 63-step serial loop is slow; nilpotent doubling `(I-D)(I+D^2)(I+D^4)` suffers FP32 cancellation | Use overflow-free **Schur-complement 64×64 block inverse** (`125×` faster, `~7e-7` acc) or exact row-by-row 8×8 forward substitution. |
| **BF16 `Pow` (`relu(x).square()`)** | `Pow` kernel is `4×` slower than `Mul` on 910C | Write custom autograd `Function`: `r = F.relu(x); return r * r` (fwd), `grad * (2 * r)` (bwd) — bitwise identical. |
