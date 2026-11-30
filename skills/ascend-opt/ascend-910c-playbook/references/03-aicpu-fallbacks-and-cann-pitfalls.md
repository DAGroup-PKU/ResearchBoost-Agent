# 03 — AiCPU Fallbacks & CANN / `torch_npu` Pitfalls

Consult this table whenever profiling shows an unexpected cliff or numerical mismatch on `Ascend910_9382` + `torch_npu`:

| Pitfall | Symptom | Fix / Verified Workaround |
|---|---|---|
| **`bool.scatter_` AiCPU fallback** | 100×–2000× slowdown (e.g., `2,513 ms/layer` on 4K QSA) | Scatter into `torch.float32` (`block_mask_f.scatter_(-1, idx, 1.0)`), then compare `> 0.5` — runs on AI Core (**`1,933×` faster**). |
| **`int32`/`int64` `torch.sort` & `argsort` AiCPU fallback** | **139× cliff** (`172–196 ms` on 922K elements vs `1.24 ms` in `float32`) | Sort in `float32` to hit hardware `Sort32` on AI Core, or implement a custom Ascend C counting/radix sort. |
| **`at::cumsum` on `int32` AiCPU fallback** | **185× cliff** (`9.25 ms` vs `0.05 ms`) | Replace with a 48-core 2-pass Ascend C prefix-sum kernel. |
| **`repeat_interleave` AiCPU fallback** | Massive stalls in 3DGS binning or MoE routing | Replace with a contiguous Ascend C `bin_expand` or `index_select` kernel. |
| **MC2 (`npu_mm_all_reduce_base`)** | `EZ1001: binary_info_config.json of socVersion [ascend910_93] does not support opType [MatmulAllReduce]` | Verify support on your exact CANN/SoC build first; if unsupported, overlap comm via `HCCL_OP_EXPANSION_MODE=AIV`, `HCCL_BUFFSIZE=16`, and `NPUGraph`. |
| **`torchair` `torch.compile` on fwd+bwd** | Forward bitwise, but **backward numerically wrong** (rotary grad diff `~400`) | Use `torchair` **ONLY for forward-only graphs** (e.g., in-place AdamW step — bitwise exact for bf16) and validate grads explicitly before keeping any compiled backward. |
| **`torch._foreach_copy_` & `Tensor._version`** | Stale bf16 weight caches (silent loss divergence!) | On `torch_npu`, `_foreach_copy_` does **NOT** increment `Tensor._version`. Key weight caches on an explicit optimizer-step epoch counter. |
| **Mixed-dtype `out=` & `torch.equal` quirks** | `torch.mul(bf16, bf16, out=fp32)` computes bf16 product then casts; `torch.equal` can false-positive on bf16 | Cast explicitly before multiplying when FP32 products are required; compare bf16 tensors via `(a.float() - b.float()).abs().max() == 0`. |
| **0-d FP32 tensor × BF16 tensor** | Emits two kernels (`fp32 Mul + Cast-to-bf16`) per op | Extract cached Python `float` scalar once per step → emits single BF16 `Muls` kernel (bitwise equivalent). |
| **GDN 64×64 WY inverse** | 63-step serial loop is slow; nilpotent doubling `(I-D)(I+D^2)(I+D^4)` suffers FP32 cancellation | Use overflow-free **Schur-complement 64×64 block inverse** (`125×` faster, `~7e-7` acc) or exact row-by-row 8×8 forward substitution. |
| **BF16 `Pow` (`relu(x).square()`)** | `Pow` kernel is `4×` slower than `Mul` on 910C | Write custom autograd `Function`: `r = F.relu(x); return r * r` (fwd), `grad * (2 * r)` (bwd) — bitwise identical — or fuse into Ascend C. |
| **Missing `stream(true)` before custom Ascend C** | Intermittent corruption when custom Ascend C immediately follows ATen ops | Always obtain stream via `c10_npu::getCurrentNPUStream().stream(true)` to flush `torch_npu`'s async task queue. |
