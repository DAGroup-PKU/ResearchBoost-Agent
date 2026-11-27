# WORK_LOG — NanoChat D24 on 8× Ascend 910C (Pod 6)

Baseline (frozen): **7,448.18 ms/update**, 140,783 tok/s, Peak HBM 46.19 GB. Candidate at start == reference (commit `c0ddea4`).
Environment: torch 2.6.0, torch_npu 2.6.0+git78c4871, torchair (ge_concrete_graph) available, CANN 8.2.RC1.

## Round 0 — Baseline profile (rank 0, 1 step, `runs/prof_base`)

Total kernel time 7,477 ms vs step 7,457 ms → NPU is **kernel-bound** (no host bubbles). HCCL comm ≈ 70 ms (1%).

Per-op-type (op_statistic) and per-shape (op_summary, `runs/analyze_opsummary.py`) findings:

| Component | ms/step | % | Root cause |
|---|---:|---:|---|
| MatMulV2 (fwd+bwd) | 2,121 | 28% | ~250–310 TFLOPS (72% MFU) — reasonably efficient |
| **RMSNorm chain** | **~1,750** | **23%** | `F.rms_norm` upcasts to fp32 and runs Cast→Pow(x², 612µs)→ReduceMean→Rsqrt→Mul→Cast (~10 kernels/call, ×784 calls + bwd) |
| **relu²** | **~1,170** | **15.6%** | `F.relu(x).square()` → bf16 `Pow` kernel at 2,420 µs/call (vs Mul 557 µs); bwd = Pows+Mul+Muls+ReluGrad |
| FlashAttention fwd+bwd | 856 | 11.5% | ~80 TFLOPS; sliding-window layers pass an explicit (2048,2048) mask → full T×T compute, no band skipping |
| Rotary + layout transposes | ~600 | 8% | Slice/Mul/Add/Concat/Neg + ViewCopy for cat |
| Logits/CE pipeline | ~360 | 4.8% | Cast→RealDiv→Tanh→Muls→LogSoftmax→NLLLoss on 2 GB fp32 (8,2048,32768) |
| Linear weight casts | ~60 | 0.8% | fp32→bf16 cast of every weight in every micro-step |
| Muon/AdamW optimizer | ~50 | 0.7% | cheap |

Micro-benchmarks (single NPU, `/tmp/test_rms.py`, `/tmp/test_round1b.py`):
- `npu_rms_norm` with eps=finfo(bf16).eps=2⁻⁷ matches `F.rms_norm` to ≤1 bf16 ulp (fwd & bwd); fwd+bwd 2,594 → 748 µs for (8,2048,1536), 2,660 → 1,400 µs for (8,2048,12,128).
- Custom `_ReluSq` (`r*r` fwd, `g*(2r)` bwd) is **bitwise identical**; 6,551 → 3,501 µs fwd+bwd for (8,2048,6144).
- `npu_fusion_attention` sparse_mode=4, pre_tockens=768, next_tockens=0 matches masked SDPA to 1.95e-3 (sub-ulp); fwd+bwd 5,377 → 3,655 µs.
- torchair `torch.compile` on a small fn: numerically OK but slower than eager (900 vs 826 µs) — per-call GE overhead; needs whole-model scope.

## Round 1 — fused rms_norm + custom relu² + FA band + weight-cast cache
`nanochat/gpt.py`, `nanochat/flash_attention.py`; env flags `NANOCHAT_NPU_RMSNORM`, `NANOCHAT_RELU2_CUSTOM`, `NANOCHAT_NPU_FA_BAND`, `NANOCHAT_WCAST_CACHE` (default on).

All four on: **5,201.51 ms (1.432×)**, 201,591 tok/s, Peak HBM 41.50 GB (`runs/r1_all.json`).
Losses: `[10.3989, 10.3163, 10.1491, 9.8996, 9.5064, 8.9568, 8.2658]` vs ref `[10.3989, 10.3163, 10.1473, 9.8725, 9.2862, 7.9975, 6.8825]` → step 4 diverges by 0.22 (> N1 0.02). Steps 0–1 identical → forward equivalent; trajectory amplifies sub-ulp gradient noise through the sharpening transition (Muon cautious mask is a hard threshold).
→ A/B in isolation: wcast-only reproduced the divergent trajectory exactly; rms/relu/fa each stayed within 0.0024 of reference. Root cause: **`torch._foreach_copy_` on NPU does not bump `Tensor._version`** so the Muon-updated weights kept stale bf16 copies after step 0. Fixed with an optimizer-step epoch (`invalidate_wcast_caches()` at the end of `MuonAdamW.step`).
Result: **5,209.70 ms (1.430×)**, 201,274 tok/s, Peak HBM 41.50 GB. `check`: PASS tier N1 (max_loss_abs 0.0028, param_norm_rel 3.4e-6, sample_norm_rel 0.32%). Commit `50c15f0`.

## Round 2 — fused rotary, softcap Function, FA in BSND layout (`runs/prof_r1`)
Profile after R1 (5,211 ms): MatMul 2,116 (40%), RmsNormGrad 495 (9.4%, D=128 calls 980 µs), Mul 550, FA 564, Add 273, Transpose 200, rotary Slice/ViewCopy/ConcatD ≈ 250, CE ≈ 300.
- `torch_npu.npu_rotary_mul(x, [cos,cos], [-sin,-sin], 'half')` == the model's `apply_rotary_emb` formula; 1,137 → 351 µs fwd+bwd; 1 bf16 ulp diffs. Full head_dim tables added as derived non-persistent buffers.
- `_Softcap` autograd Function: `tanh(x*inv_cap)*cap`, backward = fused `aten.tanh_backward` only (drops eager `/cap` and `*cap` passes on 2 GB tensors). fp32-ulp diffs.
- `npu_fusion_attention(..., input_layout="BSND")` on the model's (B,T,H,D) tensors: no q/k/v transposes fwd, output needs no transpose back; **bitwise identical**.
- torchair `torch.compile` on the rotary: fwd bitwise but **backward wrong (maxdiff 416)** → torchair for fwd+bwd graphs rejected.
Result: **4,766.64 ms (1.563×)**, 219,982 tok/s, Peak HBM 42.63 GB. `check`: PASS N1 (max_loss_abs 0.0050). Commit `8547a6a`.

## Round 3 — fused relu²+c_proj backward, fp32 QK-norm backward for D=128 (`runs/prof_r2`)
Profile after R2 (4,756 ms): MatMul 2,133 (45%, MAC ratio 0.73–0.92 with MTE2 0.9–1.0 → at hardware limits; lm_head matmuls MTE2-bound at 0.42–0.58 MAC), RmsNormGrad D=128 376 ms (3× slower per element than D=1536; 2D/3D views don't help), FA 604 (28% MAC, inherent), CE ≈ 250, relu² chain 307.
- `_ReluSqProj`: relu² and c_proj in one Function; backward applies the ×2 to the (B,T,1536) output grad before the dgrad matmul instead of a Muls on the (B,T,6144) hidden grad. **Bitwise identical** (×2 scaling commutes with fp rounding — verified for NPU MatMulV2). −64 ms.
- `_QKNorm`: fused forward, hand-written backward `rstd*(g − ŷ·mean(ŷ·g))` in fp32 via `mul(out=fp32)` + `sub` + final bf16 rounding. bf16 products would give `s` a 1.3% error (cancellation) so exact fp32 products are essential. Max abs error equals the fused kernel's (9.8e-4); 9% of elements differ by 1 ulp. −87 ms.
- Dead ends: `addmm` epilogue (slower on NPU), lm_head fp32-out / K-chunking (unsupported or slower), CE cast fold via `mul(out=fp32)` (not bitwise), `npu_add_rms_norm` (no autograd, no gain), `mlp_fused_adamw` (not in libopapi).
Result: **4,615.72 ms (1.614×)**, 227,175 tok/s, Peak HBM 42.63 GB. `check`: PASS N1 (max_loss_abs 0.0051). Commit `a78e0fd`.

## Round 4 — fused CE, compiled AdamW, FA scale fold
- `torch_npu.npu_cross_entropy_loss` (+ fused backward): 12.7 → 6.9 ms fwd+bwd per micro-step; grads match to 1.6e-6 relative. −46 ms, peak HBM −4 GB.
- AdamW for the 14 large params as a torchair-compiled forward-only graph (bitwise for bf16 params, ≤1 fp32 ulp for fp32); scalars passed as cached device tensors so no per-step recompile. −~30 ms.
- QK-norm ×1.2 sharpening folded into the FA scale (1.44/√D): removes 2 Muls fwd + 2 bwd per layer. Sub-ulp noise.
- Rejected: compiled Muon step (4% error in second-momentum buffer — GE lowers some reduction in low precision).
Result: **4,521.28 ms (1.647×)**, 231,920 tok/s, Peak HBM 38.56 GB. `check`: PASS N1 (max_loss_abs 0.0025, param_norm_rel 1.5e-6). Commit `fac68e5`.

## Round 5 — (out,in)-layout weight grads, chunked lm_head forward (`runs/prof_r4`)
Profile after R4 (4,512 ms): MatMul 2,129 (47%), FA 608 (13%), Mul 518, Add 217, Cast 208 (59 ms = implicit bf16→fp32 casts from `mul(out=fp32)` in `_QKNorm`), CE ≈ 230.
- Toolchain findings: no Triton/Inductor on NPU; torchair `npugraphs` backend also gives a **wrong backward** (rotary maxdiff 383); Ascend Apex has only FusedLayerNorm/Adam. AscendC toolchain present (bisheng, `ascendc_kernel_cmake`) but this CANN (8.2.RC1) has no `bishengcc`/`ASCConfig.cmake` that the skill templates assume — the 8.2 flow is `ascendc_library()` + generated host stubs; not pursued further.
- Op-context tracing showed every Linear backward emits `x.T @ g → (in,out)` and then a **Transpose** inside the fp32 cast (`_CastFrom.backward`) → `_LinearFn` computes `g.T @ x` directly in (out,in). Non-square shapes differ by 1–2 bf16 ulps (different K-tiling); lm_head bitwise. Same for `_ReluSqProj`.
- lm_head forward in 4 feature chunks (bitwise): MatMulV2 is load-bound for N=32768; 8.5 → 7.2 ms.
Result: **4,456.01 ms (1.672×)**, 235,317 tok/s. `check`: PASS N1 (max_loss_abs 0.0050, sample_norm_rel 0.41%). Commit `0f9a708`.

## Round 6 — Python-scalar residual mix, single-pass Muon grad stack
- `(0-d fp32 tensor) * (bf16 tensor)` is lowered by torch_npu to fp32 Mul + Cast (two kernels) in fwd and bwd; `_ResidualMix` uses the scalars as Python floats (cached per parameter version, one D2H per step) → single bf16 Muls with identical rounding. **Bitwise** (verified).
- `_reduce_muon` stacks grads directly into the padded comm buffer.
- Remaining fp32↔bf16 casts on (32768,1536) are torch_npu's fp32-only `EmbeddingDenseGradV2` path (41 ms/step) — inherent at this level.
- Not pursued (≤1% each, non-trivial risk): overlapping reduce-scatter/Pack (~35 ms) with the backward via sub-grouped Muon collectives (changes HCCL chunking), custom AscendC kernels (~10% potential).
Result: **4,378.85 ms (1.701×)**, 239,464 tok/s, Peak HBM 38.56 GB. `check`: PASS N1 (max_loss_abs 0.0050, param_norm_rel 3.9e-6, sample_norm_rel 0.30%). Commit `755e031`.
Second timing run: 4,387.36 ms (1.698×) → run-to-run spread 0.19%.

## Final numbers (candidate `755e031`)
| | Baseline | Final | |
|---|---:|---:|---|
| ms/update | 7,448.18 | **4,383** (mean of 4,378.85 / 4,387.36) | **1.699× speedup** |
| tokens/s | 140,783 | **239,231** | +70% |
| Peak HBM / NPU | 46.19 GB | **38.56 GB** | −7.6 GB |
| check | — | **PASS tier N1**: max_loss_abs 0.0050 (0.054%), param_norm_rel 3.9e-6, sample_norm_rel 0.30% | thresholds 0.02 / 0.002 / 0.01 |
