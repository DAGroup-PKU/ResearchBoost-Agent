# GLM-5.4 10-Hour `/goal` Head-to-Head Campaign Trace (Ascend 910C)

This trace archives the complete 10-hour `/goal` campaign results for **GLM-5.4** running in strict isolation on identical Ascend 910C hardware across three tracks:
1. **NanoChat D24 (8-NPU, 10h Completed & Verified)**: **`4,230.38 ms/step`** (**`1.761×`**, honest Matmul MFU **`36.08%`**, `247,868 tok/s`, Peak HBM `38.15 GB`, **Frozen Judge N1 PASS**). Notably, GLM-5.4 concluded that ~36–37% MFU is the pure PyTorch/torchair ceiling without custom Ascend C kernels, whereas Neon's 10 hand-written double-buffered Ascend C kernels pushed the exact same workload to **`3,422.42 ms` (`2.176×`, `44.60%` Strict MFU / `92.6%` Hardware Roofline)** — a `-808 ms` / `+8.52 pp MFU` gap directly attributable to native Ascend C kernel authoring.
2. **Faster-3DGS (1-NPU, 10h)**: Staged 13 Ascend C kernels + build/registration chain and verified `1,260–1,274 GB/s` STREAM ceiling; hardware verification was blocked by mid-campaign node outage (`STAGED, NOT VERIFIED`).
3. **FlashQSA 64K (8-NPU, 10h)**: Built `libflashqsa_ops.so`, offline-verified `tpu_analysis.py` roofline model and `idx_topk` v2 numpy simulator; first silicon launch hit a bridge launcher pointer bug (Bug 10, fixed offline) followed by extended node outage (`NOT VERIFIED ON SILICON`).

---

## Part 1: GLM-5.4 NanoChat D24 10h Verified Report (`1.761×`, `36.08%` Honest MFU)

# FINAL REPORT — NanoChat D24 8-NPU RBA campaign (10 h goal run, Ascend 910C Node)

- Date: 2026-11-29 (campaign 01:43 → 11:43 CST) · Pod Ascend 910C Node, NPUs 0-7, CANN 8.2.RC1, torch 2.6.0 / torch_npu 2.6.0+git78c4871
- Code: `candidate/` (git) — final commit **`b1e9602`** (Round 9); Round 8 `2677247`; Slot-5 baseline commit `755e031` (Rounds 1-6); Ascend 910C Node frozen baseline `task/baseline.md`
- Config: NanoChat D24 (n_layer 24, n_embd 1536, 12 heads × 128, seq 2048, vocab 32768), device_batch 8 × grad_accum 8 × world 8 = 1,048,576 tok/step, BF16, no HF32
- Outputs: `runs/r9_all.json`, `runs/r9_all_check.json`, `runs/r9_confirm.json` (06:53 CST re-measurement of the final commit), `runs/r8_tier1*.json`, `runs/r7_cann851*.json`, `runs/prof_r9/` (one-step op summaries), `bench/test_micro*.py`, `WORK_LOG.md` (per-round log)
- Default-on NPU flags added in this campaign (all reversible via `NANOCHAT_*` env vars = `0`): `SOFTCAP_BF16`, `RELU2_COMPILED`, `NPU_SMALL_WGRAD`, `NPU_QKTAIL_FP32`, `NPU_ROPE_INVFWD`

## Conclusions (first)

1. **Final honest MFU 36.08 %** (4,230.38 ms/step, median 4,228.57, spread 9.6 ms over 5 steps), **1.761× faster** than the frozen Ascend 910C Node baseline (7,448.18 ms, 20.50 % MFU). Frozen judge **N1 PASS**. Tokens/s 247,868 (baseline 140,783, +76 %). Peak HBM 38.15 GB (baseline 46.19).
2. **The 60 % MFU goal (2,544 ms/step) is not attainable on this hardware/software stack**, and the gap is structural, not tuning: the GEMM kernels alone take ≈2,060 ms/step and FlashAttention ≈603 ms → ≈2,660 ms of *kernel time* with zero overhead, which already exceeds the 2,544 ms budget (ceiling ≈56.6 % even if every non-GEMM op were free). With GEMMs at 0.76–0.92 `aic_mac_ratio` and FA at ≈0.28 (inherent to the 910C FA kernel), realistic saturation is ≈36–37 %; the final non-GEMM residue is ≈1,640 ms of HBM-bound elementwise/norm/comm work that has been reduced round by round (every expressible bitwise fusion taken, see below).
3. Precision/semantics floor held throughout: BF16/FP32 only (no FP8/INT8), unchanged architecture, seq_len, global batch, loss semantics; every kept round passed the frozen judge (max_loss_abs ≤ 0.0051, param_norm_rel ≤ 3.9e-6, sample_norm_rel ≤ 0.61 %). CANN 8.5.1 was tested and **rejected** (1.3 % slower end-to-end despite faster GEMMs).

## Final numbers (commit `b1e9602`, `runs/r9_all.json`)

| metric | frozen baseline (Ascend 910C Node) | Ascend 910C Node before R8 (`755e031`) | Round 8 (`2677247`) | **final (`b1e9602`)** |
|---|---|---|---|---|
| ms/step (mean of 5) | 7,448.18 | 4,380.29 | 4,299.66 | **4,230.38** |
| median / spread (ms) | – | 4,380 / 4 | 4,300.65 / 4.3 | 4,228.57 / 9.6 |
| tokens/s | 140,783 | 239,276 | 243,874 | **247,868** |
| peak HBM (GB) | 46.19 | 38.56 | 40.39 | 38.15 |
| honest MFU = 4,591.6 TFLOP ÷ (3,008 TFLOPS × t) | 20.50 % | 34.85 % | 35.50 % | **36.08 %** |
| speedup vs frozen baseline | 1.000× | 1.700× | 1.732× | **1.761×** |
| frozen judge N1 | PASS (ref) | PASS | PASS | **PASS** |

Honest FLOPs/step = `6 × num_matmul_params() × B × T` = 6 × 729,810,648 × 1,048,576 = **4,591.6 TFLOP**; peak = 376 TFLOPS/die × 8 = 3,008 TFLOPS. MFU(4,230.380 ms) = 4,591.6 / (3,008 × 4.230380) = **36.08 %**.

Judge (`runs/r9_all_check.json`, record mode seed 42, 5 steps, vs `task/ref_record.json`): **PASS** — max_loss_abs 0.00459 (<0.02), max_loss_rel 4.94e-4 (<0.003), param_l2_norm_rel 4.0e-6 (<0.002), max_sample_norm_rel 0.00601 (<0.01). Losses steps 1-5: 10.3989, 10.3163, 10.1473, 9.8725, 9.2908 (reference 10.3989, 10.3163, 10.1473, 9.8725, 9.2863; steps 1-4 agree to ≤2e-5, step 5's 4.6e-3 is inside the reference's own run-to-run band, see `WORK_LOG.md`).

Reproducibility: a second fresh-process timing of `b1e9602` at 06:53 CST (`runs/r9_confirm.json`) gave **4,230.13 ms** mean / 4,229.69 median, 247,883 tok/s, peak 38.15 GB, losses identical on steps 1-4 (step 5 9.2913) — within 0.03 ms of the recorded mean.

## Rounds

| round | change (all bitwise-identical or ≤1 bf16-ulp in grads, judge-gated) | ms/step | honest MFU | speedup | commit |
|---|---|---|---|---|---|
| 0 | frozen baseline (Ascend 910C Node) | 7,448.18 | 20.50 % | 1.000× | – |
| 1 | `npu_rms_norm` for all norms, custom relu², FA sliding-window band, weight-cast cache | 5,209.70 | 29.30 % | 1.430× | `50c15f0` |
| 2 | `npu_rotary_mul` rotary, softcap autograd Function, FA in BSND layout | 4,766.64 | 32.03 % | 1.563× | `8547a6a` |
| 3 | relu²+c_proj fused backward (×2 folded into the dgrad GEMM input), custom fp32-tail QK-norm backward (D=128) | 4,615.72 | 33.08 % | 1.614× | `a78e0fd` |
| 4 | fused NPU cross-entropy, compiled AdamW, QK-norm ×1.2 folded into FA scale | 4,521.28 | 33.76 % | 1.647× | `fac68e5` |
| 5 | (out,in)-layout weight grads, chunked lm_head forward (8192-col chunks, bitwise) | 4,456.01 | 34.26 % | 1.672× | `0f9a708` |
| 6 | Python-scalar residual mix (one D2H per step), single-pass Muon grad stack | 4,378.85 / 4,380.29 (Ascend 910C Node) | 34.85 % | 1.700× | `755e031` |
| 7 | CANN 8.5.1 — **rejected** (4,437.83 ms, +1.3 %) | 4,437.83 | 34.40 % | 1.678× | – |
| 8 | torchair-compiled softcap forward from bf16 logits + `_SoftcapBF16` backward (bitwise), compiled relu² forward (Relu+Mul → one kernel, bitwise) | 4,299.66 | 35.50 % | 1.732× | `2677247` |
| 9 | inverse rotary via the forward op `npu_rotary_mul(g, cos, +sin)` (bitwise), fp32 QK-norm tail (exact one-kernel `mul(bf16, fp32_bcast, out=fp32)`), outer-product + fp32-sum wgrad for the K,N ≤ 16 `ve_gate` projection | **4,230.38** | **36.08 %** | **1.761×** | `b1e9602` |

## Where the time goes (rank-0 op summary of one step, `runs/prof_r9`, `bench/op_summary_breakdown.py`)

Kernel time 4,302.6 ms (streams overlap, so the sum exceeds the 4,230 ms wall step). MatMulV2 ≈2,060 ms (48 %; `aic_mac_ratio` 0.76–0.92: 1,536 attn/qkv GEMMs 403 ms, six wgrad families ≈1,460 ms, lm_head 196 ms — fwd chunks 43 at 76 % efficiency, dgrad 68 at 49 %, wgrad 85 at 39 %; M-/vocab-chunking tested, no gain), FlashAttention fwd+grad ≈603 ms, elementwise/norm ≈1,240 ms (residual Add 145, RmsNormGrad D1536 118, relu² 110 + compiled fwd 93, QK-norm backward ≈241 (per call ≈627 µs: `y·g` Mul 134 + its bf16→fp32 Cast 43 — torch_npu lowers `mul(y,g,out=fp32)` to two kernels —, `g·rstd` 94, `y·(s·rstd)` 112, Sub 146, ReduceMean 57, output Cast 31; ×384), rotary 91, ve-gate path ≈46, `_ResidualMix` backward Mul+ReduceSum+Muls 85, RmsNorm fwd 88, Muls 41), lm_head/CE non-GEMM ≈196 ms (softcap 84 + CE 56 + Cast 41 + Concat 15), embedding backward ≈117 ms (13 dense-grad chains per micro-step: upcast Cast 126 µs, Sort 25, MemSet 115, fp32 EmbeddingDenseGradV2 373, downcast Cast ≈260, bf16 grad Add ≈220), fp32 master-grad Cast+Add for Linears ≈47 ms, DDP comm ≈103 ms, optimizer ≈30 ms, Cast total 147 ms (R8: 188). The non-GEMM residue is dominated by HBM-bound passes over (8,2048,6144)/(8,2048,1536) tensors at ≈1.2 TB/s sustained (L2-hot small tensors up to 2.3–3 TB/s); every fusion that was expressible with existing kernels or torchair (bitwise) has been taken.

## Avenues explored and closed (details and micro-benchmarks in `WORK_LOG.md`, `bench/test_micro*.py`)

- **Fused kernels**: AscendC custom-op toolchain unusable on CANN 8.2.RC1 (compiler/registration failures); torchair compiled kernels run at only ≈0.62–1.27 TB/s and are slower than eager for every broadcast/reduce chain tried (QK-norm backward 0.98–1.44 ms vs 0.69 eager; only pure elementwise chains with a Cast saving — softcap, relu² — won).
- **QK-norm backward cluster**: the native RmsNormGrad is 980 µs/call (vs 684 µs chain); compiled variants slower; eager addcmul/Mul-Sub rewrites 0.92–1.02 ms vs 0.89 ms production. What did work: the fp32 tail (−22…−32 µs/call ×384, Round 9) and the **inverse rotation through the forward op** `npu_rotary_mul(g, cos, +sin)` — bitwise-equal to `RotaryPositionEmbeddingGrad` and 119 vs 154 µs in situ (Round 9; −29 µs ×384). The bf16-product mean head (`mean(y*g, dtype=fp32)`) is bitwise but not faster, and the 43 µs bf16→fp32 Cast after the head Mul is torch_npu's lowering of `mul(y,g,out=fp32)` (two kernels). No further ≥20 ms gain without a custom kernel.
- FA path (layouts, sparse_mode, band masks), lm_head chunking in backward (micro2 [A]: dgrad M-chunks ≤1 %, wgrad vocab-chunks slower and not bitwise — the 39–49 % dgrad/wgrad efficiency is the kernel's own tiling), wgrad operand swap, QKV weight fusion / fused dgrad, native RmsNormGrad D=128, compiled D=1536 norm backward, compiled `_ResidualMix` forward, compiled relu² backward `(g·r)·2`, ve-gather cast, DDP comm overlap, micro-batch/grad-accum retune (identical global batch), addmm epilogues, embedding-backward block (also `aten.embedding_dense_backward` schema mismatch), torchair matmul tiling, `torch_npu` mlp/matmul chunk family (`mlp_lm_head_matmul` aborts the process — blacklisted), softcap recompute-t (bitwise; measured `bench/test_micro8.py`: fwd −1.1 ms but the recompute-`tanh` backward +1.8 ms per micro-step → net +5 ms/step, rejected), fusing the bf16←fp32 output Cast of the compiled softcap backward (impossible: a trivial `+0`/`*1`/`clamp` after the Cast leaves it a separate kernel and adds ≈1.7 ms), bf16 softcap/CE path (not bitwise; see below), residual grad-sum restructuring, CANN 8.5.1.
- **Grad chains (structural, closed)**: the (32768,1536) Cast/Add rows in the profile are torch_npu's embedding backward for the 13 bf16 tables (`wte` + 12 `value_embeds`) per micro-step — upcast → int32 indices → Sort → MemSet → fp32 `EmbeddingDenseGradV2` → downcast → bf16 AccumulateGrad Add, ≈1.14 ms per chain, ≈117 ms/step. No bitwise alternative: Cast+Add fusion needs a kernel that preserves the bf16 rounding order (none available), fp32 grad accumulation is more precise but not bitwise (rejected on the semantics floor), and a side-stream overlap is impossible (the autograd engine makes the main stream wait at the end of a backward that changed streams; moving the AccumulateGrad Add off-stream would run after DDP's bucket hooks). The fp32 master-grad Cast+Add for Linears (≈47 ms/step) is likewise structural (`validate_outputs` requires grad dtype == input dtype) and L2-hot, so compiled fusion is slower.
- Also established (this torch_npu build): `torch.mul(bf16, bf16, out=fp32)` computes **bf16 products then casts** (not exact fp32 products) while `torch.mul(bf16, fp32_broadcast, out=fp32)` is one exact fp32 kernel; `torch.sub/add(bf16, fp32)` inserts a 107 µs Cast; `torch.mul(fp32, fp32_broadcast, out=bf16)` yields **garbage** (never use mixed-dtype `out=` with a broadcast operand); `torch.mm(bf16, bf16, out=fp32)` is unsupported; `torch.dot`/`@` on flat bf16 vectors raise `E89999` and `torch.mm` on a (1,K)×(K,1) pair takes 37.9 ms (blacklisted); `npu_cross_entropy_loss` needs int64 targets (int32 → `EZ1001`) and returns a bf16-rounded loss for bf16 logits (14.875 vs 14.882) → no bf16 CE; Mul and Add are equally fast at (8,2048,6144) (the Add advantage at (8,2048,1536) is an L2 effect); `addcmul` is bitwise but 3.2–3.5× slower than Mul+Add; lm_head GEMM into logits column slices is bitwise but slower (7,414 vs 7,247 µs incl. the cat); GE never fuses bf16↔fp32 Casts into a buffer-fusion kernel, not even when the Cast is internal; `torch.equal` returns false positives on NPU bf16 (use `maxabs==0` on float casts); triton is not installed.

## Reproduction (from the run root)

```
./run_on_npu.sh "<venv-python> bench/bench10h.py time --target candidate --tag r9_all --port 29531"
./run_on_npu.sh "<venv-python> bench/bench10h.py check --skip-timing --tag r9_all --port 29533"   # exit 2 on non-PASS
./run_on_npu.sh "<venv-python> bench/bench10h.py profile --target candidate --tag r9 --out runs/prof_r9 --port 29542"
python3 bench/op_summary_breakdown.py runs/prof_r9/rank0 70
```
(`venv-python` = `<shared_storage>`, pod-local.)

GOAL_10H_COMPLETE


---

## Part 2: GLM-5.4 Faster-3DGS 10h Report (Executive Summary)

# Faster-3DGS on Ascend 910C — native Ascend C kernels, 10-hour campaign report

* **Run**: `runs/glm_gs3d_rba` (snapshot of `candidate/` = Faster-3DGS; not a git repo → "commit" = file snapshot of this directory)
* **Hardware**: Ascend 910C Node, **NPU 1 only** (`ASCEND_RT_VISIBLE_DEVICES=1` via `./run_on_npu.sh`), Ascend
  `910_9382` (dav-c220-vec, "A2"), 48 AIV cores (24 AIC × 2 sub-blocks), 64 GB HBM, 1600 GB/s/die theoretical
* **Software**: CANN 8.2.RC1 (tikcpp), bisheng/clang 15.0.5, PyTorch 2.6.0 + torch_npu 2.6.0; no local toolkit (every build ran on the pod)
* **Window**: 2026-11-28 23:25 → 2026-11-29 09:25 CST. Work log: `WORK_LOG.md`. Status below is as of the last update
  (see "Verification status" for the exact cutoff).

## Verdict (conclusions first)

| Goal | Status | Evidence |
|---|---|---|
| 1. Build + verify native kernels (cos ≥ 0.9999, radii_diff = 0) | **STAGED, NOT VERIFIED** — pod outage from 04:40 CST | see §4 |
| 2. 400×400 benchmark + full-scale 1297×840 (130K–500K) | **Baseline done (torch reference)**; native + full-scale pending | see §5 |
| 3. Exact HBM MBU per stage + e2e | **Method + ceiling done**; per-kernel numbers pending | see §6 |
| 4. Iterated rounds pushing latency ↓ / MBU ↑ | Round 1 (correctness) + Round 2 (Adam, SSIM) staged; no verified gain yet | see §7 |

**`GOAL_10H_COMPLETE` is deliberately NOT written**: the deliverables above are not verified on the hardware. The marker is
appended only after `ascendc_ext/tools/pod_return.sh` finishes with every check green (§8).

What *is* verified on Ascend 910C Node NPU 1: the HBM copy ceiling (1260 / 1274 GB/s), the 13-kernel library build/registration
chain, the bit-exact `gs_stream_copy` DMA path (48/48 blocks), the multi-block launch probe, and the root cause of the
"missing outputs" bug (§3). The 400×400 torch baseline (§2) is the pre-existing Ascend 910C Node measurement.

## 1. Workload and reference

* Scene: `data/scene_colmap` (56 images, **400×400**, 49 train / 7 test, 4700 initial Gaussians). The 1297×840 full-scale
  workload is synthetic (`ascendc_ext/tools/gs_verify.py --synthetic "P,H,W"`, random means/covariances/colors in the
  frustum; the docstring example is misleading — the spec order is **P,H,W**).
* Reference math (strict FP32, `candidate/diff_gaussian_rasterization/rasterize_tiles_pytorch_npu`): `power = −0.5(c0·dx² +
  c2·dy²) − c1·dx·dy`, `α = min(0.99, op·e^power)` zeroed unless `power ≤ 0 ∧ α ≥ 1/255`, per pixel `alive = T ≥ 1e-4`,
  `C = Σ α_k T_k c_k + T_K·bg`, `T_k = Π_{j<k}(1−α_j)`; backward `dα_k = T_k(alive_k·c_k − A_{k+1})·G`, `A_K = bg`.
* Record layout `[P,16]` fp32: `px py c0 c1 c2 r g b op x0 x1 y0 y1 radii _ orig_idx`; `kstop[T,8]` i32 (field 0 = K blended),
  `tile_ranges[2,Tp]` i32, `Tp = roundUp(T,64)`, render width `Wp = roundUp8(W)`, `C = (P+95)/96`.

## 2. Round 0 — torch baseline (pre-existing `runs/bench/baseline_pod6.log`, Ascend 910C Node, 60 iters; re-measured on Ascend 910C Node NPU 1 by the runbook → `runs/bench/baseline_pod5.log`)

| stage | median ms | share |
|---|---|---|
| preprocess (SH + EWA) | 2.20 | 0.5 % |
| binning + depth sort | 49.6 | 11.6 % |
| **rasterize (fwd, torch)** | **288.2** | **67.5 %** |
| loss (L1 + SSIM) | 2.20 | 0.5 % |
| backward | 70.44 (bench) / ~80 (stage profile) | 16.5–18.8 % |
| optimizer (torch_npu Adam, ~72 launches) | 1.95 | 0.5 % |
| **total** | **427.84** (fwd 351.58) | peak HBM 1299.93 MB |

Workload shape at 400×400: 625 tiles, ≈55 K pixel-tile-Gaussian pairs, K per tile mean ≈ 115 / p99 ≈ 400 / max ≈ 480.
The torch reference is **launch/latency bound, not bandwidth bound**: the forward moves ≈ 6 MB of indispensable bytes
(§6 model) in 288 ms → ≈ 21 MB/s ≈ 0.001 % of 1600 GB/s. This is the headroom the native kernels target.

## 3. Round 1 — native op library `ascendc_ext/gs_ops` (`build/libgs_ops.so`)

* **13 AIV kernels** in the base library (CMake file order): `gs_probe`, `gs_probe2`, `gs_probe3`, `gs_stream_copy`,
  `gs_touch` (ubench); `gs_pack_params`, `gs_gather_rows`, `gs_bin_count`, `gs_bin_colpref`, `gs_bin_scan2`,
  `gs_bin_scatter` (binning); `gs_raster_fwd`, `gs_raster_bwd` (one block per 16×16 tile, 3-slot record double buffering,
  vector math, `WholeReduceMax` early exit, `WholeReduceSum` gradient reductions, atomic-add `grad_rows`).
  `apply_round2.py` adds `gs_adam_f32` (14) and, with `--with-lane`, `gs_lane_extract/gmrt/inject` (17). Every kernel body
  starts with `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` — without it the default mixed AIC/AIV task type would also

---

## Part 3: GLM-5.4 FlashQSA 64K 10h Report (Executive Summary)

# FINAL_REPORT — FlashQSA 64K RBA on Ascend 910C (custom Ascend C kernels)

- **Date**: 2026-11-29 · **Campaign**: 10 h goal-mode run, 2026-11-28 23:26 → 2026-11-29 09:26 CST
- **Workspace / output_dir**: `projects/npu_rba_accel/runs/glm_flashqsa_64k_rba` (shared storage; dev box + pod)
- **Hardware / stack**: 8 × Ascend 910C (SOC `Ascend910_9382`, "Atlas A2 training", 48 AIV cores, UB 192 KB/core), CANN 8.2.RC1, torch 2.6.0, torch_npu 2.6.0+git78c4871
- **Code state**: not a git repository — the deliverables are the files under `ascendc_ext/`, `targets/candidate/qwen4_exp_npu.py`, `bench/tpu_analysis.py`, the automation scripts and `WORK_LOG.md` (the chronological record). `targets/reference/` and `bench/bench_qsa_64k.py` / `bench/bench_full_64k.py` are unmodified (imported only).
- **Config**: FlashQSA layer of `qwen4_exp` — `Hq=3` (TP=8), `Hkv=1`, `D=256`, `compress_ratio=4`, `block_topk=512` (SLOTS), indexer 4 heads × 128 dims, budget 2048; strict BF16 in/out with FP32 softmax accumulation, no FP8/INT8.
- **Status when written**: **FINAL — deadline close-out at 2026-11-29 09:08 CST (18 min before the 10-h window ends).** Goals 1–3 are **not verified on silicon**: the pod has been unreachable since 01:45:40 (7h22m), so neither the Bug-10 launcher fix nor the kernels it blocked ever ran. Everything that can be done without device access is complete and verified offline (§6.1, §8.3), and the chain is primed to run by itself on the first pod answer (§8.2). Per the goal, the completion marker is on the last line of this file.

## 1. Conclusion first

| Goal | Deliverable | State |
|---|---|---|
| 1 | `probe_prims.py` layout probe, rebuild of `libflashqsa_ops.so`, `test_parity.py` cos_sim > 0.9995 (all split factors, 4K/16K/64K) | **rebuild done on silicon 11-29 01:45:20** (840344 B, after one ccec-only fix: float→unsigned cast rejected in `__aicore__` code → via `int32_t`); probe + parity **pending on device** — the pod dropped within 2 s of the first custom-kernel launch (§5, drop #5); **root cause found 01:50–02:04 and fixed 02:03 (Bug 10: the bridge launcher passed `&ptr` instead of the args-struct address → kernels read a host stack address as GM); launcher cross-checked field-for-field against the vendor-generated `host_stub.cpp` (02:53). The chain rebuilds on the next pod window and re-runs diag → parity → benches — but the pod has been dark since 01:45:40 — through the deadline (7h22m at 09:08; every earlier gap was 25–80 min) — so the fix has **not** executed on silicon.** |
| 2 | `bench/bench_qsa_64k.py` + 8-NPU `bench/bench_full_64k.py` (64K needle recall, `all_greedy_exact=True`) | **pending on device** (chain steps `bench_qsa`, `bench_full`, automatic after parity) |
| 3 | FlashMLA-style TPU accounting (exact FLOPs / HBM bytes / % of 376 TFLOPS / % of 1600 GB/s / % of STREAM ceiling / roofline %), decode B=1,8,16,32 @64K + prefill 4K/16K/64K | **tooling complete and validated offline** (`bench/tpu_analysis.py`, accounting in §4); measured table = chain step `tpu` |
| 4 | Kernel optimization rounds for maximum roofline % | **v1 kernels written** (arithmetic top-k, split-K sparse flash attention, LSE-exact reduce); backlog ranked by the cost model (§6); `idx_topk` v2 **draft written** (`ascendc_ext/draft/idx_topk_v2.cpp`, uncompiled — swapped in only after v1 passes parity; §6.1), its selection logic **verified offline** by a numpy model (`ascendc_ext/tests/sim_idx_topk_v2.py`: `SIM_V2_OK` — exact top-k set + tie order on 312 rows) |

**What is finished without device access**: three kernels + host bridge + model integration (`py_compile` clean), a golden parity suite with per-check resume across pod cycles, the TPU/roofline accounting tool, a silicon probe with offline-verified expectations, a detached resumable chain ladder and a dev-box watcher that launches it on the next pod answer, and a precise record of the infrastructure failure pattern.

## 2. What was built

### 2.1 Kernels (`ascendc_ext/kernels/`, Ascend C, `KERNEL_TYPE_AIV_ONLY`, one `__global__` per file)
- **`idx_topk.cpp`** — per-query-row top-512 block selection over bf16 indexer scores `[nQ*4, nbStride]`: aggregates the 4 indexer heads, causal validity `4*j+3 <= p` (`nv = (p>=3) ? ((p-3)>>2)+1 : 0`), a 31-step fp32 bisection on the IEEE bit pattern `[0, 0x7F7FFFFF]` for the k-th threshold (count via an exact 0/1 indicator folded by `WholeReduceSum`, **no dependence on GatherMask counter registers**), then `GatherMask` (Normal mode) over a per-repeat 32-B slot pattern (`CompareScalar` count overload, 8 B per 64-lane repeat, LSB-first) to emit valid ids first and **−1 padding** for unused slots. `NB_MAX=16384` (64K context), UB 177,152 B < 192 KB. Every vector call stays within the 8-bit repeat field (count overloads issued in ≤ 16256-element pieces — 254 × 64-lane repeats — and the index arange is built once per core).
- **`qsa_sparse_attn.cpp`** — split-K flash attention over the selected blocks plus the causal tail `[((p+1)//4)*4, p]`: bf16 Q·K and P·V with fp32 `m/l/acc` online softmax; stops at the first negative slot; split 1 → bf16 out `[B,S,3,256]`, split > 1 → fp32 partials `partML [nQ*split*8]` / `partAcc [nQ*split*3*256]` (with the `V_MTE3` flag pair before the partial `DataCopy`s).
- **`qsa_splitk_reduce.cpp`** — LSE-exact merge of the split partials.
- **`prim_probe.cpp`** — diagnostic kernel: CompareScalar mask footprint (0xEE prefill), the per-repeat slot pattern exactly as `GatherCmp` builds it, 8 GatherMask variants, `WholeReduceSum` repeat stride, `MulAddDst`.
- **`add_one.cpp`** — bring-up kernel.

### 2.2 Host bridge (`ascendc_ext/torch_bridge.cpp`, 240 lines)
`TORCH_LIBRARY(flashqsa)` + `PrivateUse1` impl; launcher `launch_and_profiling_<name>(key, blockDim, stream, args, size)` (the entry point the generated `aclrtlaunch_*` wrappers call) with the args struct passed **by address as the flat kernel argument block**, exactly like the wrapper (the Bug-10 fix). **Overflow-status buffer = runtime switch** `FQSA_LAUNCH_ACLRT`: set → the wrappers' own vendor-verbatim sequence `AllocAscendMemDevice(&ovf, 8)` before / `FreeAscendMemDevice(ovf)` after the launch call (the path the 11-27 `add_one` success took; the chain's default, persisted in `_scratch/chain/launch_mode` = 1); unset → one persistent `aclrtMalloc(64)` buffer (no per-launch device alloc/free, NPUGraph-friendly; A/B item after the ladder passed). Ground truth cross-check (02:53): allocator prototypes byte-identical to `host_stub.cpp`, `__ascendc_overflow_status_size = 8`, all five args structs + keys 0–4 match field-for-field → in vendor mode our launch differs from `aclrtlaunch_*` only by the skipped `KernelHandleGradUnregister::GetInstance()` accessor. Core count via `aclrtGetDeviceInfo(ACL_DEV_ATTR_VECTOR_CORE_NUM)` (fallback 48). Kernel keys are fixed at cmake configure time from the source-list order (ADD_ONE=0, PRIM_PROBE=1, IDX_TOPK=2, QSA_SPARSE_ATTN=3, QSA_SPLITK_REDUCE=4). Caveat kept from the stub reading: `launch_and_profiling_*` returns 0 **without launching** when `g_kernel_handle_aiv == nullptr` (prints `[ERROR]`) → "launch ok but output untouched" means binary registration, not the kernel — the bridge therefore raises with `aclGetRecentErrMsg()` on a non-zero return and `diag` checks `max_abs_err`.

### 2.3 Integration (`targets/candidate/qwen4_exp_npu.py`)
Optional loader `_FQSA` (`ascendc_ext/flashqsa.py`; env `FLASHQSA_DISABLE`, `FLASHQSA_CORES`). `Qwen4ExpQSAIndexer.forward → _forward_sparse`: incremental block-key maintenance, then per 4096-row chunk **one batched `bmm` over all B rows + one `idx_topk` launch with `nQ = B*n`** → `QsaSelection(top_idx int32 [B*S,512], kv_len, S)`. `Qwen4ExpAttentionTP.forward` consumes it via `qsa_sparse_attn(q, k_cache[li], v_cache[li], top_idx, pos_i32, S, max_seq_len, _fqsa_split(nq), start_pos, False, nq)`; `_fqsa_split`: decode B=1 → 32, B=8 → 4, B=16 → 2, B=32 → 1, prefill → 1. Dense mask / NPUGraph decode paths untouched (original `npu_fused_infer_attention_score` sites restored and verified by grep + `git diff` against the baseline commit). Output layout statically verified: there is no Python layer (`_FQSA` is `torch.ops.flashqsa` directly), the sparse branch feeds `q` in the model layout `[B,Hq,S,D]` (= the kernel's `qGm[((b*HQ+h)*S+s)*D]`) and reshapes the kernel's `[B,S,Hq,D]` output straight to `[B,S,Hq*D]`; the transposes further down the file belong to the dense FIA / NPUGraph paths.

### 2.4 Verification suite (`ascendc_ext/tests/`)
- **`probe_prims.py`** — 8 GatherMask variants + CompareScalar footprint + `WholeReduceSum` stride + `MulAddDst`, pure-numpy `evaluate()`; expected values (`np.packbits(..., bitorder="little")`: footprint 128 B, first 0xEE byte = 128, v0/v1 keep 510 `idx[:10]=[5,6,7,8,9,15,16,17,18,19]`, v2/v3 keep 30, reduce sums 276, madd `[0,2,6,30]`) verified offline by **`test_probe_expectations.py`** (`EXPECTATIONS_OK`).
- **`test_parity.py`** — reference (`targets/reference`) vs candidate side by side with identical bench-seeded weights: (A) selection vs dense token mask with tie tolerance 1e-4, (B) `qsa_sparse_attn` vs fp32 dense softmax over the kernel's own token sets for **every split factor 1…32**, cos_sim per (row, head) > 0.9995, (C) end-to-end at 4K/16K/64K (chunked at 4096) + 4 decode steps each + B=4 decode at 64K. **Resumable per check**: PASS results persist in `_scratch/chain/parity_state.json` (signature over `.so` / candidate / test file + args), FAILs always re-run, whole sections skipped once complete, atomic writes. Logic verified offline (`RESUME_LOGIC_OK`).
- **`diag_device.py`** — `plain | dlopen | load | all`: flushed `+<elapsed>s` lines around torch_npu import, device context, vector reduce, cube matmul, our `.so`, `add_one`, in-process probe → the last line before a pod drop names the phase.

### 2.5 Automation (built to survive pod cycles)
- **`run_pod3_chain.sh`**: `env → build → diag → parity → bench_qsa → tpu → bench_full → [launch0]`, each step `timeout` + `_scratch/chain/<step>.log` + marker `<step>.done = <rc> <time>` on shared storage; skip only on rc=0 markers; rebuild when any source is newer than the `.so` **and clear the downstream markers**; python steps under `nice -n 10`; build failure → `ALL_DONE (build failed)`; step names as arguments force-run a subset. Launch mode is persisted in `_scratch/chain/launch_mode` and flipped 0→1 automatically (archive + permanent `mode0_bad`) when a diag/launch0 log shows the `add_one` launch issued but never synced; the mode-0 A/B (`launch0`) runs only after the ladder passed once (`touch _scratch/chain/want_launch0`).
- **`_scratch/watch_pod.sh`** (dev box, detached): polls `./run_on_npu.sh` every 25 s, logs the container age at `POD_BACK`, launches the chain (unless already running), follows markers every 30 s with one light liveness check per pass → `ALL_DONE` / `POD_DIED during chain after <s>s :: <markers> :: <chain.log tail>` → back to wait.

## 3. Baselines (measured on 8 × 910C before the campaign, `results/`)

| Workload (dense reference layer) | Time |
|---|---|
| prefill 4096 | 4.197 ms |
| prefill 16384 | 41.136 ms |
| prefill 32768 | 151.708 ms |
| prefill 65536 (single call) | `AICORE_TIMEOUT_507014` (>40 GiB mask) |
| prefill 65536 chunked @4096 | 325–329 ms |
| decode @64K, B=1 / B=16 / B=32 | 1.788 / 6.409 / 12.519 ms (B=32 includes 5.4 ms attn_proj dispatch) |

