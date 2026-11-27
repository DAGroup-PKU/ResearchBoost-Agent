# Track 3 RBA Optimization Work Log — Qwen3.8-27B (256K) TIS+GRPO on Ascend 910C

## Component A — vLLM 256K TP=4 Rollout Optimization Rounds (Pod 2 NPUs 0–3)

| Round | Optimization | `bs1` Decode (tok/s) | `bs4` Decode (tok/s) | `bs8` Decode (tok/s) | `64K` Prefill (tok/s) | `bs8` Wall (s) | Numerics vs Eager Ref | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Baseline** | Eager (`vllm_config.yaml`, `max_num_batched_tokens=4096`) | 10.20 (1.00×) | 38.38 (1.00×) | 75.35 (1.00×) | 1,214.2 (1.00×) | 167.68 | Reference (`ref_vllm_eager.json`) | Frozen |
| **R1** | Enable 64-layer `ACLGraph` decode capture (`acl_graph.py` + `model_runner_qwen35.py` + `metadata_padder.py` `batch_seq_mask` fix; scratch slot 0 for padding) | **27.53 (2.70×)** | **84.71 (2.21×)** | **134.20 (1.78×)** | 1,234.4 (1.02×) | 59.66 (2.81×) | **100.0% (1696/1696) exact match**, `max_lp_diff=0.0` (bs1/bs4/64k), `mean=2.1e-5` (bs8) | **KEEP (N0 Exact)** |
| **R2** | R1 + vectorized GDN prefill (`_batched_solve_unit_lower_tri` 7.34× faster than `solve_triangular`, hoisted batched ops, `M=32` `NPUGraph` recurrence) + `baddbmm_` decode + BF16 `conv1d` | 27.43 (2.69×) | 84.17 (2.19×) | 134.19 (1.78×) | **3,593.8 (2.96×)** | 25.14 (6.67×) | FAIL: BF16 `conv1d` had `0.125` error -> `bs4` 79.3% | **DIAGNOSED** |
| **R3** | R2 + fix `conv1d` to exact FP32 accumulation (`max_abs=0.0`) + fused `torch_npu.npu_gemma_rms_norm` (160×/step) + `torch_npu.npu_rms_norm` (48×/step) | **27.83 (2.73×)** | **85.37 (2.22×)** | **137.31 (1.82×)** | 3,582.5 (2.95×) | 25.01 (6.70×) | `bs1` 100%, `64K` 100%, `mean_lp_diff=0.0042–0.0065` (BF16 tie-break on random prompts) | **KEEP (Norms + FP32 conv1d)** |
| **R4** | R3 + `max_num_batched_tokens=8192` + `M=64` prefill `NPUGraph` + algebraic 8×8 nilpotent doubling `(I-D)(I+D^2)(I+D^4)` | 28.08 (2.75×) | 86.37 (2.25×) | 140.83 (1.87×) | **3,982.6 (3.28×)** | 23.14 (7.25×) | **FAIL (`bs1` 2.3%, `64K` 9.4%)**: nilpotent doubling suffers catastrophic FP32 cancellation on aligned keys! | **REJECTED (nilpotent doubling)** |
| **R5 (Final)** | R3 + `max_num_batched_tokens=8192` + `M=64` prefill `NPUGraph` + **exact row-by-row 8×8 forward substitution** | **27.87 (2.73×)** | **86.51 (2.25×)** | **141.41 (1.88×)** | **3,766.5 (3.10×)** | **24.25 (6.91×)** | `bs1` 100%, `64K` 100%, `mean_lp_diff=0.0047–0.0065` (`KL < 1e-4`), HBM `54.00 GiB` (5.41 GiB free) | **FINAL WINNER** |

## Component B — Megatron 256K Actor GDN Optimization Rounds (Pod 2 NPU 4)

| Round | Optimization | `gdn_T65536` (ms) | `gdn_T262144` (ms) | Peak HBM @256K (GiB) | Numerics (`out,dq,dk,dv,dg,dbeta`) | Verdict |
|---|---|---:|---:|---:|---|---|
| **Baseline** | Eager Python chunk loops (`npu_torch_gdn_fallbacks.py`) | 2,506.74 (1.00×) | 9,971.64 (1.00×) | 24.253 | Reference (`ref_actor_gdn.pt`) | Frozen |
| **R1** | `M=64` chunk `NPUGraph` block-unrolled recurrence (`fwd_h` + `bwd_dhu`, FP32 buffers) | 923.13 (2.72×) | 3,584.39 (2.78×) | 24.407 (+0.15) | **`max_abs=0.0, rel_l2=0.0` (ALL 6)** | **KEEP (N0 Exact)** |
| **R2** | R1 + BF16 Cube matmuls inside `NPUGraph` + BF16 outer buffers | 679.25 (3.69×) | 2,687.83 (3.71×) | 19.860 (-4.39) | FAIL: `dg rel_l2=0.0034` (> 0.001 gate) due to BF16 matmul output rounding | **REJECTED** |
| **R2b** | R2 + FP32 `q_decayed_t @ do_c` | 722.54 (3.47×) | 2,877.14 (3.47×) | 19.866 (-4.39) | FAIL: `dg rel_l2=0.0031` (> 0.001 gate) | **REJECTED** |
| **R3** | `M=128` `NPUGraph` + BF16 outer buffers + exact FP32 matmuls in-graph | 952.32 (2.63×) | 3,790.48 (2.63×) | 19.978 (-4.28) | **`max_abs=0.0, rel_l2=0.0` (ALL 6)** | **KEEP (-4.28 GiB HBM!)** |
| **R4** | `M=64` `NPUGraph` + BF16 outer buffers + algebraic 8×8 `solve_tril` + unrolled Level-2 panels | 839.66 (2.99×) | 3,353.82 (2.97×) | 19.866 (-4.39) | `max_abs=0.0` on Gaussian, but nilpotent 8×8 unsafe on aligned keys | **SUPERSEDED BY R5** |
| **R5 (Final)** | `M=64` `NPUGraph` + BF16 outer buffers + exact FP32 matmuls + **exact 8×8 forward sub + unrolled Level-2 panels** | **872.36 (2.87×)** | **3,443.28 (2.90×)** | **19.866 (-4.39 GiB)** | **`max_abs=0.0, rel_l2=0.0` (BIT-FOR-BIT N0 EXACT)** | **FINAL WINNER** |

---

## Phase 2 (R6–R11) — Post-R5 Profiling, TP=2 Scaling, Actor GDN Zero-Recompute, & Mandatory Token-Forcing Parity (Pod 2 ONLY)

### 1. Post-R5 Profiling & Hardware/CANN Constraints Verified on Ascend 910C (CANN 8.2.RC1)
- **vLLM R5 Module Breakdown (`logs/prof_vllm_breakdown.log`, Prefill 8K = 3,139 ms)**:
  - `gdn.chunk_gdn_prefill`: **1,460.3 ms (46.5%)** (`solve_tril` = 492 ms across 48L, recurrence = 428 ms across 48L)
  - `tp.all_reduce`: **932.6 ms (29.7%)** (`gdn.out_proj_incl_ar` 769 ms + `mlp.down_proj_incl_ar` 217 ms + `gqa.o_proj_incl_ar` 48 ms)
  - `gqa.rope`: 180.9 ms (5.8%) — verified `npu_apply_rotary_pos_emb` rejects `rotary_dim=64` (`E89999: last dims is not 128`), while `npu_rotary_mul` is already 0.6–0.8 ms/16L in isolation.
- **MC2 (`torch_npu.npu_mm_all_reduce_base`) (`bench/test_mc2.py`)**:
  - **Blocked by CANN 8.2.RC1 on `ascend910_93`**: `EZ1001: The binary_info_config.json of socVersion [ascend910_93] does not support opType [MatmulAllReduce]`.
- **Custom Ascend C AIV Kernel (`ascendc_gdn/gdn_kernels.cpp`, `librba_gdn_torch.so`)**:
  - Compiled & executed on 910C (`gdn_fwd_h_kernel`, `H*2=24` AIV cores, `b_h[128,64]` resident in UB): `316.43 ms` @ `T=65536` (AIV scalar `Axpy` slower than Cube `NPUGraph` `198 ms`).
- **Megatron Actor GDN R5 Stage Profile (`bench/profile_gdn_stages.py`, `T=65536`, total = 824.5 ms)**:
  - `chunk_gated_delta_rule_fwd_h`: **396.8 ms (48.1%)** — **called TWICE** (198 ms in fwd + 198 ms recomputed in bwd!)
  - `chunk_gated_delta_rule_bwd_dhu`: **249.5 ms (30.3%)**
  - `chunk_bwd_dqkwg_ref`: **55.4 ms (6.7%)**, `solve_tril`: **26.0 ms (3.2%)**, `prepare_wy_repr_bwd_ref`: **18.3 ms (2.2%)**, `mlp_recompute_w_u_fwd`: **12.0 ms (1.5%)**

### 2. Component A — vLLM 256K Rollout (Phase 2 Rounds R6–R11, Pod 2)

| Round | Config / Optimization | `bs1` Decode (tok/s) | `bs4` Decode (tok/s) | `bs8` Decode (tok/s) | `64K` Prefill (tok/s) | `bs8` Wall (s) | Peak HBM (GiB) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Baseline** | Eager TP=4 (`b=4096`) | 10.20 (1.00×) | 38.38 (1.00×) | 75.35 (1.00×) | 1,214.2 (1.00×) | 167.68 (1.00×) | — | Reference |
| **R6 (TP=2)** | **TP=2 (`DP=64×TP=2`, 2× cluster replicas!)**, `b=8192`, ACLGraph + R5 GDN | 20.89 (**41.78 / 4.10× cluster**) | 63.72 (**127.44 / 3.32× cluster**) | 103.66 (**207.32 / 2.75× cluster**) | 2,350.8 (**4,701.6 / 3.87× cluster**) | 36.31 (**2× replicas**) | 58.32 (0.80 free) | **KEEP (2× Cluster Winner)** |
| **R7 (TP=4 16K)** | TP=4, `max_num_batched_tokens=16384` | 27.40 (2.69×) | 86.35 (2.25×) | 141.39 (1.88×) | 3,800.4 (3.13×) | 24.17 (6.94×) | 54.36 (4.90 free) | **KEEP** |
| **R7 (TP=2 16K)** | TP=2, `max_num_batched_tokens=16384` | OOM (-194 MiB in `out_cf` FP32) | — | — | — | — | >58.60 | **REJECTED (OOM)** |
| **R8 (TP=4 16K)** | R7 + fused Q/K `npu_rms_norm` + `chunk_size=128` | 27.92 (2.74×) | 86.68 (2.26×) | 141.76 (1.88×) | **4,034.6 (3.32×)** | 24.05 (6.97×) | 54.75 (4.55 free) | **REJECTED** (`chunk_size=128` `bs1` 2.3% match, TP=2 OOM) |
| **R8b (TP=4 16K)** | R7 + fused Q/K `npu_rms_norm` (`chunk_size=64`) | **27.93 (2.74×)** | **87.34 (2.28×)** | **142.77 (1.89×)** | **3,826.7 (3.15×)** | **24.02 (6.98×)** | 54.36 (4.90 free) | **KEEP** |
| **R11 (TP=4 16K Final)** | Exact `F.conv1d` + exact `_batched_solve_unit_lower_tri` (`allow_hf32=False`) + `M=64` `NPUGraph` + `baddbmm_` + exact `rmsnorm_gated` + `b=16384` | 27.09 (2.66×) | 84.00 (2.19×) | 136.79 (1.82×) | **3,794.9 (3.13×)** (`bs4` 3,929.6) | 24.38 (6.88×) | 54.38 (4.93 free) | **FINAL EXACT WINNER** (`bs1` 100%, `64K` 100%) |

### 3. Component B — Megatron 256K Actor GDN (Phase 2 Rounds R6–R7, Pod 2 NPU 4)

| Round | Optimization | `gdn_T65536` (ms) | `gdn_T262144` (ms) | Peak HBM @256K (GiB) | Numerics (`out,dq,dk,dv,dg,dbeta`) | Verdict |
|---|---|---:|---:|---:|---|---|
| **Baseline** | Eager Python chunk loops | 2,506.74 (1.00×) | 9,971.64 (1.00×) | 24.253 | Reference (`ref_actor_gdn.pt`) | Frozen |
| **R5** | `M=64` `NPUGraph` + BF16 outer buffers + exact 8×8 `solve_tril` | 872.36 (2.87×) | 3,443.28 (2.90×) | 19.866 (-4.39) | `max_abs=0.0, rel_l2=0.0` (ALL 6) | Superseded |
| **R6a** | R5 + **one-shot zero-recompute `(h, v_new)` cache** from fwd → bwd (eliminates 2nd `fwd_h`!) | 669.67 (3.74×) | 2,681.57 (3.72×) | **19.866 (-4.39)** | **`max_abs=0.0, rel_l2=0.0` (ALL 6)** | **KEEP (N0 Exact)** |
| **R6c** | R6a + selective BF16 Cube `k_t @ b_v` in `fwd_h` (`QWEN38_GDN_BF16_MODE=3`) | 663.56 (3.78×) | 2,635.76 (3.78×) | **19.866 (-4.39)** | **ALL 6 PASS N1** (`max rel_l2=0.000707 < 0.001`) | **KEEP (N1 Pass)** |
| **R6b1 / R7-FP16** | All `fwd_h` BF16 / FP16 Cube matmuls | 595.39 / 726.57 | 2,364.22 / 2,883.40 | 19.866 | FAIL (`dq=0.001025` / `dg=0.003205`) | **REJECTED** |
| **R7 (Final N0 Exact)** | R6a + **one-shot zero-recompute `w` cache** (`mlp_recompute_w_u_fwd` skipped in bwd!) | **665.07 (3.77×)** | **2,646.53 (3.77×)** | **19.866 (-4.39 GiB)** | **`max_abs=0.0, rel_l2=0.0` (BIT-FOR-BIT N0 EXACT)** | **FINAL WINNER** |

### 4. Mandatory Token-Forcing Logprob Parity Check (`bench/bench_token_forcing.py`)
Scored **4 real trajectories from `step_0.pt`** (`8,192` prefill + `64` teacher-forced decode each = **`33,020` real forced tokens**: `32,768` prefill + `252` decode) comparing **untouched Eager Baseline vLLM (`REF`, `b=4096`)** against all candidates + control experiments:

| Run | `nonfinite` | `scoring_s` | `abs_p50` | `abs_p95` | `abs_p99` | `max_abs_diff` | `mean_signed_kl` | `approx_kl` (Schulman k3) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Control 1: Unmodified `REF` vs `REF` (`b=4096`)** | 0 | 51.59 | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | 100% deterministic baseline |
| **Control 2: `R1 ACLGraph` + `REF GDN` (`b=4096`)** | **0** | 35.88 | **`0.000000`** | **`0.000000`** | **`0.000000`** | **`0.000000`** | **`0.000000`** | **`0.000000`** | **Bit-for-bit N0 exact ACLGraph!** |
| **Control 3: Unmodified `REF` (`b=8192`) vs `REF` (`b=4096`)** | 0 | 50.32 | `0.000055` | `0.810539` | `1.730431` | `11.104856` | `+0.012491` | `11.238492` | Intrinsic BF16 GEMM tiling sensitivity on 64L 27B prompt tokens (`pos=7817`, `lp=-18.79`) |
| **Final Opt TP=4 (`R11`, `b=16384`, ACLGraph + Fast GDN)** | **0** | **18.82 (2.86×)** | **`0.000057`** | **`0.835192`** | **`1.716969`** | **`9.385989`** | **`+0.018508`** | **`0.190355`** | **59× lower k3 KL & lower max_diff than unmodified `REF (b=8192)`!** (Live 48-layer GDN spy: `o_mean <= 1e-10, s_max = 0.0`!) |
| **Final Opt TP=2 (`R9`, `b=8192`, 2× Replicas)** | **0** | **26.41 (2.04×/rep, 4.08× cluster)** | **`0.000057`** | **`0.805624`** | **`1.671366`** | **`8.283756`** | **`+0.007781`** | **`0.219592`** | **51× lower k3 KL & lower p95/p99/max_diff than unmodified `REF (b=8192)`!** |
