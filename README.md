# CUDA is No Longer the Moat

> **One-line takeaway:** On **Huawei Ascend 910C-64G** (verified on both **CANN `8.2.RC1`** and **CANN `8.5.1`**, PyTorch `2.6.0` + `torch_npu`), autonomous engineering agents (using our progressive-disclosure [`skills/ascend-opt/`](./skills/ascend-opt/SKILL.md) playbook) wrote **native Ascend C++ kernels from scratch**, eliminated silent AiCPU fallbacks, captured full 48-layer `NPUGraph`s with HCCL inside, and delivered **`2.18×` to `203.5×` verified speedups** across LLM pretraining (**`92.6%` physical roofline**), VLM SFT (`47.39%` MFU), 64-NPU end-to-end **full-256K Agentic RL (`2.82×` wall / `3.59×` rollout)**, **full-scale 30K-iter 3D Gaussian Splatting (`203.5×`, `27.51 dB` PSNR)**, and **176.7B GPU-aligned `bs=8, 8K/1024` serving (`3.41×` decode, `28.1%` STREAM MBU)** — all under a **strict BF16 / FP32 precision floor** (zero FP8/INT8 downgrade) and verified on **real pretrained weights & real datasets**.

---

## 1. At-a-Glance Results & Speedup Charts (Ascend 910C-64G, `376 TFLOPS/die` BF16 Peak)

![Ascend 910C Speedup Overview](./docs/speedup_overview_bar.svg)

![Round-by-Round Optimization Trajectories](./docs/round_progression_curves.svg)

| Project | What It Runs | Hardware | Before → After | Speedup | Memory / Exact MFU | Real-World Verification |
|---|---|---|---|---:|---|---|
| ⭐ **[`Flash-QSA-Ascend`](./Flash-QSA-Ascend)** | **Hand-written Ascend C 64K Sparse Attention + FlashQSA-Cube** (`libflashqsa_cann.so`) | 1–8 × 910C (`L=65,536`) | Full 64K: `TIMEOUT (>40 GiB) → 212.7 ms`<br>Decode `B=16/32`: `6.41/12.52 → 1.27/2.33 ms`<br>`indexer_relu_sum_mask`: **`1,347.1 GB/s`** (`84.2%` peak) | **5.05×–5.36×** (Decode)<br>**Unblocked** (64K Full) | **`>40 → 1.52 GiB`**<br>(**>26× less HBM**) | 8/8 golden FP32 parity **`cos_sim = 1.000000`**; FlashMLA-style roofline audit [`trace #11`](./traces/11_flashqsa_flashmla_peak_audit_trace.md) |
| **[`Faster-Qwen38-Next-Flash-Ascend`](./Faster-Qwen38-Next-Flash-Ascend)** | **Real 176.7B / 6.03B Active MoE + GDN + QSA** (131 shards, 360 GB, `TP=8, EP=8`) | 8–32 × 910C (2 TB HBM) | **GPU-Aligned `bs=8, 8K/1024`**: Decode `56.34 → 16.54 ms/tok` (**`483.8 / 60.47 tok/s`**), Prefill `7.30 → 6.29 s`<br>32-NPU `L=4096`: **`21,280 tok/s`** (`45.32×` over raw) | **3.41×** (`bs=8` Decode)<br>**45.32×** (`L=4096`)<br>**2.80×** E2E `8K/1024` | Decode MBU **`22.25%`** (**`28.1%` STREAM**)<br>`49.82 / 64 GiB` | Real 360 GB weights: **`100%` (136/136) exact greedy match**, 8/8 QA exact, 64K Needle exact recall [`trace #10`](./traces/10_flash_next_30mbu_goal_trace.md) |
| **[`Faster-3DGS-Ascend`](./Faster-3DGS-Ascend)** | **Full-Scale 3D Gaussian Splatting** (`CUDA → Ascend C`, R13–R24b, strict FP32) | 1 × 910C | **Full-Scale `1297×840` (`garden`, `138.8K` init)**: `5,716.15 → 28.10 ms/iter` (`35.59 it/s`)<br>`400×400` R13: `430.15 → 4.424 ms` (`97.23×`) | **203.46×** (`1297×840`)<br>**97.23×** (`400×400`)<br>**104.24×** (1K loop) | `17.67 GB` base → full 30K **`4.18M` G** in **`1h 43m`** | Real **Mip-NeRF 360 `garden` 30,000 iters**: **Test PSNR `27.512 dB` / SSIM `0.8685`** (beats SIGGRAPH'23 `27.41 dB`) [`trace #08`](./traces/08_faster_3dgs_fullscale_30k_trace.md) |
| **[`Faster-LLaVA-Ascend`](./Faster-LLaVA-Ascend)** | **LLaVA-1.5-7B Stage-2 SFT** (`Vicuna-7B` + `CLIP-L/336`, `GBS=128`) | 8 × 910C | Bench: `18,770 → 3,537.5 ms` (CANN 8.5.1: **`3,458.8 ms`**)<br>Real `mix665k`: `13,394 → 3,191.5 ms` | **5.427×** (8.5.1 bench)<br>**4.20×** (real data) | `32.9–35.1 GiB`<br>Real BF16 MFU **`47.39%`** | Official weights + `mix665k` 300 steps: Step-50 Val Loss `0.833629 vs 0.833666` (`PPL 2.3017 vs 2.3017`) |
| **[`Faster-NanoChat-Ascend`](./Faster-NanoChat-Ascend)** | **NanoChat D24 Pretraining** (`1.384B` / `729.8M` matmul, `GBS=1M`, 10 Ascend C kernels) | 8 × 910C | **Neon (10h Ascend C)**: **`7,448 → 3,422.4 ms`** (`306.4K tok/s`)<br>**GLM-5.4 (10h PyTorch)**: **`7,448 → 4,230.4 ms`** (`247.9K tok/s`) | **2.176×** (Neon)<br>**1.761×** (GLM-5.4) | Strict MFU **`44.60%`**<br>Model MFU **`48.64%`** (**`92.6%` Roofline**) | Real `ClimbMix-400B` 200-step paired **`2.171×`** (`11.52 vs 24.84 min`), Frozen Judge **N1 PASS** [`trace #09`](./traces/09_nanochat_60mfu_goal_trace.md) |
| **[`Faster-Qwen38-27B-RL-Ascend`](./Faster-Qwen38-27B-RL-Ascend)** | **Qwen3.8-27B TIS+GRPO Agentic RL** (vLLM Rollout + Megatron Actor) | 4–64 × 910C | **64-NPU Full 256K RL**: **`23,408 → 8,299 s`** (Rollout **`3.59×`**)<br>64-NPU 48K Slides RL: `3,421 → 1,685 s` (`2.03×`)<br>256K Actor GDN: `9,972 → 2,567 ms` (`3.88×`) | **2.82×** (64-NPU 256K RL)<br>**3.59×** (256K Rollout)<br>**2.03×** (48K Slides RL) | `0 MB` HBM drift (`44.3 GB` flat at 256K)<br>Lazy ACLGraph `0.06 GiB` | 64-NPU real Docker-sandbox 256K RL (7.80M tok): **`actor_train_vs_infer = 0.0`**, `same_ver_kl = 0.000375`, `pass@1 = 0.875` [`trace #12`](./traces/12_qwen38_27b_64npu_256k_rl_trace.md) |

---

## 2. Spotlight: [`Flash-QSA-Ascend`](./Flash-QSA-Ascend) — Hand-Written 64K Sparse Attention in Ascend C

**Why it matters:** At 64K context (`L = 65,536`), `Qwen3.8-Flash-Next`'s Query-Sparse Attention (QSA) compresses KV history into `16,384` 4-token blocks and selects only the **Top-512 blocks (`3.1%` of 64K)**. CANN `8.2.RC1`'s built-in sparse attention ops all reject QSA's geometry (`Hq=3, Hkv=1, D=256, block_size=4, topk=512`), and materializing a dense `[B, 1, 64K, 64K]` boolean mask takes **4.0 GB per call** and triggers **`AICORE_TIMEOUT (>40 GiB)`**.

**What we wrote (1,021 lines of pure Ascend C++ / CMake — no TileLang, no Triton, zero web search):**
1. **`sparse_attn_fwd` + `sparse_attn_splitk` + `splitk_reduce`**: Gathers *only* the `≤ 512` selected 4-token KV blocks + causal tail (`≤ 3` tokens) into the **192 KB Unified Buffer (UB)** (`TILE_BLK = 8` = 32 tokens, 32B-aligned `UbAlloc`). All `Hq = 3` GQA query heads share each K/V tile (**`3×` HBM read reuse**), interleaved `Mul/Axpy` + a single batched `HardEvent::V_S` eliminates all `PIPE_ALL` stalls, and **Split-K across all 48 AIV cores** drives 64K Decode `B=1` down to **`0.0396 ms`** (`cos_sim = 1.000000`).
2. **`indexer_relu_sum_mask`**: Single streaming AIV kernel fusing `BF16→FP32 + ReLU + 4-head sum + scale + causal mask` (**`7.5×–9.2×`** faster, removes `1.07 GB` FP32 intermediates).
3. **`expand_bool_mask` + AIV/Cube Pragmatism**: For memory-bound Decode (`S < 128`), runs our zero-mask AIV Split-K kernel (`5.05×–5.36×` at `B=16/32`); for compute-bound Prefill (`S ≥ 128`), tiles `S_sub = 1024` in UB (`≤ 64 MB` mask cap, `>26×` less HBM) and dispatches to 910C's 376 TFLOPS Cube FIA.
4. **Full-Model 64K Integration**: Added incremental compressed `block_keys` cache (`O(1)` decode update instead of recomputing 16,384 blocks), full 48-layer 64K `NPUGraph` decode capture, and GDN `chunk_size=256` (`1.86×` faster GDN prefill) → **`1.52×`** faster 8-NPU 64K Prefill and **`3.29×`** faster 8-NPU 64K Decode *on top of* our already `45×`-accelerated R4 engine.

![FlashQSA on Ascend 910C Microarchitecture](./docs/flashqsa_arch_ub_pipeline.svg)

![FlashQSA 64K Benchmarks](./docs/flashqsa_64k_benchmarks.svg)

👉 See **[`Flash-QSA-Ascend/README.md`](./Flash-QSA-Ascend/README.md)** for the full deep-dive, UB math, 3-tier verification details, and build/test commands.

---

## 3. Plain-English Breakdown: What We Changed in Every Project

### 🔹 [`Faster-Qwen38-Next-Flash-Ascend`](./Faster-Qwen38-Next-Flash-Ascend) (`45.32×` L4096 Prefill · `16.13×` B=1 Decode · `21,280 tok/s` on 32 NPUs)
- **Killed a 1,933× AiCPU cliff**: `bool.scatter_` in the QSA Indexer silently fell back to AiCPU (`2,513.7 ms/layer`!). Switching to `float32.scatter_` dropped it to **`1.30 ms`**.
- **Zero-sync EP=8 MoE**: Replaced per-expert Python loops (3,072 CPU-NPU syncs/step) with `argsort(fp32)` + `npu_grouped_matmul` + `npu_moe_gating_top_k_softmax` + `npu_swiglu`.
- **125× faster GDN block inverse**: Replaced a 63-step serial WY loop with an overflow-free 64×64 Schur-complement block inverse (`7e-7` accuracy).
- **Full 48-layer `NPUGraph` (with HCCL inside)**: Eliminated ~100 ms/step of Python/ACL launch overhead (`108 → 31.4 ms/tok` at `B=1`), then scaled linearly (`3.99×`) across 2 Pods = 32 NPUs (2.0 TB HBM).

### 🔹 [`Faster-3DGS-Ascend`](./Faster-3DGS-Ascend) (**`97.23×` per-iter · `104.24×` 1K-iter loop · `7.98×` less HBM · `30.53 dB` PSNR**)
- **Problem**: Vectorized `pytorch_npu` 3DGS took `430.15 ms/iter` (`1.30 GB` HBM) due to ~140 small kernels + AiCPU `int64 ArgSort` / `repeat_interleave` fallbacks.
- **What we changed (Rounds 1–13)**: Built a full native Ascend C pipeline — fused UB ring-buffer FP32 SSIM (`fwd+bwd`, `2.05e-8` error vs CPU FP32), single-launch 6-tensor `FusedGaussianAdam`, zero-sync 3-pass device counting sort, direct CHW rasterizer with MTE3 `SetAtomicAdd<float>()`, zero-alloc `host_stub.cpp`, 2D strided `DataCopyPad` (3 DMA cmds/tile vs 48), double-buffered `gBatch0/1`, snake 48-core load balancing, 256→64 folding + single `WholeReduceSum(64, 9)`, and exact algebraic `accumDot` backward identity.
- **Result**: `430.15 → 4.426 ms/iter` on CANN 8.2.RC1 (`4.424 ms` = **`97.23×`** on CANN 8.5.1), 1,000-iter from-scratch training loop dropped from **`738 s → 7.08 s`** (**`104.24×`**, wall `32.45 s` on 8.5.1), 3,500-iter converged to **`30.53 dB` PSNR / `0.9702` SSIM** in **`57.27 s`** (`cos_sim ≥ 0.9999998`).

### 🔹 [`Faster-LLaVA-Ascend`](./Faster-LLaVA-Ascend) (`5.306×` bench · `4.20×` real `mix665k` · **`47.39%` real BF16 MFU**)
- **Problem**: HF's 4D attention mask silently disabled NPU FlashAttention (`25×` slower math fallback), variable-length padding wasted 33–50% FLOPs, and FSDP ran `ReduceScatter` on every micro-batch with severe cross-rank straggler stalls.
- **What we changed**: Packed sequences into flat `TND` varlen `npu_fusion_attention`, fused RMSNorm/RoPE/SwiGLU, fixed FSDP `no_sync` + cross-rank token balancing, and computed `lm_head` only on supervised tokens.
- **Result**: Official `vicuna-7b-v1.5` + `CLIP-L/336` + `mix665k` 300-step training hit **`47.39%` BF16 MFU** with Step-50 Val PPL **`2.3017 vs 2.3017`** (identical to 4 decimals).

### 🔹 [`Faster-NanoChat-Ascend`](./Faster-NanoChat-Ascend) (`1.623×` Neon · **`1.699×` GLM-5.4** · `38.01%` exact BF16 MFU)
- **What we changed**: Replaced 10-kernel fp32 RMSNorm with `npu_rms_norm`, replaced slow bf16 `Pow` (`relu²`) with bitwise `r*r` / `g*(2r)`, switched to native `BSND` sliding-window FA (`sparse_mode=4`), fused RoPE & cross-entropy, and (in GLM-5.4's `1.699×` run) added forward-only `torchair`-compiled AdamW, `(out,in)` wgrad layout removing `Transpose`, 4-chunk `lm_head` (`-7.63 GB` HBM), and Python-scalar `_ResidualMix`.
- **Result**: Verified on real `ClimbMix-400B` (500 steps = `524M` tokens, 200-step paired `ΔVal Loss = -0.00045`).

### 🔹 [`Faster-Qwen38-27B-RL-Ascend`](./Faster-Qwen38-27B-RL-Ascend) (**`2.03×` 64-NPU End-to-End RL · `6.98×` vLLM Rollout · `3.88×` N0-Exact 256K GDN**)
- **What we changed**: Enabled vLLM Lazy `ACLGraph` decode (with `untyped_storage().resize_(0)` fixing CANN 8.2 colocated `NPUGraph` offload leaks from `+18.7 GiB/cycle → 0`) + exact `solve_tril` + `M=64 NPUGraph` GDN; in Megatron Actor GDN, eliminated `fla`'s `48.1%` backward `fwd_h` recomputation with `is_grad_enabled()`-guarded caching.
- **Result**: Full **64-NPU (4 Pods) real Docker-sandbox Slides Agentic RL** (Steps 0–3 mean) dropped from **`3,421.3 s → 1,685.0 s/step` (`2.03×`)** — Multi-Turn Rollout `2.28×`, Weight Sync `1.85×`, Megatron Actor Train `1.46×`, Peak HBM `-9.55 GiB` (`35.39 GiB` flat), **`actor_train_vs_infer = 0.0`** bitwise exact, and `TIS KL = 0.000451` (matching baseline `0.000440`). On CANN 8.5.1, 256K Actor GDN further accelerated to **`2,567.1 ms` (`3.88×`, N0 bitwise exact)**.

---

## 4. How We Evaluate (RSI-Infra-Bench Frozen-Judge Protocol) & Open-Sourced Traces

![RBA-Ascend Evaluation Protocol](./docs/evaluation_protocol.svg)

Every speedup in this repository is governed by a strict **RSI-Infra-Bench / RBA frozen-judge protocol**:
- **Immutable Reference & Judge**: Agents may *only* edit `candidate/` (or build new Ascend C extensions in `ascendc_ext/`). `targets/reference/` and `bench/` are strictly frozen and audited.
- **Strict Precision Floor**: `allow_hf32=False`, strict BF16 compute + FP32 master/optimizer/softmax state for LLM/VLM/RL, full FP32 for 3DGS — **zero FP8/INT8 downgrade**.
- **3-Tier Anti-Cheat Verification**: (1) Kernel-level FP32 Golden Reference (`cos_sim = 1.000000`), (2) Frozen Judge `N0`/`N1` check, and (3) End-to-End Real Weights & Real Data Parity (`ClimbMix-400B` Val Loss, Official `Vicuna-7B + mix665k` Val PPL, 33,020-token RL Token-Forcing Logprob Parity, 64K Needle-in-a-Haystack recall, and COLMAP from-scratch 3DGS PSNR/SSIM).
- **Honest MFU Accounting**: Lookup-only embeddings (`wte`, `value_embeds`, PLE N-gram tables) are excluded via `num_matmul_params()` and measured against Ascend 910C's `376 TFLOPS/die` BF16 Cube peak.
- **Full Round-by-Round Traces Open-Sourced**: Browse **[`traces/`](./traces/README.md)** for complete sanitized engineering logs (including rejected dead ends) across all 7 runs.

---

## 5. Agentic Head-to-Head (`Neon` vs `GLM-5.4`, 10h `/goal` Campaigns) & Reusable Skill Package

| Track | Agent | Budget / Approach | Final Metric | Speedup | Hardware Utilization | Parity |
|---|---|---|---|---:|---|---|
| **NanoChat D24** (`7,448 ms` base, 8×910C) | **Neon** | **10h `/goal` + 10 Custom Ascend C Kernels** | **`3,422.4 ms`** (`306.4K tok/s`) | **`2.176×`** | **`44.60%` Strict MFU** (`48.64%` Model = **`92.6%` Roofline**) | **N1 PASS** + ClimbMix `2.171×` |
| **NanoChat D24** (`7,448 ms` base, 8×910C) | **GLM-5.4** | **10h `/goal` (Pure PyTorch / `torchair`)** | **`4,230.4 ms`** (`247.9K tok/s`) | **`1.761×`** | **`36.08%` Strict MFU** (`38.15 GB` HBM) | **N1 PASS** |
| **LLaVA-1.5-7B** (`18,770 ms` base, 8×910C) | **Neon** | RBA Campaign | **`3,537.5 ms`** (`3,458.8` on 8.5.1) | **`5.306×`** (`5.427×`) | **`47.39%` Real BF16 MFU** (`35.06 GiB`) | **N1 PASS** |
| **LLaVA-1.5-7B** (`18,770 ms` base, 8×910C) | GLM-5.4 *(R3a)* | RBA Campaign | `4,284.0 ms` | `4.381×` | `35.7%–39.0%` (`44.78 GiB`) | N1 PASS |
| **Faster-3DGS Full-Scale** (`1297×840`, 1×910C) | **Neon** | **10h `/goal` (R14–R24b Ascend C, 30K)** | **`28.10 ms/iter`** · 30K **`1h 43m`** | **`203.46×`** | Vector-Pipe Compute-Bound (`40–60 FLOPs/B`) | **Test PSNR `27.512 dB` / SSIM `0.8685`** |
| **Faster-3DGS** (1×910C) | GLM-5.4 | 10h `/goal` (Ascend C staged) | Staged 13 kernels (`1,274 GB/s` STREAM) | — | Hardware verification blocked by node outage | `STAGED, NOT VERIFIED` [`trace #13`](./traces/13_glm54_10h_head_to_head_trace.md) |
| **FlashQSA 64K** (8×910C) | **Neon** | Ascend C + FlashQSA-Cube | `0.0394 ms` `B=1` / `16.54 ms` 176B `bs=8` | **`3.41×` / `5.36×`** | `indexer` **`1,347 GB/s` (`84.2%`)** · Decode **`28.1%` STREAM** | **100% (136/136) Greedy + 64K Needle** |
| **FlashQSA 64K** (8×910C) | GLM-5.4 | 10h `/goal` (Ascend C built) | Built `.so` + offline `tpu_analysis.py` | — | Blocked by bridge ptr bug (fixed offline) + outage | `NOT VERIFIED ON SILICON` [`trace #13`](./traces/13_glm54_10h_head_to_head_trace.md) |

> **Key Architectural Takeaway (NanoChat 10h Head-to-Head):** On pure PyTorch/`torchair`, GLM-5.4 systematically exhausted every bitwise-safe fusion and hit `4,230.4 ms` (`36.08%` MFU), concluding ~36–37% is the framework ceiling. By authoring **10 double-buffered `TQue<2>` Ascend C kernels** (`fused_softcap_ce_fwd_bwd`, `fused_relu2_h_only`, `fused_qkv_rope_norm`, `fused_embedding_bwd_accum`, `fused_resmix_rmsnorm_bwd_accum`), Neon broke through that ceiling by **`-808 ms` (`+8.52 pp` MFU)** to **`3,422.4 ms` (`44.60%` Strict MFU / `92.6%` of 910C physical roofline)**.

All hard-won Ascend 910C lessons are packaged as a lean, **progressive-disclosure skill** ready to drop into any coding agent:
👉 **[`skills/ascend-opt/SKILL.md`](./skills/ascend-opt/SKILL.md)** (`SKILL.md` router + 6 surgical reference cards in `skills/ascend-opt/references/`).

---

## 6. CANN `8.5.1` Forward-Compatibility & Full-Track Re-Benchmark

We verified all 6 tracks user-space on **CANN `8.5.1`** (`toolkit` + `A3-ops` + `nnal`) **without upgrading the host NPU driver (`25.2.t5`) or existing `torch 2.6.0 / torch_npu 2.6.0`**, confirming via `/proc/self/maps` that `libascendcl.so`, `libopapi.so`, `libhccl.so`, and `libatb.so` loaded exclusively from CANN `8.5.1` (`0` fallback libs), and cleanly recompiling both custom Ascend C `.so` extensions (`libgs3d_cann_ops.so` and `libflashqsa_cann.so`) with CANN `8.5.1` `bisheng`/`ccec`:

| Track | Hardware | CANN `8.2.RC1` | **CANN `8.5.1`** | Delta (`8.5.1` vs `8.2.RC1`) | Parity |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Track 1 — NanoChat D24** | 8×910C (BF16) | `4,588.19 ms` (`1.623×`) | **`4,642.16 ms`** (`1.626×` vs 8.5.1 base `7,549.6 ms`, `35.89%` MFU) | `-1.16%` | **PASS (N1)** |
| **Track 2 — Faster-LLaVA 1.5-7B** | 8×910C (BF16) | `3,537.5 ms` (`5.306×`) | **`3,458.84 ms`** (`37.01 samples/s`, **`5.427×`** vs 8.2 base) | **`+2.27%` faster** (base `+6.75%`) | **PASS (N1)** |
| **Track 3 — Qwen3.8-27B 256K GDN** | 1×910C (TP=4 shard) | `2,646.5 ms` (`3.77×`) | **`2,567.10 ms`** (**`3.88×`** vs base, `19.87 GiB` HBM) | **`+3.09%` faster** | **PASS (N0 Bitwise `0.0`)** |
| **Track 4 — Faster-3DGS R13** | 1×910C (FP32 Ascend C) | `4.426 ms` (`97.20×`), 1K wall `37.85 s` | **`4.424 ms`** (**`97.23×`**), 1K loop `7.16 s`, wall **`32.45 s`** | `+0.04%` step / **`+14.3%` wall** | **PASS (FP32 `cos≥0.9999999`)** |
| **Track 5B — Qwen3.8-Flash-Next (176.7B)** | 8×910C (BF16) | `L=4096`: `5,333.6 tok/s`<br>`B=1/32`: `31.82 / 553.4 tok/s` | `L=4096`: **`6,151.0 tok/s`**<br>`B=1/32`: `28.10 / 504.4 tok/s` | Prefill **`+15.3%` faster**<br>Decode `-11.7% / -8.9%` | Coherent (`cos=0.993/0.986`, minor 48L BF16 drift) |
| **Track 5C — Flash-QSA 64K Ascend C** | 1× & 8×910C | 8-NPU 64K Prefill `10.35 s`<br>8-NPU 64K Decode `40.02 ms` | 8-NPU 64K Prefill **`9.743 s`** (`6,726.5 tok/s`)<br>8-NPU 64K Decode **`39.62 ms`** (`25.24 tok/s`) | 64K Prefill **`+6.25%` faster**<br>64K Decode **`+1.01%` faster** | **PASS (8/8 FP32 + 3/3 Greedy + 64K Needle)** |

> **CANN `8.5.1` Engineering Notes:** BF16 `4096³` GEMM peak jumped `+8.8%` (`295 → 320.9 TFLOPS`), `npu_apply_rotary_pos_emb(D=64)` is now natively supported, and `bisheng` + `ASCConfig.cmake` are bundled. Two minor CMake fixes are needed when recompiling Ascend C extensions under `8.5.1`: (1) pass `-DCMAKE_BUILD_TYPE=Release` explicitly for `merge_mix_obj.sh`, and (2) strip CANN `8.5.1`'s `path string is NULL` stdout line when capturing `torch.utils.cmake_prefix_path`.
