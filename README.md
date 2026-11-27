# CUDA is No Longer the Moat

> **One-line takeaway:** On **Huawei Ascend 910C-64G** (CANN `8.2.RC1`, PyTorch `2.6.0` + `torch_npu`), autonomous engineering agents (using our progressive-disclosure [`skills/ascend-opt/`](./skills/ascend-opt/SKILL.md) playbook) wrote **native Ascend C++ kernels from scratch**, eliminated silent AiCPU fallbacks, captured full 48-layer `NPUGraph`s with HCCL inside, and delivered **`1.7×` to `45.3×` verified speedups** across LLM pretraining, VLM SFT, 256K RL, 3D Gaussian Splatting, and 176.7B 64K sparse attention — all under a **strict BF16 / FP32 precision floor** (zero FP8/INT8 downgrade) and verified on **real pretrained weights & real datasets**.

---

## 1. At-a-Glance Results & Speedup Charts (Ascend 910C-64G, `376 TFLOPS/die` BF16 Peak)

![Ascend 910C Speedup Overview](./docs/speedup_overview_bar.svg)

![Round-by-Round Optimization Trajectories](./docs/round_progression_curves.svg)

| Project | What It Runs | Hardware | Before → After | Speedup | Memory / Exact MFU | Real-World Verification |
|---|---|---|---|---:|---|---|
| ⭐ **[`Flash-QSA-Ascend`](./Flash-QSA-Ascend)** | **Hand-written Ascend C 64K Sparse Attention** (`libflashqsa_cann.so`) | 1–8 × 910C (`L=65,536`) | Full 64K: `TIMEOUT (>40 GiB) → 217 ms`<br>Decode `B=16/32`: `6.41/12.52 → 1.27/2.33 ms`<br>Decode `B=1` kernel: **`0.0396 ms`** | **5.05×–5.36×** (Decode)<br>**Unblocked** (64K Full) | **`>40 → 1.52 GiB`**<br>(**>26× less HBM**) | 8/8 golden FP32 parity tests **`cos_sim = 1.000000`**, `rel_L2 ≤ 8.9e-5` |
| **[`Faster-Qwen38-Next-Flash-Ascend`](./Faster-Qwen38-Next-Flash-Ascend)** | **Real 176.7B / 6.03B Active MoE + GDN + QSA** (131 shards, 360 GB) | 8–32 × 910C (2 TB HBM) | 8-NPU `L=4096`: `117.7 → 5,334 tok/s`<br>8-NPU `B=1`: `1.97 → 31.82 tok/s`<br>32-NPU `L=4096`: **`21,280 tok/s`**<br>8-NPU 64K Prefill / Decode (over R4): `6,331` / `24.99 tok/s` | **45.32×** (`L=4096`)<br>**16.13×** (`B=1`)<br>**+1.52× / +3.29×** at 64K | `45.3–50.5 / 64 GiB`<br>32-NPU scaling `3.99×` | Real 360 GB weights: 64K Needle-in-a-Haystack (`L=65,493`) **exact recall**, `all_greedy_exact=True` |
| **[`Faster-3DGS-Ascend`](./Faster-3DGS-Ascend)** | **3D Gaussian Splatting** (`CUDA → Ascend C`, 5 kernels, FP32) | 1 × 910C | Per-iter: `430.15 → 13.44 ms` (Fwd `74.1×`)<br>1K-iter training loop: `738 s → 23 s` | **32.01×** (iter)<br>**32.09×** (train) | `1,300 → 183.6 MB`<br>(**7.08× less HBM**) | From-scratch `train.py` (COLMAP 56 views): 1K PSNR `26.15 vs 26.08 dB`; 3.5K **`30.51 dB`** / SSIM `0.9693` in `135 s` |
| **[`Faster-LLaVA-Ascend`](./Faster-LLaVA-Ascend)** | **LLaVA-1.5-7B Stage-2 SFT** (`Vicuna-7B` + `CLIP-L/336`, `GBS=128`) | 8 × 910C | Bench: `18,770 → 3,537.5 ms`<br>Real `mix665k`: `13,394 → 3,191.5 ms` | **5.306×** (bench)<br>**4.20×** (real data) | `32.9 GiB`<br>Real BF16 MFU **`47.39%`** | Official weights + `mix665k` 300 steps: Step-50 Val Loss `0.833629 vs 0.833666` (`PPL 2.3017 vs 2.3017`) |
| **[`Faster-NanoChat-Ascend`](./Faster-NanoChat-Ascend)** | **NanoChat D24 Pretraining** (`1.384B` / `729.8M` matmul, `GBS=1M`) | 8 × 910C | Neon: `7,448 → 4,588 ms` (`228.5K tok/s`)<br>GLM-5.4: **`7,448 → 4,383 ms`** (`239.2K tok/s`) | **1.623×** (Neon)<br>**1.699×** (GLM-5.4) | `38.6–40.4 GB`<br>Exact MFU **`36.3%–38.0%`** | Real `ClimbMix-400B` 500 steps (`524M` tok): 200-step paired `ΔVal Loss = -0.00045`, loss `10.40 → 2.91` |
| **[`Faster-Qwen38-27B-RL-Ascend`](./Faster-Qwen38-27B-RL-Ascend)** | **Qwen3.8-27B 256K TIS+GRPO RL** (vLLM Rollout + Megatron Actor) | 4–128 × 910C | vLLM TP4 `bs8` wall: `167.7 → 24.0 s`<br>Megatron 256K GDN: `9,972 → 2,647 ms` | **6.98×** (rollout wall)<br>**3.77×** (Actor GDN)<br>**4.10×** (TP2 cluster) | Actor GDN `-4.39 GiB` | 33,020-token Token-Forcing: ACLGraph `0.000000` bitwise exact; Actor GDN **`N0` bitwise exact**; KL `50×` lower than unmodified `b=8192` |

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

### 🔹 [`Faster-3DGS-Ascend`](./Faster-3DGS-Ascend) (`32.01×` per-iter · `74.1×` Forward · `7.08×` less HBM · `30.51 dB` PSNR)
- **Problem**: Vectorized `pytorch_npu` 3DGS took `430 ms/iter` (`1.30 GB` HBM) due to ~140 small kernels + AiCPU `int64 ArgSort` / `repeat_interleave` fallbacks.
- **What we changed**: Wrote **5 native Ascend C kernels** (`gs3d_preprocess_fwd/bwd`, `gs3d_bin_expand`, `gs3d_rasterize_fwd/bwd`) keeping each 16×16 tile (256 pixels) resident in 192 KB UB, eliminating 8/9 `PIPE_ALL` barriers with a single batched `HardEvent::V_S`, and sorting on AI Core FP32.
- **Result**: `430.15 → 13.44 ms/iter`, 1,000-iter from-scratch training loop dropped from **`738 s → 23 s`** (`32.09×`), 3,500-iter converged to **`30.51 dB` PSNR / `0.9693` SSIM** in `135 s`.

### 🔹 [`Faster-LLaVA-Ascend`](./Faster-LLaVA-Ascend) (`5.306×` bench · `4.20×` real `mix665k` · **`47.39%` real BF16 MFU**)
- **Problem**: HF's 4D attention mask silently disabled NPU FlashAttention (`25×` slower math fallback), variable-length padding wasted 33–50% FLOPs, and FSDP ran `ReduceScatter` on every micro-batch with severe cross-rank straggler stalls.
- **What we changed**: Packed sequences into flat `TND` varlen `npu_fusion_attention`, fused RMSNorm/RoPE/SwiGLU, fixed FSDP `no_sync` + cross-rank token balancing, and computed `lm_head` only on supervised tokens.
- **Result**: Official `vicuna-7b-v1.5` + `CLIP-L/336` + `mix665k` 300-step training hit **`47.39%` BF16 MFU** with Step-50 Val PPL **`2.3017 vs 2.3017`** (identical to 4 decimals).

### 🔹 [`Faster-NanoChat-Ascend`](./Faster-NanoChat-Ascend) (`1.623×` Neon · **`1.699×` GLM-5.4** · `38.01%` exact BF16 MFU)
- **What we changed**: Replaced 10-kernel fp32 RMSNorm with `npu_rms_norm`, replaced slow bf16 `Pow` (`relu²`) with bitwise `r*r` / `g*(2r)`, switched to native `BSND` sliding-window FA (`sparse_mode=4`), fused RoPE & cross-entropy, and (in GLM-5.4's `1.699×` run) added forward-only `torchair`-compiled AdamW, `(out,in)` wgrad layout removing `Transpose`, 4-chunk `lm_head` (`-7.63 GB` HBM), and Python-scalar `_ResidualMix`.
- **Result**: Verified on real `ClimbMix-400B` (500 steps = `524M` tokens, 200-step paired `ΔVal Loss = -0.00045`).

### 🔹 [`Faster-Qwen38-27B-RL-Ascend`](./Faster-Qwen38-27B-RL-Ascend) (`6.98×` Rollout Wall · `3.77×` N0-Exact Actor GDN)
- **What we changed**: Enabled vLLM `ACLGraph` decode + exact `solve_tril` + `M=64 NPUGraph` GDN + `DP=64×TP=2` option; in Megatron Actor GDN, caught `fla` recomputing the entire `fwd_h` recurrence in backward (`48.1%` of runtime!) and cached `(h, v_new, w)`.
- **Result**: Megatron 256K GDN sped up **`3.77×`** (`-4.39 GiB` HBM) with **`0.0` bitwise error**; mandatory 33,020-token Token-Forcing parity proved `ACLGraph` is **`0.000000` bitwise exact** and final optimized KL (`0.19`) is **`50×` lower** than unmodified `REF (b=8192)`.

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

## 5. Agentic Head-to-Head (`GLM-5.4` vs `Neon`) & Reusable Skill Package

| Track | Agent | Final Step Time | Speedup | Exact BF16 MFU | Peak HBM | Parity |
|---|---|---:|---:|---:|---:|---|
| **NanoChat D24** (`7,448 ms` base) | Neon | `4,588.2 ms` | `1.623×` | `36.31%` | `40.38 GB` | N1 PASS |
| **NanoChat D24** (`7,448 ms` base) | **GLM-5.4** | **`4,383.1 ms`** | **`1.699×`** | **`38.01%`** | **`38.56 GB`** | **N1 PASS** |
| **LLaVA-1.5-7B** (`18,770 ms` base) | **Neon** | **`3,537.5 ms`** | **`5.306×`** | **`43.2%–47.2%`** | **`35.06 GiB`** | **N1 PASS** |
| **LLaVA-1.5-7B** (`18,770 ms` base) | GLM-5.4 *(R3a)* | `4,284.0 ms` | `4.381×` | `35.7%–39.0%` | `44.78 GiB` | N1 PASS |

All hard-won Ascend 910C lessons are packaged as a lean, **progressive-disclosure skill** ready to drop into any coding agent:
👉 **[`skills/ascend-opt/SKILL.md`](./skills/ascend-opt/SKILL.md)** (`SKILL.md` router + 6 surgical reference cards in `skills/ascend-opt/references/`).
