# CUDA is No Longer the Moat

**Autonomous Full-Stack Performance Engineering on Huawei Ascend 910C — Across Pretraining, Multimodal SFT, 256K RL, 3D Gaussian Splatting (Ascend C), and 176.7B 64K Sparse Attention (`Flash-QSA-Ascend`).**

> **Hardware & Precision Floor**: All experiments ran on **Ascend 910C-64G** (`Ascend910_9382`, 64 GiB HBM / 61.28 GiB usable, **376 TFLOPS/die** BF16 peak, 48 AIV cores, 192 KB UB/core, CANN `8.2.RC1`, PyTorch `2.6.0` + `torch_npu 2.6.0`). Every LLM/VLM/RL track kept a strict **BF16 precision floor** (`allow_hf32=False`, FP32 master/optimizer state for training, zero FP8/INT8 downgrade); 3DGS ran in full **FP32**.

---

## Executive Benchmark Summary

| Sub-Project | Workload | Scale | Baseline → Optimized | Speedup | HBM / Exact BF16 MFU | End-to-End Real Verification |
|---|---|---|---|---:|---|---|
| **[`Flash-QSA-Ascend`](./Flash-QSA-Ascend)** | Custom Ascend C 64K Sparse Attention (`Hq=3, Hkv=1, D=256`) | 1–8 × 910C (`L=65,536`) | Single-layer 64K Full: `TIMEOUT (>40 GiB) → 217 ms`<br>64K Decode `B=16/32`: `6.41/12.52 → 1.27/2.33 ms`<br>64K Decode `B=1` kernel: **`0.0396 ms`** | **5.05×–5.36×** (Decode)<br>**Unblocked** (64K Full) | Single-layer HBM **`>40 → 1.52 GiB` (>26×↓)** | 8/8 golden FP32 parity cases **`cos_sim = 1.000000`**, `rel_L2 ≤ 8.9e-5` |
| **[`Faster-Qwen38-Next-Flash-Ascend`](./Faster-Qwen38-Next-Flash-Ascend)** | Real `Qwen3.8-Flash-Next` (`qwen4_exp`, 176.7B / 6.033B Active) | 8–32 × 910C (2.0 TB HBM) | 8-NPU `L=4096`: `117.7 → 5,334 tok/s`<br>8-NPU `B=1`: `1.97 → 31.82 tok/s`<br>32-NPU `L=4096`: **`21,280 tok/s`**<br>8-NPU 64K Prefill / Decode `B=1` (over R4): `6,331 tok/s` / `24.99 tok/s` | **45.32×** (`L=4096`)<br>**16.13×** (`B=1`)<br>**+1.52× / +3.29×** at 64K | `45.3–50.5 / 64 GiB`<br>32-NPU linear scaling `3.99×` | Real 131-shard (360 GB) checkpoint: `needle_64k` (`L=65,493`) **exact recall**, `all_greedy_exact=True` |
| **[`Faster-3DGS-Ascend`](./Faster-3DGS-Ascend)** | 3D Gaussian Splatting (`CUDA → CANN / Ascend C`) | 1 × 910C (FP32) | Iter: `430.15 → 13.44 ms` (Fwd `74.1×`)<br>1K-iter loop: `738 s → 23 s` | **32.01×** (iter)<br>**32.09×** (train loop) | `1,300 → 183.6 MB`<br>(**7.08×↓**) | COLMAP 56-view from-scratch `train.py`: 1K paired PSNR `26.15 vs 26.08 dB`; 3.5K **`30.51 dB` / SSIM `0.9693`** in `135 s` |
| **[`Faster-LLaVA-Ascend`](./Faster-LLaVA-Ascend)** | `LLaVA-1.5-7B` Stage-2 Full Fine-Tuning (`GBS=128`) | 8 × 910C | Bench: `18,770 → 3,537.5 ms`<br>Real `mix665k`: `13,394 → 3,191.5 ms` | **5.306×** (bench)<br>**4.20×** (real data) | `32.9 GiB`<br>Real-data MFU **`47.39%`** | Official `vicuna-7b-v1.5` + `CLIP-L/336` + `mix665k` 300-step: Step-50 Val Loss `0.833629 vs 0.833666` (`PPL 2.3017 vs 2.3017`) |
| **[`Faster-NanoChat-Ascend`](./Faster-NanoChat-Ascend)** | `NanoChat D24` Pretraining (`1.384B` / `729.8M` matmul, `GBS=1M`) | 8 × 910C | Neon: `7,448 → 4,588 ms` (`228.5K tok/s`)<br>GLM-5.4: **`7,448 → 4,383 ms`** (`239.2K tok/s`) | **1.623×** (Neon)<br>**1.699×** (GLM-5.4) | `38.6–40.4 GB`<br>Exact MFU **`36.3%–38.0%`** | Real `ClimbMix-400B` 500-step (`524.3M` tok): 200-step paired `ΔVal Loss = -0.00045`, converges `10.40 → 2.91` |
| **[`Faster-Qwen38-27B-RL-Ascend`](./Faster-Qwen38-27B-RL-Ascend)** | `Qwen3.8-27B` 256K TIS+GRPO RL (vLLM + Megatron) | 4–128 × 910C | vLLM TP4 `bs8` wall: `167.7 → 24.0 s`<br>Megatron 256K GDN: `9,972 → 2,647 ms` | **6.98×** (rollout wall)<br>**3.77×** (Actor GDN)<br>**4.10×** (TP2 cluster) | Actor GDN `-4.39 GiB` | 33,020-token Token-Forcing parity: ACLGraph `0.000000` bitwise exact; Actor GDN **`N0` bitwise exact**; KL `50×` lower than unmodified `b=8192` |

---

## Architecture & Benchmark Figures

![FlashQSA on Ascend 910C Microarchitecture](./docs/flashqsa_arch_ub_pipeline.svg)

![FlashQSA 64K Benchmarks](./docs/flashqsa_64k_benchmarks.svg)

---

## Agentic Optimization Head-to-Head: `GLM-5.4` (Claude Code) vs `Neon`

Under identical 8 × Ascend 910C hardware, identical frozen `bench.py` judges, strict workspace isolation, and identical BF16 precision floors:

| Track | Agent | Final Step Time | Speedup | Throughput | Exact BF16 MFU | Peak HBM | Parity |
|---|---|---:|---:|---:|---:|---:|---|
| **NanoChat D24** (`7,448 ms` base) | Neon | `4,588.2 ms` | `1.623×` | `228,538 tok/s` | `36.31%` | `40.38 GB` | N1 PASS |
| **NanoChat D24** (`7,448 ms` base) | **GLM-5.4** | **`4,383.1 ms`** | **`1.699×`** | **`239,231 tok/s`** | **`38.01%`** | **`38.56 GB`** | **N1 PASS** |
| **LLaVA-1.5-7B** (`18,770 ms` base) | **Neon** | **`3,537.5 ms`** | **`5.306×`** | **`36.18 samples/s`** | **`43.2%–47.2%`** | **`35.06 GiB`** | **N1 PASS** |
| **LLaVA-1.5-7B** (`18,770 ms` base) | GLM-5.4 *(stopped at R3a)* | `4,284.0 ms` | `4.381×` | `29.88 samples/s` | `35.7%–39.0%` | `44.78 GiB` | N1 PASS |

---

## Distilled Ascend 910C Engineering Playbook (Progressive-Disclosure Skill Package)

See **[`skills/ascend-opt/SKILL.md`](./skills/ascend-opt/SKILL.md)** for the full progressive-disclosure Ascend 910C skill package (`SKILL.md` router + 6 surgical reference cards under `skills/ascend-opt/references/`), ready to drop directly into ResearchBoost-Agent / Claude Code / Antigravity:

1. **Zero-Friction CANN `8.2.RC1` Ascend C Build Chain**: Use `include(compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)` + `ascendc_library()` + `TORCH_LIBRARY(..., PrivateUse1)` — avoids missing `bishengcc`/`ASCConfig.cmake` traps.
2. **192 KB UB Layout + Zero-`PIPE_ALL` Synchronization**: 32B-aligned `UbAlloc`, GQA multi-head K/V reuse (`3×` HBM savings), interleaved `Mul/Axpy`, and single batched `HardEvent::V_S` replacing `PipeBarrier<PIPE_ALL>()`.
3. **48-Core Split-K FlashDecoding & AIV/Cube Pragmatism**: Split-K across all 48 AIV cores for memory-bound decode (`0.0396 ms` at 64K `B=1`); respect 376 TFLOPS Cube for compute-bound large-`S` prefill.
4. **Eliminate Silent AiCPU Fallbacks**: Replace `bool.scatter_` → `float32.scatter_` (`1,933×` on QSA Indexer) and `int64 ArgSort` / `repeat_interleave` → AI Core FP32 sort + custom `bin_expand`.
5. **Full-Model `NPUGraph / ACLGraph` (with HCCL Inside Graph) + Zero-Recompute Caching**: Static `pos_buf`/`blk_buf` + `index_copy_` for 48-layer graph capture; cache `(h, v_new, w)` to eliminate `fla` GDN's 48% backward recompute (`3.77×`, N0 bitwise exact).
6. **TND Varlen FlashAttention + Selective Checkpointing + Straggler Balancing**: Bypass HF 4D masks that silently disable NPU FA; balance tokens across ranks to remove FSDP straggler stalls (`47.39%` real BF16 MFU on LLaVA-1.5-7B).
7. **CANN `8.2.RC1` / `torch_npu` Pitfall Map**: MC2 `MatmulAllReduce` unsupported on `ascend910_93` (`EZ1001`); `torchair` works bitwise for forward-only graphs (AdamW) but corrupts fwd+bwd; `_foreach_copy_` does not bump `Tensor._version`; 0-d fp32 × bf16 emits dual `Mul+Cast` (use cached Python scalars); use Schur-complement 64×64 block inverse for GDN instead of unstable nilpotent doubling.
8. **Honest MFU & Anti-Cheat Verification**: Always exclude lookup-only embeddings (`num_matmul_params()`) against `376 TFLOPS/die`, verify RL with Token-Forcing Logprob Parity, verify 64K with Needle-in-a-Haystack, and verify training with real held-out Val Loss / PSNR.
