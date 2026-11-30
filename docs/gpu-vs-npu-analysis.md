# H200 vs. Ascend 910C: MFU, MBU, Empirical Ceilings & Trace Analysis

Detailed cross-hardware comparison backing [README.md](../README.md). All Ascend 910C metrics are on **CANN 8.5.1** under a strict BF16/FP32 floor (zero FP8/INT8 downgrade).

## 1. Empirical Single-Chip Ceilings

Measured on **1×H200** (143 GB, 700 W TDP, Torch 2.9.1 + CUDA 12.8) and **1×Ascend 910C** (64 GB die, `Ascend910_9382`, CANN 8.5.1):

| Microbenchmark | H200 Measured (% of Spec) | Ascend 910C Die Measured (% of Spec) | Empirical Ratio |
|---|---:|---:|---:|
| **BF16 Dense GEMM (`4096³ / 8192³`)** | **`730.6 / 680.3 TF/s`** (`73.8% / 68.8%` of `989.5`) | **`319.2 / 294.8 TF/s`** (`84.9% / 78.4%` of `376`) | **`2.3×`** |
| **BF16 GEMM (Real LLM/VLM Shapes)** | `615.1 – 677.4 TF/s` (`62.2%–68.5%`) | `~283 TF/s` avg (`321 TF/s` fwd peak) | **`~2.3×`** |
| **HBM STREAM Copy / Triad** | **`4,292 / 4,371 GB/s`** (`89.4% / 91.1%` of `4,800`) | **`1,269.5 / 1,194.1 GB/s`** (`79.3% / 74.6%` of `1,600`) | **`3.4×–3.7×`** |
| **BF16 Ridge Point** | `206` spec · `~158` empirical FLOP/B | `235` spec · **`242–252`** empirical FLOP/B | 910C is more BW-sensitive |
| **FP32 Vector Peak (Non-TC)** | **`51.1 TF/s`** GEMM / `45.2` FMA (of `67.0`) | **`11.06 TF/s`** (48 AIV cores, Ridge `8.71`) | **`6.06×`** (spec) |

## 2. Same-Task Comparison (Gemini 4 Neon, 10h)

| Task | Metric | H200 (GPU · Neon 10h) | Ascend 910C (NPU · Neon 10h) | Empirical Ceiling Takeaway |
|---|---|---|---|---|
| **NanoChat D24** (Strict BF16) | MFU (Strict / Unified) | 2×H200 · `1.172×` (`1.2248 → 1.0448 s`)<br>Strict `47.36% → 55.52%`<br>Unified `50.19% → 58.84%` | 8×910C · `2.176×` (`7,448 → 3,422 ms`)<br>Strict `20.49% → 44.60%`<br>Unified `21.72% → 47.27%` | **GPU `93.7%` vs. NPU `92.6%` SOL%** — virtually tied. |
| **LLaVA-1.5-7B** (BF16 SFT) | MFU | 2×H200 · `3.12×` (`20.2% → 63.0%`) | 8×910C 10h: Neon `6.46×` (`8.7% → 56.52%`) · GLM-5.4 `5.99×` (`51.90%`) | **GPU `~95%` vs. NPU `~91%` SOL%** (8-card ZeRO-2 / FSDP; GLM-5.4 `+Skill` reaches `59.25%`). |
| **Qwen3.8-Flash-Next** (`bs=8, 8K/1024`) | Decode MBU / Prefill MFU | 4×H200 `TP=4, EP=4` (sglang):<br>MBU `23.4% → 41.9%` (R28 `50.1%`)<br>STREAM `46.0%` (R28 `55.0%`) · Pre `12.5%` | 8×910C `TP=8, EP=8` (11 Ascend C):<br>MBU `6.62% → 22.25%` (`3.41×`)<br>STREAM `28.1%` · Pre `4.40%` | **1.6–1.9× STREAM MBU gap**, driven primarily by the **64 GB HBM memory wall forcing `TP=8, EP=8`** (MoE GEMMs reach `~79%` STREAM; 96× HCCL + dispatch bubbles take `37%`). |
| **3DGS (FP32)** (30K Iters) | FP32 & BW Peak | 1×H200 `truck` (`2.03M` G, `979×546`):<br>`307.5 → 72.7 s` (`4.23×`), FP32 `16.4%`, BW `~39%` | 1×910C `garden` (`4.18M` G, `1297×840`):<br>`28.10 ms/iter` (`203.5×`), 30K `1h 43m`, FP32 `3.88%` | 910C rasterization has AI `40–60 FLOP/B` (Vector-Pipe compute-bound); silicon FP32 peak itself differs by **`6.06×`**. |

## 3. Trace Analysis: Four Sources of Remaining Gaps

1. **Mid-Level DSL Maturity & Model Priors**: On H200, `PyTorch → torch.compile → Triton → CUTLASS` is mature and heavily represented in model pretraining. On 910C, while **TileLang-Ascend** and **Triton-Ascend** exist, they are often absent from default cluster images and sparsely represented in model priors (while `torchair` hits backward gradient bugs). Breaking the pure-PyTorch plateau therefore required hand-written Ascend C++, creating a `+8.52 pp` Strict MFU split on 10h NanoChat between Neon (`44.60%`, 10 Ascend C kernels) and pure-PyTorch GLM-5.4 (`36.08%`, `4,230 ms`).
2. **Closed-Source GEMM Epilogue Boundaries**: On H200 NanoChat BF16 (Round 25), Neon wrote an SM90 CUTLASS EVT epilogue eliminating intermediate activation `y2` (`-19.3 GB/step` HBM3e). On 910C, Cube `MatMulV2` and FIA are closed-source and `MC2` is unsupported on this stack (`EZ1001`), leaving `~638 GB/step` of unavoidable HBM traffic outside the Cube.
3. **Physical Hardware Limits on Multi-Card Sparse Serving (`Qwen3.8-Flash-Next`)**:
   - **64 GB HBM memory wall forcing `TP=8, EP=8`** (vs. H200 `TP=4, EP=4`): doubles bandwidth denominator and replicated weights (`96×` Hyper-Connections, QSA KV heads) without halving fixed sync/launch latencies.
   - **Interconnect latency (HCCS vs. NVLink 4.0)**: `96` sequential 8-card HCCL `all_reduce` calls take `3.2–3.5 ms/step`.
   - **High ridge point (`242–252 FLOP/B`) × fine-grained MoE sharding**: 512 experts (`d=640`) across 8 cards leave `shared_expert` dim `80` and `2` GDN K-heads/card.
   - **Physical Cube/Vector separation**: 24 AIC and 48 AIV cores route intermediates through L2/HBM and `192 KB` UB.
   - **Prefill chunk cap**: `~14.5 GiB` free HBM caps 910C prefill at `chunk=2048` vs. H200's `8192`.
4. **Silent Fallback Triage & FP32 Silicon Positioning**: Silent AiCPU fallbacks (`bool.scatter_`, `int32 sort/cumsum`, 4D masks) consume early rounds on diagnosis, while 3DGS absolute runtime reflects the `6.06×` FP32 vector peak gap (`11.06` vs. `67.0 TF/s`).

## 4. GLM-5.4 10h 4-Track Silicon-Verified Results with Progressive Skills

Without skills, GLM-5.4 abandoned custom Ascend C on NanoChat when legacy build configs failed. With [`skills/ascend-opt/`](../skills/ascend-opt/SKILL.md) (also in [ResearchBoost-Agent PR #17](https://github.com/DAGroup-PKU/ResearchBoost-Agent/pull/17)), GLM-5.4 compiled its first Ascend C `.so` within 20 minutes and completed silicon-verified 10h `/goal` campaigns across all 4 isolated tracks ([`trace #13`](../traces/13_glm54_10h_head_to_head_trace.md)):
- **LLaVA-1.5-7B** (8×910C, BF16): **`5.99×`** (`3,132.6 ms`, **`51.90%` MFU**, N1 PASS vs. Neon `6.46× / 56.52%`), and **`6.84×`** (`2,744.1 ms`, **`59.25%` honest BF16 MFU**, `99.4%` device busy, zero recompute, N1 PASS) with full `ascend-opt` skill guidance on CANN `8.5.1`.
- **NanoChat D24** (8×910C, BF16): **`1.76×`** (`4,230.4 ms`, `36.08%` Strict MFU / `38.24%` Unified, N1 PASS).
- **Faster-3DGS** (1×910C, FP32 Ascend C): 13 custom Ascend C kernels, **`27.8×`** on `400×400` (`15.43 ms/iter`), `116.3 ms` on `1297×840`, 9/9 checks PASS (`cos=1.000000`, 3.5K PSNR `30.45 dB`).
- **Flash-QSA 64K** (1–8×910C, pure-AIV Ascend C): **`427.2 GB/s` (`33.5%` STREAM)** on 64K attention (`2.20×`), 64K decode kernel `B=8/16/32` at **`0.076 / 0.103 / 0.190 ms`** (approaching 910C hardware limits alongside Neon's `1,347.1 GB/s` / `106%` STREAM `indexer` and `~0.07 ms/layer` FlashQSA-Cube), `72/72` PASS (`min cos=0.999991`), 64K Needle recalled.
