<div align="center">

<h1>CUDA's Moat Is Eroding:<br>Benchmarking Agentic Infra Optimization on NPU vs. GPU</h1>

<h3>Autonomous migration, silent-fallback fixes, and hand-written Ascend C kernels on Ascend 910C —<br>benchmarked against H200 via MFU, STREAM MBU, and empirical hardware ceilings</h3>

<p>
<a href="https://ai4ai-for-anything.github.io/blog/ascend-910c/"><img alt="Blog" src="https://img.shields.io/badge/blog-read-7C3AED?style=flat-square"></a>
<a href="#results"><img alt="Ascend 910C" src="https://img.shields.io/badge/Ascend_910C-CANN_8.5.1-C8361F?style=flat-square"></a>
<a href="docs/gpu-vs-npu-analysis.md"><img alt="H200 vs 910C" src="https://img.shields.io/badge/H200_vs_910C-MFU_%26_MBU-1D4ED8?style=flat-square"></a>
<a href="traces/README.md"><img alt="13 Traces" src="https://img.shields.io/badge/traces-13_runs-0D9488?style=flat-square"></a>
<a href="skills/ascend-opt/SKILL.md"><img alt="Ascend Skill" src="https://img.shields.io/badge/skill-ascend--opt-6250D6?style=flat-square"></a>
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench"><img alt="RSI-Infra Bench" src="https://img.shields.io/badge/RSI--Infra-Bench-241B1C?style=flat-square"></a>
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/main"><img alt="RBA Home" src="https://img.shields.io/badge/RBA-main-0891B2?style=flat-square"></a>
</p>

</div>

<br>

![CUDA's Moat Is Eroding — Ascend 910C Speedups & H200 vs. 910C MFU/MBU](docs/en/hero_npu_gpu_en.svg)

> **TL;DR** · Following the frozen-judge protocol of [RSI-Infra Bench](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/), we equip coding agents with **Ascend 910C** toolchains (CANN `8.5.1`) and progressive optimization skills ([`skills/ascend-opt/`](skills/ascend-opt/SKILL.md)). Under a strict BF16/FP32 floor (zero quantization):
> - **910C Migration & Custom Kernels**: **`6.46×`** LLaVA-1.5-7B (`56.5%` MFU, `~91%` SOL%), **`2.18×`** NanoChat D24 (10 Ascend C kernels), **`203.5×`** full-scale 30K 3DGS (`4.18M` Gaussians), **`3.41×`** `bs=8` decode / **`48.9×`** `bs=1` (`96.4 tok/s`, 64K `94.4 tok/s`) on real 176.7B Qwen3.8-Flash-Next, and **`2.82×`** 64-NPU 256K RL.
> - **H200 vs. 910C Parity**: On strict-BF16 NanoChat, Gemini 4 Neon hits **`92.6%`** of 910C's empirical roofline vs. **`93.7%`** on H200; on LLaVA-1.5-7B, Neon hits **`~91%`** vs. **`~95%`**. On 176.7B `bs=8` decode (`28.1%` vs. `46.0%` STREAM MBU), the gap stems primarily from the **64 GB HBM memory wall forcing `TP=8, EP=8`** on 910C.
> - **Progressive Skills & Head-to-Head**: On 10h LLaVA, **Neon** reaches **`6.46×` (`56.5%` MFU, R5 PASS N1)** vs. **GLM-5.4** at **`5.99×` (`51.9%` MFU, final R7 PASS N1)** (and **`6.84× / 59.25%` MFU** with full `ascend-opt` skill guidance on CANN `8.5.1`). With `ascend-opt` (also in [RBA PR #17](https://github.com/DAGroup-PKU/ResearchBoost-Agent/pull/17)), GLM-5.4 also reaches **`1.76×`** on NanoChat, **`27.8×`** on 3DGS (`400×400`), and **`427 GB/s` (`33.5%` STREAM)** on pure-AIV FlashQSA 64K.

## Results

### Ascend 910C (6 Tracks · Strict BF16 / FP32)

| Track | Workload | Speedup | Key Metric & Verification | Code / Trace |
|---|---|---:|---|---|
| **LLaVA-1.5-7B** | 8×910C Stage-2 SFT | **`6.46×`** Neon / **`5.99×`** GLM-5.4 *(10h)* | `56.52%` MFU (Neon R5) vs. `51.90%` (GLM-5.4 R7; `6.84× / 59.25%` +Skill), N1 PASS · `47.4%` `mix665k` | [Code](Faster-LLaVA-Ascend) · [Trace](traces/13_glm54_10h_head_to_head_trace.md) |
| **NanoChat D24** | 8×910C Strict BF16 | **`2.18×`** (`1.76×` GLM-5.4) | `44.60%` Strict MFU (**`92.6%` SOL%**) · 10 Ascend C ops · N1 PASS | [Code](Faster-NanoChat-Ascend) · [Trace](traces/09_nanochat_60mfu_goal_trace.md) |
| **Faster-3DGS** | 1×910C `garden` 30K FP32 | **`203.5×`** | `28.10 ms/iter` · `4.18M` G in `1h 43m` · **`27.512 dB`** PSNR | [Code](Faster-3DGS-Ascend) · [Trace](traces/08_faster_3dgs_fullscale_30k_trace.md) |
| **Flash-QSA (64K)** | 1–8×910C Sparse Attn | **`5.36×`** / Unblocked | `1,021` LOC Ascend C++ · `indexer` `1,347 GB/s` (`106%` STREAM) & `B=8` `0.076 ms` near HW limit · `cos_sim = 1.000000` | [Code & Tutorial](Flash-QSA-Ascend) · [Trace](traces/01_flash_qsa_64k_trace.md) |
| **Qwen3.8-Flash-Next** | 8×910C 176.7B `TP8/EP8` | **`3.41×`** `bs=8` / **`48.9×`** `bs=1` | `B=1`: **`96.4 tok/s`** (`10.37 ms`) · `B=8`: **`483.8 tok/s`** (`16.54 ms`, `28.1%` STREAM) · `136/136` exact | [Code](Faster-Qwen38-Next-Flash-Ascend) · [Trace](traces/10_flash_next_30mbu_goal_trace.md) |
| **256K Agentic RL** | 64×910C Qwen3.8-27B | **`2.82×`** (`3.59×` Rollout) | `0 MB` HBM drift · `actor_train_vs_infer = 0.0` (7.80M tok) | [Code](Faster-Qwen38-27B-RL-Ascend) · [Trace](traces/12_qwen38_27b_64npu_256k_rl_trace.md) |

### H200 vs. Ascend 910C (Gemini 4 Neon, 10h)

| Task | Metric | H200 (GPU) | Ascend 910C (NPU) | Empirical Ceiling (SOL%) |
|---|---|---:|---:|---|
| **NanoChat D24** (BF16) | Unified MFU | `50.2% → 58.8%` | `21.7% → 47.3%` | **`93.7%` vs. `92.6%`** (virtually tied) |
| **LLaVA-1.5-7B** (BF16) | MFU | `20.2% → 63.0%` | `8.7% → 56.5%` (GLM-5.4 `51.9%`) | **`~95%` vs. `~91%`** (8-card ZeRO-2 / FSDP) |
| **Qwen3.8-Flash-Next** (`bs=8`)\* | STREAM MBU | `25.7% → 46.0%` (`55.0%` R28) | `8.4% → 28.1%` | `46%` vs. `28%` (`64 GB` wall forces `TP=8, EP=8`) |
| **3DGS** (30K FP32) | FP32 Peak | `16.4%` (`truck`, `72.7 s`) | `3.88%` (`garden`, `1h 43m`) | Vector-compute bound (`6.06×` silicon FP32 ratio) |

[Empirical ceilings, per-op breakdowns, 4 gap causes & GLM-5.4 head-to-head →](docs/gpu-vs-npu-analysis.md)

## Quick Start (Ascend 910C Skill)

Clone this `ascend` branch and drop the progressive-disclosure skill ([`skills/ascend-opt/`](skills/ascend-opt/SKILL.md), 6 on-demand reference cards; also integrated in [ResearchBoost-Agent PR #17](https://github.com/DAGroup-PKU/ResearchBoost-Agent/pull/17)) into your coding agent workspace:

```bash
git clone --branch ascend --single-branch \
  https://github.com/DAGroup-PKU/ResearchBoost-Agent.git RBA-Ascend
cp -r RBA-Ascend/skills/ascend-opt /path/to/your-project/.claude/skills/
```

To build and test the custom **Flash-QSA** Ascend C++ extension directly on 910C (CANN `8.5.1`):

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd RBA-Ascend/Flash-QSA-Ascend/ascendc_ext/flash_qsa
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release && cmake --build build -j16
python3 ../../bench/test_flashqsa_kernel.py
```

## Explore Further

- **Blog Post (EN / 中文)**: [CUDA's Moat Is Eroding: Benchmarking Agentic Infra Optimization on NPU vs. GPU](https://ai4ai-for-anything.github.io/blog/ascend-910c/)
- **Case Study & Ascend C Tutorial**: [`Flash-QSA-Ascend/README.md`](Flash-QSA-Ascend/README.md) · [Microarchitecture Diagram](docs/en/flashqsa_arch_en.svg)
- **Full GPU vs. NPU Analysis**: [`docs/gpu-vs-npu-analysis.md`](docs/gpu-vs-npu-analysis.md)
- **All 13 Sanitized Traces**: [`traces/README.md`](traces/README.md)
- **Progressive 910C Skills**: [`skills/ascend-opt/SKILL.md`](skills/ascend-opt/SKILL.md) · [ResearchBoost-Agent PR #17](https://github.com/DAGroup-PKU/ResearchBoost-Agent/pull/17)
- **Evaluation Protocol**: [Diagram](docs/en/eval_protocol_en.svg) · [RSI-Infra Bench (`bench` branch)](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench)
