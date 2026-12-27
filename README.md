<div align="center">

<a href="https://ai4ai-for-anything.github.io/blog/"><img src="docs/assets/readme/banner-en.jpg" alt="ResearchBoost-Agent: AI that accelerates the research that advances AI" width="100%"></a>

<h3>The open-source agent that makes AI training code faster,<br>and keeps only the speedups a frozen judge verifies</h3>

<p>
<a href="https://ai4ai-for-anything.github.io/blog/"><img src="docs/assets/readme/button-blog-en.png" alt="Read the blog" height="56"></a>
<a href="#results"><img src="docs/assets/readme/button-results-en.png" alt="Explore results" height="56"></a>
<a href="#quick-start"><img src="docs/assets/readme/button-quickstart-en.png" alt="Quick start" height="56"></a>
</p>

<p>
<a href="https://ai4ai-for-anything.github.io/#research"><img alt="Project page" src="https://img.shields.io/badge/project-page-8C0000?style=flat-square"></a>
<a href="https://ai4ai-for-anything.github.io/blog/"><img alt="Blog" src="https://img.shields.io/badge/blog-read-7C3AED?style=flat-square"></a>
<a href="https://ai4ai-for-anything.github.io/#wishing-list"><img alt="Wishlist" src="https://img.shields.io/badge/wishlist-submit-0891B2?style=flat-square"></a>
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench"><img alt="RSI-Infra Bench" src="https://img.shields.io/badge/bench-RSI--Infra-D9480F?style=flat-square"></a>
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/ascend"><img alt="Ascend 910C" src="https://img.shields.io/badge/Ascend-910C-C8361F?style=flat-square"></a>
<a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-2A78D6?style=flat-square"></a>
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent"><img alt="GitHub stars" src="https://img.shields.io/github/stars/DAGroup-PKU/ResearchBoost-Agent?style=flat-square&logo=github&color=241B1C"></a>
<a href="https://discord.gg/qE7u3j9xzg"><img alt="Discord" src="https://img.shields.io/badge/Discord-join-5865F2?style=flat-square&logo=discord&logoColor=white"></a>
<a href="#community"><img alt="WeChat group" src="https://img.shields.io/badge/WeChat-group-07C160?style=flat-square&logo=wechat&logoColor=white"></a>
</p>

<b>English</b> · <a href="README.zh-CN.md">简体中文</a>

</div>

<br>

**Same GPUs, same training semantics: how much faster can the research loop run?** ResearchBoost-Agent turns AI capabilities into faster AI experimentation, starting with the training code researchers run every day. It autonomously profiles bottlenecks, implements optimizations, and validates speedups against a frozen evaluation protocol, turning the same compute budget into more room to explore. Have a project you want accelerated? [Submit it to the Wishlist](https://ai4ai-for-anything.github.io/#wishing-list).

## News

- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-12-22** · **[LLaVA-OneVision-2.5](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5)** merged RBA's training speedups upstream ([LLaVA-OneVision-2.5#217](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5/pull/217), by [@GONGSHUKAI](https://github.com/GONGSHUKAI)): LLaVA-OV-2.5 4B trains **2.61×** faster and LLaVA-OV-2.5 35B-A3B MoE trains **2.53×** faster.
- <img src="https://img.shields.io/badge/ADOPTION-1BAF7A?style=flat-square" alt="ADOPTION" height="18"> **2026-12-03** · **[RSI-Infra Bench](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench)** was officially adopted by MiniMax to evaluate **MiniMax M4**'s RSI-Infra capability. See the [leaderboard](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html).
- <img src="https://img.shields.io/badge/RELEASE-6250D6?style=flat-square" alt="RELEASE" height="18"> **2026-11-30** · **[RBA on Ascend 910C](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/ascend)** brings agent-driven optimization to NPUs. On eight 910C NPUs, GLM-5.4 sped up LLaVA-1.5-7B fine-tuning by **6.84×** in a 10-hour run. The [blog post](https://ai4ai-for-anything.github.io/blog/ascend-910c/) compares 910C and H200 results.
- <img src="https://img.shields.io/badge/RELEASE-6250D6?style=flat-square" alt="RELEASE" height="18"> **2026-11-17** · **[RSI-Infra Bench](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench)** preview: eight real training workloads, ten hours each, scored by RBA's frozen judge. See the [leaderboard](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html) of eight models and the [blog post](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/) on what separates them.

<details>
<summary>Earlier</summary>

- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-12-18** · **[MovieRoll](https://github.com/Tencent-Hunyuan/MovieRoll)** merged RBA's consumer-GPU inference speedups upstream ([`993e5d3`](https://github.com/Tencent-Hunyuan/MovieRoll/commit/993e5d3), by [@yunyangge](https://github.com/yunyangge)): 1-minute (1,441-frame, 864×480) video generation on one RTX 5090 runs **3.25×** faster (`553.9 → 170.2 s`), and **2.55×** faster in untiled `8gb` mode (`7.13 GiB` peak VRAM).
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-11-29** · **[Faster-MetaQuery](https://github.com/RuiyangSi/Faster-MetaQuery)** by [@RuiyangSi](https://github.com/RuiyangSi): **2.62×** on MetaQuery-B text-to-image pretraining (LLaVA-OneVision-0.5B + Sana-1.6B) on 2 × NVIDIA B300, statistical judge PASS (tier N1).
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-11-25** · **[Faster-State](https://github.com/YHDGD5/Faster-State)** by [@YHDGD5](https://github.com/YHDGD5): **1.68×** on State (Arc Institute) training on Tahoe-100M, one A800.
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-11-25** · **[Faster-VGGT](https://github.com/SuperFCR/Faster-VGGT)** by [@SuperFCR](https://github.com/SuperFCR): **2.19×** (Tier N2, −31.7% peak VRAM) and **1.86×** (pure lossless Tier N1) on VGGT-1B fine-tuning on one A100.
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-11-25** · **[Faster-SuperMimic](https://github.com/hwbhwbhwb/Faster-SuperMimic)** by [@hwbhwbhwb](https://github.com/hwbhwbhwb): **1.38×** on SuperMimic world-model + BPTT training over 40 LAFAN1 clips, statistical judge PASS; a 20k-iteration training run matches the original (benchmark return 0.862 vs 0.860).
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-11-25** · **[G-STAR](https://github.com/DAGroup-PKU/G-STAR)**, an autoregressive text-to-image model that represents images as grouped discrete tokens at 32× / 64× compression, merged RBA's inference speedups upstream ([G-STAR#2](https://github.com/DAGroup-PKU/G-STAR/pull/2)): **6.18×** per image for G-STAR-Pro-8B with its one-step refiner, **2.73×** with the 52-step refiner and **2.72×** for G-STAR-Flash-1.7B on one H200, with bit-identical image codes.
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-11-24** · **[Faster-Wan22-VSA-MUSA](https://github.com/JoeyXuquant11/Faster-Wan22-VSA-MUSA)** and **[Faster-SANA-WM-MUSA](https://github.com/JoeyXuquant11/Faster-SANA-WM-MUSA)** by [@JoeyXuquant11](https://github.com/JoeyXuquant11): **5.28×** on Wan2.2-TI2V-5B + VSA fine-tuning and **4.85×** on SANA-WM Stage-1 training, on Moore Threads MTT S5000, our **first cases beyond NVIDIA GPUs**. Thanks [@JoeyXuquant11](https://github.com/JoeyXuquant11)!
- <img src="https://img.shields.io/badge/UPDATE-0891B2?style=flat-square" alt="UPDATE" height="18"> **2026-11-22** · **Gemini 4 Neon, Carbon and Hydrogen** join the [RSI-Infra Bench leaderboard](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html), now 13 models: Gemini 4 Neon ranks first with 43.19, ahead of Claude Opus 5.5 (40.00); Hydrogen and Carbon rank fourth and fifth. Traces of all 24 runs are on the leaderboard site.
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-11-20** · **[SolarWM](https://github.com/Junchao-cs/SolarWM)** merged RBA's SolarWM-H3 training speedups upstream ([SolarWM#25](https://github.com/Junchao-cs/SolarWM/pull/25), by [@GONGSHUKAI](https://github.com/GONGSHUKAI)): **1.85×** on Stage0.5 FM (`35.64 → 19.24 s`), **2.12×** on Stage1 TF-AnyFlow (`95.81 → 45.15 s`), and **1.88×** on Stage2 SGF (`79.69 → 42.45 s`) on 8 × Hopper GPUs, with 3-gate statistical verification and 38 CUDA unit tests.
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-11-09** · **[LLaVA-OneVision-2](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2)** merged RBA's training speedups into main ([LLaVA-OneVision-2#205](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2/pull/205), by [@GONGSHUKAI](https://github.com/GONGSHUKAI)): 4B SFT runs **3.0×** faster on Blackwell and **2.2×** on Hopper, with MFU up from 11.6% to 32.5% and from 22.1% to 45.5%.
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-11-07** · With the NextTransformer team, RBA's training speedups are now upstream in **[NextTransformer](https://github.com/Interactive-Active-AI/NextTransformer)** ([NextTransformer#26](https://github.com/Interactive-Active-AI/NextTransformer/pull/26)): **1.38×** per update in the team's 8-GPU re-test, bitwise identical to the default path. Thanks to the NextTransformer team!
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-11-07** · **[Original 3DGS and PIDG](docs/results/3d-reconstruction.md)** by [@HaoqinHong](https://github.com/HaoqinHong): **1.13×** across three complete 3DGS pipelines and **4.17×** for the PIDG optical-flow module group on one A800.
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-11-07** · **[Faster-Protenix](https://github.com/micky-li-hd/Faster-Protenix)** by [@micky-li-hd](https://github.com/micky-li-hd): **1.55×** on Protenix 2.0.0 training over a fixed 128-update workload, validated by manual review.
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-11-06** · **[Faster-FermiNet](https://github.com/sen-ye/faster-ferminet)** by [@sen-ye](https://github.com/sen-ye): **1.25×** on FermiNet all-electron training for Fe, Kr, Cd and Xe.
- <img src="https://img.shields.io/badge/FEATURE-2A78D6?style=flat-square" alt="FEATURE" height="18"> **2026-11-05** · Lite check: the statistical gate now runs on one seed within 3σ, and the agent's `check` times the candidate once against the frozen baseline, leaving baseline → candidate → baseline timing to the final check. Each check takes less time, so more of a run goes to optimizing ([check modes](docs/judge.md#check-modes)).
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-11-05** · **[OpenWAM](https://github.com/OpenWAM-Official/OpenWAM)** merged RBA's training speedups upstream ([OpenWAM#58](https://github.com/OpenWAM-Official/OpenWAM/pull/58), by [@GONGSHUKAI](https://github.com/GONGSHUKAI)): **2.54–2.77×** on OpenWAM-α fine-tuning across seven SFT benchmarks.
- <img src="https://img.shields.io/badge/SKILL-8C0000?style=flat-square" alt="SKILL" height="18"> **2026-11-01** · New skill card [`kernel-utilization-analysis`](skills/kernel-utilization-analysis): SM coverage, launch-bound kernels and bandwidth against peak become a standard profiling step ([#8](https://github.com/DAGroup-PKU/ResearchBoost-Agent/pull/8)).
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-11-01** · **[Faster-ProteinMPNN](https://github.com/micky-li-hd/Faster-ProteinMPNN)** by [@micky-li-hd](https://github.com/micky-li-hd): **2.25×** on ProteinMPNN training, our first AI for Science case.
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-10-30** · **[Faster-MiniMax-H3](https://github.com/2018cx/Faster-MiniMax-H3)** by [@2018cx](https://github.com/2018cx): **1.86×** on MiniMax-H3 LoRA fine-tuning.
- <img src="https://img.shields.io/badge/FEATURE-2A78D6?style=flat-square" alt="FEATURE" height="18"> **2026-10-30** · Large-model support: the numerics recorder frees each step's tensors, the sandbox binds shared paths read-only, and runs can be detached ([#6](https://github.com/DAGroup-PKU/ResearchBoost-Agent/pull/6)).
- <img src="https://img.shields.io/badge/COMMUNITY-1BAF7A?style=flat-square" alt="COMMUNITY" height="18"> **2026-10-29** · **[Faster-NanoChat](https://github.com/AI4AI-for-Anything/Faster-NanoChat)** and **[Faster-LLM2Vec](https://github.com/AI4AI-for-Anything/Faster-LLM2Vec)** by [@Bool1020](https://github.com/Bool1020). Case submissions are open to everyone: see [Contribute a case](#contribute-a-case).
- <img src="https://img.shields.io/badge/FEATURE-2A78D6?style=flat-square" alt="FEATURE" height="18"> **2026-10-28** · The quick start hands the whole job to a coding agent: paste one prompt, nothing to fill in ([#4](https://github.com/DAGroup-PKU/ResearchBoost-Agent/pull/4)).
- <img src="https://img.shields.io/badge/RELEASE-6250D6?style=flat-square" alt="RELEASE" height="18"> **2026-10-19** · ResearchBoost-Agent is open source.

</details>

## Quick start

Open **Claude Code**, **Codex**, or **Antigravity (`agy`)** on a Linux GPU host, in your training repository or an empty folder, and paste:

```text
Use ResearchBoost-Agent (https://github.com/DAGroup-PKU/ResearchBoost-Agent) to speed up my training.
Clone it outside my repository and follow goal/templates/FORMULATOR_BRIEF.md from section 0.5.
```

There is nothing to fill in. The agent inspects your environment first (repository, GPUs, free disk), asks only what is yours to decide (training command, GPUs, precision, target speedup), then installs and starts [claw-orchestrator](https://github.com/Enderfga/claw-orchestrator), builds and verifies the frozen judge, runs the sandboxed optimization loop, and reports the verified speedup.

<details>
<summary>Codex interactive form &amp; reproducing a built-in task</summary>

- Codex shows its question form when started as `codex --enable default_mode_request_user_input`; without it, the agent asks the same questions in one message.
- [bubblewrap](https://github.com/containers/bubblewrap) isolates the optimizer when available; without it, the run still works and is guarded by the judge's hashes.
- Reproduce a built-in task (e.g. `tasks/dmd2`):

```text
Use ResearchBoost-Agent (https://github.com/DAGroup-PKU/ResearchBoost-Agent) to reproduce its task tasks/dmd2.
Clone it and follow docs/run-a-task.md; ask me which GPUs and work directory to use, offering what you find.
```

</details>

## Highlights

<a href="#results"><img src="docs/assets/readme/card-results-en.png" alt="Up to 14.71× faster across eight research domains: 43 projects, each measured against its own baseline." width="100%"></a>

<a href="#quick-start"><img src="docs/assets/readme/card-prompt-en.png" alt="Paste one prompt into Codex or Claude Code; the agent finds the code, asks only what is yours to decide, and does the rest." width="100%"></a>

<a href="#the-judge"><img src="docs/assets/readme/card-judge-en.png" alt="A frozen, hashed judge keeps a change only if it is bitwise identical or within the baseline's own seed noise." width="100%"></a>

<a href="docs/goal-mode.md"><img src="docs/assets/readme/card-loop-en.png" alt="One /goal session in a sandbox attacks one hotspot per round, guided by nine skill cards and supervised from outside." width="100%"></a>

## Results

<a href="https://ai4ai-for-anything.github.io/#research"><img src="docs/figures/results-overview.svg" alt="Featured 18 of 43 projects ranked by speedup over their own baselines, from 9.59× (Motus) to 1.26× (NanoChat), prioritizing Upstream Merged and RSI-Infra Bench flagships" width="100%"></a>

<img src="docs/figures/results-time.svg" alt="Baseline vs optimized time for six projects, such as Motus fine-tuning from 7.47 s to 0.78 s per iteration and the RoboTwin benchmark from 73.5 h to 16.8 h" width="100%">

Browse all **43 projects** with interactive filtering by **domain, track, chip ecosystem, and verification tier (N0 / N1 / N2)** on the **[interactive project page leaderboard ↗](https://ai4ai-for-anything.github.io/#research)**, or expand the domain tables below.

<!-- BEGIN:RESULTS_TABLES -->
<details>
<summary><strong>LLM</strong> · 4 projects — NanoChat, YOCO, LLM2Vec, NextTransformer</summary>

| Project | Workload | Speedup |
|---|---|---:|
| [Faster-NanoChat](https://github.com/AI4AI-for-Anything/Faster-NanoChat) by [@Bool1020](https://github.com/Bool1020) | D24 (~1.384B) · Tensorwise FP8 training | **1.26×** ([bench run](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-nanochat-gneon.html)) · 1.20× owner-reported |
| [Faster-YOCO](https://github.com/AI4AI-for-Anything/Faster-YOCO) | YOCO-3B pretraining · BF16, no FP8 | **2.68×** ([bench run](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-yoco-opus.html)) · 2.12× released code |
| [Faster-LLM2Vec](https://github.com/AI4AI-for-Anything/Faster-LLM2Vec) by [@Bool1020](https://github.com/Bool1020) | Mistral-7B · BF16 LoRA; MNTP / SimCSE (independent stages) | **1.2900× / 1.6009×** |
| [Faster-NextTransformer](https://github.com/kaikai23/Faster-NextTransformer) by [@kaikai23](https://github.com/kaikai23) (merged upstream in [NextTransformer#121](https://github.com/Interactive-Active-AI/NextTransformer/pull/121)) | NextTransformer `dense_full` (1.356B) · 32 × H100 BF16 pretraining | **1.29×** |

[Measurement setup & validation →](docs/results/llm.md)

</details>

<details>
<summary><strong>MLLM</strong> · 7 projects — LLaVA, BAGEL, R3, LLaVA-OneVision-2, LLaVA-OV-2.5, MetaQuery, Qwen3-VL</summary>

| Project | Workload | Speedup |
|---|---|---:|
| [Faster-LLaVA](https://github.com/AI4AI-for-Anything/Faster-LLaVA) | LLaVA-1.5-7B stage-2 fine-tuning | **3.12×** ([bench run](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-llava-gneon.html)) · 2.39× released code |
| [Faster-BAGEL](https://github.com/AI4AI-for-Anything/Faster-BAGEL) | 7B-MoT SFT · BF16 compute, no FP8 | **2.50×** ([bench run](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-bagel_sft-gneon.html)) · 1.82× released code |
| [Faster-R3](https://github.com/AI4AI-for-Anything/Faster-R3) | BAGEL 7B-MoT Tree-RL | **2.41×** ([bench run](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-r3-opus.html)) · 2.08× released code |
| [LLaVA-OneVision-2](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2#training-acceleration) by [@GONGSHUKAI](https://github.com/GONGSHUKAI) | 4B SFT · one epoch · merged upstream | **2.2–3.0×** |
| [LLaVA-OneVision-2.5](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5#training-acceleration) by [@GONGSHUKAI](https://github.com/GONGSHUKAI) | 4B Dense (131k) & 35B-A3B MoE (102k) SFT · merged upstream | **2.53–2.61×** bench · **2.37–2.55×** 1k-iter E2E |
| [Faster-MetaQuery](https://github.com/RuiyangSi/Faster-MetaQuery) by [@RuiyangSi](https://github.com/RuiyangSi) | MetaQuery-B text-to-image pretraining · LLaVA-OV-0.5B + Sana-1.6B | **2.62×** |
| [Faster-qwen3vl](https://github.com/Lau-pq/Faster-qwen3vl) by [@Lau-pq](https://github.com/Lau-pq) | Full-parameter supervised fine-tuning of Qwen3-VL-2B-Instruct on ALLaVA | **11.05×** |

[Measurement setup & validation →](docs/results/multimodal.md)

</details>

<details>
<summary><strong>Image Generation</strong> · 4 projects — G-STAR, RAE, DMD2, JiT</summary>

| Project | Workload | Speedup |
|---|---|---:|
| [G-STAR](https://github.com/DAGroup-PKU/G-STAR) (merged upstream) | Text-to-image inference · Pro-8B with one-step / 52-step refiner, Flash-1.7B | **2.72–6.18×** |
| [Faster-RAE](https://github.com/AI4AI-for-Anything/Faster-RAE) | Stage-1 decoder + GAN training | **5.41×** |
| [Faster-DMD](https://github.com/AI4AI-for-Anything/Faster-DMD) | DMD2 one-step SD1.5 distillation + GAN | **1.67×** |
| [Faster-JiT](https://github.com/AI4AI-for-Anything/Faster-JiT) | JiT-B/16 · ImageNet 256 training | **1.56×** |

[Measurement setup & validation →](docs/results/image-generation.md)

</details>

<details>
<summary><strong>Video Generation</strong> · 7 projects — Wan2.2-VSA, SANA-WM, MovieRoll, SolarWM-H3, Self-Forcing, ForgeWM, MiniMax-H3</summary>

| Project | Workload | Speedup |
|---|---|---:|
| [Faster-Wan22-VSA-MUSA](https://github.com/JoeyXuquant11/Faster-Wan22-VSA-MUSA) by [@JoeyXuquant11](https://github.com/JoeyXuquant11) | Wan2.2-TI2V-5B + VSA full fine-tuning · 8× MTT S5000 | **5.28×** |
| [Faster-SANA-WM-MUSA](https://github.com/JoeyXuquant11/Faster-SANA-WM-MUSA) by [@JoeyXuquant11](https://github.com/JoeyXuquant11) | SANA-WM Stage-1 bidirectional 720p FSDP2 · 4× MTT S5000 | **4.85×** |
| [MovieRoll](https://github.com/Tencent-Hunyuan/MovieRoll#int8-8gb) by [@yunyangge](https://github.com/yunyangge) | MovieRoll-Distilled 1-min (1,441f, 864×480 @ 24fps) inference · merged upstream | **3.25×** (`32gb`) / **2.55×** (`8gb`, 7.13 GiB) |
| [SolarWM-H3](https://github.com/Junchao-cs/SolarWM) by [@GONGSHUKAI](https://github.com/GONGSHUKAI) | MiniMax-H3 33B world model · Stage0.5 FM / Stage1 TF-AnyFlow / Stage2 SGF · merged upstream | **1.85× / 2.12× / 1.88×** (Stage0.5 / Stage1 / Stage2) |
| [Faster-SelfForcing](https://github.com/AI4AI-for-Anything/Faster-SelfForcing) | Self-Forcing video DMD training | **2.08×** |
| [Faster-ForgeWM](https://github.com/asdfo123/Faster-ForgeWM) by [@asdfo123](https://github.com/asdfo123) · [DMD](https://github.com/asdfo123/Faster-ForgeWM-DMD) | Wan2.1-1.3B + ActionModule · Stage-1 TF (2× H20) / Stage-3 DMD (4× H20) | **2.01× / 2.06×** |
| [Faster-MiniMax-H3](https://github.com/2018cx/Faster-MiniMax-H3) by [@2018cx](https://github.com/2018cx) | MiniMax-H3 FL2VA · BF16 LoRA / ZeRO-3 | **1.8570×** |

[Measurement setup & validation →](docs/results/video-generation.md)

</details>

<details>
<summary><strong>Embodied AI</strong> · 6 projects — RoboTwin, Motus, FastWAM, OpenWAM, SuperMimic, RLinf</summary>

| Project | Workload | Speedup |
|---|---|---:|
| [Faster-RoboTwin](https://github.com/AI4AI-for-Anything/Faster-RoboTwin) | π0.5 policy evaluation · RoboTwin 2.0 | **4.38×** (est.) |
| [Faster-Motus](https://github.com/AI4AI-for-Anything/Faster-Motus) | RoboTwin 2.0 fine-tuning · 27,244 episodes | **9.59×** |
| [Faster-FastWAM](https://github.com/AI4AI-for-Anything/Faster-FastWAM) | FastWAM-LIBERO training recipe | **3.46×** |
| [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM#training-acceleration) by [@GONGSHUKAI](https://github.com/GONGSHUKAI) | OpenWAM-α fine-tuning · seven SFT benchmarks · merged upstream | **2.54–2.77×** |
| [Faster-SuperMimic](https://github.com/hwbhwbhwb/Faster-SuperMimic) by [@hwbhwbhwb](https://github.com/hwbhwbhwb) | SuperMimic world-model + BPTT training · 40 LAFAN1 clips | **1.38×** |
| [Faster-RLinf](https://github.com/xiwen1/faster-rlinf) by [@xiwen1](https://github.com/xiwen1) | RLinf embodied RL training · π0.5, GR00T N1.5, OpenVLA-OFT on LIBERO | **1.57–2.18×** |

[Measurement setup & validation →](docs/results/embodied-ai.md)

</details>

<details>
<summary><strong>AI for Science</strong> · 4 projects — ProteinMPNN, Protenix, FermiNet, State</summary>

| Project | Workload | Speedup |
|---|---|---:|
| [Faster-ProteinMPNN](https://github.com/micky-li-hd/Faster-ProteinMPNN) by [@micky-li-hd](https://github.com/micky-li-hd) | ProteinMPNN v_48_020 training · full public dataset | **2.25×** |
| [Faster-Protenix](https://github.com/micky-li-hd/Faster-Protenix) by [@micky-li-hd](https://github.com/micky-li-hd) | Protenix 2.0.0 training · 128 updates · crop 384 | **1.55×** |
| [Faster-FermiNet](https://github.com/sen-ye/faster-ferminet) by [@sen-ye](https://github.com/sen-ye) | Fe / Kr / Cd / Xe all-electron training · KFAC, 1024 walkers per GPU | **1.25×** |
| [Faster-State](https://github.com/YHDGD5/Faster-State) by [@YHDGD5](https://github.com/YHDGD5) | State transition model · one Tahoe-100M training step | **1.68×** |

[Measurement setup & validation →](docs/results/ai4s.md)

</details>

<details>
<summary><strong>3D Reconstruction</strong> · 5 projects — 3DGS, Original 3DGS, PIDG, VGGT, 4DGaussians</summary>

| Project | Workload | Speedup |
|---|---|---:|
| [3DGS](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-3dgs-opus.html) | Tanks & Temples truck · all 30,000 training iterations, against upstream with its accelerated rasterizer | **5.82×** ([bench run](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-3dgs-opus.html)) |
| [Original 3DGS](https://github.com/HaoqinHong/Physics-Informed-Deformable-Gaussian-Splatting-ResearchBoost) by [@HaoqinHong](https://github.com/HaoqinHong) | Mip-NeRF360 · bonsai / bicycle / garden · complete 30,000-step pipelines | **1.13×** total; **1.07–1.29×** per scene |
| [PIDG](https://github.com/HaoqinHong/Physics-Informed-Deformable-Gaussian-Splatting-ResearchBoost) by [@HaoqinHong](https://github.com/HaoqinHong) | dry_ice · optical-flow module group | **4.17×** |
| [Faster-VGGT](https://github.com/SuperFCR/Faster-VGGT) by [@SuperFCR](https://github.com/SuperFCR) | VGGT-1B fine-tuning · Virtual KITTI 2.0.3 | **2.19×** (N2) / **1.86×** (N1) |
| [Faster-4DGaussians](https://github.com/Tzy010822/Faster-4DGaussians) by [@Tzy010822](https://github.com/Tzy010822) | 4DGaussians training · D-NeRF (`bouncingballs` / `lego`, N2) & HyperNeRF (outside judge) | **14.71×** steady-state (`~9.4–11.0×` full-run E2E) |

[Measurement setup, image quality & validation →](docs/results/3d-reconstruction.md)

</details>

<details>
<summary><strong>Computer Vision</strong> · 6 projects — TransMorph, M3D-CLIP, fastMRI, RF-DETR-Seg, CoTracker3, nnU-Net</summary>

| Project | Workload | Speedup |
|---|---|---:|
| [Faster-TransMorph](https://github.com/cai114514/Faster-TransMorph) by [@cai114514](https://github.com/cai114514) | TransMorph 3D brain MRI deformable registration training on IXI (Tier N2) | **7.28×** (4.39× vs FP32-NCC; 5.87× E2E) |
| [Faster-M3D-CLIP](https://github.com/cai114514/Faster-M3D-CLIP) by [@cai114514](https://github.com/cai114514) | M3D-CLIP 3D CT-report contrastive pretraining on M3D-Cap (BF16, bs=8) | **4.26×** |
| [Faster-fastMRI](https://github.com/cai114514/Faster-fastMRI) by [@cai114514](https://github.com/cai114514) | E2E-VarNet multi-coil knee MRI reconstruction training on Stanford-Knee-3D-FSE | **3.63×** |
| [Faster-RF-DETR-Seg](https://github.com/moonight3547/Faster-RF-DETR-Seg-RBA) by [@moonight3547](https://github.com/moonight3547) | RFDETRSegLarge box and instance-mask training on COCO 2017 | **3.16×** |
| [Faster-CoTracker3](https://github.com/moonight3547/Faster-CoTracker3-RBA) by [@moonight3547](https://github.com/moonight3547) | CoTracker3 Offline point-tracking training on Kubric | **3.07×** |
| [Faster-nnUNet](https://github.com/cai114514/Faster-nnUNet) by [@cai114514](https://github.com/cai114514) | nnU-Net v2 3d_fullres medical image segmentation training on MSD Spleen | **1.42×** |

[Measurement scope and validation →](docs/results/computer-vision.md)

</details>
<!-- END:RESULTS_TABLES -->

[Full results index →](docs/results/README.md) · [Interactive results ↗](https://ai4ai-for-anything.github.io/#research) · [Add your case →](#contribute-a-case)

## RSI-Infra Bench

<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench"><img src="docs/assets/readme/bench-banner-en.jpg" alt="RSI-Infra Bench: how much faster can an agent make real training?" width="100%"></a>

RBA's frozen judge, turned into a benchmark for the agents themselves. **[RSI-Infra Bench](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench)** gives a coding agent a real training workload, 1–4 Hopper GPUs and ten hours; the judge accepts only the same training, faster. The preview has eight tasks and 23 models and runs on [Harbor](https://pypi.org/project/harbor/0.24.0/).

<a href="https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html"><img src="docs/assets/readme/bench-leaderboard-en.png" alt="RSI-Infra Bench preview, overall score (ECI; Claude Opus 5.5 = 40, Kimi k3.1-pro = 10): Gemini 4 Neon 43.22, Gemini 4 Helium 41.16, Claude Opus 5.5 40.00, Claude Sonnet 5.5 36.57, GPT-6.3 Astra 35.19, Gemini 4 Hydrogen 32.07, Gemini 4 Carbon 32.02, GPT-6.2 Astra 28.58, DeepSeek V4.1 Flash-1214 26.53, Kimi K3.2-Flash 24.02, MiniMax M4 22.66, GPT-6.2 Sol 22.40, GLM-5.4 20.85, MiniMax M3.1 Flash 20.66, Claude Haiku 5.5 19.87, Qwen4-Max 15.48, Step-5 Preview 14.62, DeepSeek V4.1 Flash-1017 14.24, GLM-5.3 13.80, GPT-6 Astra (suspected nerf) 13.48, Qwen4-35B-A3B 11.25, Kimi k3.1-pro 10.00, Hy4 2.27" width="100%"></a>

<a href="https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html#pareto"><img src="docs/assets/readme/bench-pareto.svg" alt="RSI-Infra Bench score vs. API cost. Kimi K3.2-Flash sits on the Pareto frontier at 24.02 ECI and $26." width="100%"></a>

<p align="center">
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench"><img src="docs/assets/readme/button-bench-run-en.png" alt="Benchmark and how to run" height="56"></a>
<a href="https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html"><img src="docs/assets/readme/button-bench-board-en.png" alt="Leaderboard and traces" height="56"></a>
<a href="https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/"><img src="docs/assets/readme/button-bench-blog-en.png" alt="Blog post" height="56"></a>
</p>

## How it works

### A run

<img src="docs/assets/readme/run-en.png" alt="A run in three stages: frame and freeze the judge before round one; goal mode, where one /goal session in a bubblewrap sandbox loops profile, edit, time, check and log, run by claw-orchestrator and watched by a supervisor; accept, where the final check requires PASS, the target speedup and unchanged judge files, then an end-to-end run confirms" width="100%">

1. **Frame and freeze.** The owner fixes what may not change: the upstream workload and per-GPU load, the baseline precision, the training semantics. A formulating agent builds the judge for this task (`bench/` plus a frozen copy of [`numerics/`](numerics)), records the baseline twice and confirms the records are bitwise identical, freezes its seed-to-seed σ, proves with known-bad candidates that every gate fires, hashes the judge and writes `GOAL.md`. The formulation material stays out of the optimizing agent's sight; the judge itself is read-only to it.
2. **Goal mode.** One Codex, Claude Code or Antigravity `/goal` session gets the workspace, the assigned GPUs and the skill cards inside a bubblewrap sandbox, with the judge read-only. Every round it profiles the current best version, changes one hotspot behind a switch, measures with `bench.py time`, runs `bench.py check` once timing reaches the target, and logs the round in `WORK_LOG.md`, failed rounds included. [claw-orchestrator](https://github.com/Enderfga/claw-orchestrator) runs the session: it keeps the thread across restarts and usage limits, and when the agent stops it runs the final check itself. A supervisor watches from outside and intervenes only on rules and facts, never on optimization direction. See [docs/goal-mode.md](docs/goal-mode.md).
3. **Accept.** The final check is the only verdict: `bench.py check --final` must PASS, the speedup must reach the target in `GOAL.md`, and every judge file, and every script that runs the final check, must be byte for byte as it was at launch. A failed final check goes back to the same thread once. A PASS is then confirmed with a real end-to-end training or evaluation run.

### The judge

A candidate counts only if the task's frozen judge accepts it. The judge runs these gates in order and stops at the first one that fails:

0. **Structure**: the training entry points the judge drives are unchanged (AST compare), data loading is bitwise identical, and exact items match: phase, call counts, RNG fingerprints, learning rate, cross-rank sync.
1. **Benefit**: the agent's own check times the candidate once against the baseline timing frozen at formulation; the harness's final check times baseline → candidate → baseline in independent processes. A speedup that does not exceed `max(1.02, 1 + 2 × baseline spread)` is rejected as no benefit; precision is not evaluated.
2. **Bitwise**: every tensor recorded in short deterministic cases matches the baseline bit for bit → accept.
3. **Statistical**: otherwise, one paired training trajectory on the first frozen seed; every endpoint's bias must stay within 3σ, σ the baseline's own seed-to-seed standard deviation, frozen before any candidate is seen.

The judge is frozen and hashed before optimization starts and is never relaxed to let a candidate through. Details: [docs/judge.md](docs/judge.md).

## Contribute a case

Got a result with ResearchBoost-Agent? Add it to [Results](#results).

<img src="docs/assets/readme/contribute-en.png" alt="Contributing a case in four steps: run the quick start on your code, open a case submission, we review it against the judge, then a merged pull request adds your row to Results and you join the contributors" width="100%">

1. Run the [Quick start](#quick-start) on your own training code.
2. If you get a solid speedup or a non-trivial optimization trajectory, open a [case submission](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/new?template=case-submission.yml).
3. We review it. Once it is accepted, open a pull request adding one file `cases/<your-project>.yaml`; CI automatically updates the README tables, domain reports, SVGs, and cards on merge.
4. When the pull request is merged, you appear among this repository's contributors.

Review criteria and the pull request format: [CONTRIBUTING.md](CONTRIBUTING.md). To have us accelerate a project instead, use the [Wishlist](https://ai4ai-for-anything.github.io/#wishing-list).

## Starting a new task

The quick start does this for you. By hand: read [AGENTS.md](AGENTS.md) and [docs/methodology.md](docs/methodology.md), lay out the workspace with [`goal/init_task.sh`](goal/init_task.sh), give the formulating agent [`goal/templates/FORMULATOR_BRIEF.md`](goal/templates/FORMULATOR_BRIEF.md), and use [`tasks/dmd2`](tasks/dmd2) as the template: `GOAL.md`, a `bench/` with `check` / `time` / `profile`, a task adapter for [`numerics/`](numerics), and the prep scripts that rebuild the environment and freeze the baseline.

## Repository layout

| Path | Contents |
|---|---|
| [`cases/`](cases) | Single source of truth for all 43 cases (`cases/<slug>.yaml`); CI generates README tables, `docs/results/*`, SVGs, cards, and `cases.json` |
| [`docs/results/`](docs/results) | Results from 43 projects, grouped by domain, with measurement scope and validation records |
| [`docs/`](docs) | [Methodology](docs/methodology.md), [the judge](docs/judge.md), [goal mode](docs/goal-mode.md), [running a task](docs/run-a-task.md), [lessons from four tasks](docs/lessons.md) |
| [`goal/`](goal) | Running one Codex, Claude Code or Antigravity `/goal` session on claw-orchestrator: the task scaffold, the sandbox, model access for each engine, run / status / steer / resume scripts and the final check, the watchdog, the brief for the formulating and supervising agent |
| [`numerics/`](numerics) | The equivalence component every task judge copies and freezes: recording, bitwise and tiered comparison, paired-seed trajectories, the task adapter base class, a self-test |
| [`skills/`](skills) | Nine skill cards read before choosing what to try: `train-opt-*` (profiling, measurement, action ladder, numerics validation, fusion patterns, FSDP multi-forward), `kernel-utilization-analysis` (SM coverage, launch-bound kernels, bandwidth against peak, repeated kernel chains, with a trace-analysis script) and `sglang-diffusion-*` (diffusion benchmarking and performance); plus 14 skills for Ascend NPUs in [`ascend-opt`](skills/ascend-opt) |
| [`tasks/`](tasks) | Per task: the `GOAL.md` the agent saw, the frozen judge code, archived judge records, supervision notes and the prep scripts |

## Community

<table>
<tr>
<td align="center" width="270"><img src="docs/assets/wechat-group.png" alt="WeChat group QR code" width="240"><br><sub>WeChat group · the QR code is refreshed weekly</sub></td>
<td valign="middle">Questions, ideas, or a run that went sideways? Join us on <a href="https://discord.gg/qE7u3j9xzg">Discord</a> or scan the QR code to join the WeChat group.<br><br>Bug reports, fixes and new cases are welcome as issues or pull requests: see <a href="CONTRIBUTING.md">CONTRIBUTING.md</a>.</td>
</tr>
</table>

## Acknowledgements

We thank the [SGLang](https://github.com/sgl-project/sglang) project. Part of the kernel-optimization skills in this repository are ported from SGLang: [`skills/sglang-diffusion-benchmark-profile`](skills/sglang-diffusion-benchmark-profile) and [`skills/sglang-diffusion-performance`](skills/sglang-diffusion-performance) are adapted from the skills in [`python/sglang/multimodal_gen/.agents/skills`](https://github.com/sgl-project/sglang/tree/main/python/sglang/multimodal_gen/.agents/skills), released under the Apache-2.0 license.

We also thank [Enderfga](https://github.com/Enderfga) for [claw-orchestrator](https://github.com/Enderfga/claw-orchestrator), which powers our goal-mode session orchestration.

We thank [NextTransformer](https://github.com/Interactive-Active-AI/NextTransformer) as well, whose README inspired the layout and style of our README.

## Citation

If you use ResearchBoost-Agent in your research or project, please cite:

```bibtex
@misc{researchboost2026infra,
  author = {{ResearchBoost Team}},
  title = {{ResearchBoost}: {RSI} starts with Infra},
  year = {2026},
  url = {https://ai4ai-for-anything.github.io/blog/}
}
```

If you use RSI-Infra Bench, please cite:

```bibtex
@misc{researchBoost_Agent_Team_RSI_Infra_Bench_2026,
  author = {{researchBoost-Agent Team}},
  title = {{RSI-Infra Bench Preview}},
  url = {https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/},
  year = {2026}
}
```

## License

Released under the [Apache-2.0 License](LICENSE).

## 🌟 Star History

[![Star History Chart](https://api.star-history.com/svg?repos=AI4AI-for-Anything/ResearchBoost-Agent&type=Date)](https://star-history.com/#AI4AI-for-Anything/ResearchBoost-Agent&Date)
