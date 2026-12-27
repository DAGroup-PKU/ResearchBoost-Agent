<div align="center">

<a href="https://ai4ai-for-anything.github.io/blog/"><img src="docs/assets/readme/banner-zh.jpg" alt="ResearchBoost-Agent: 用 AI 加速 AI 研究" width="100%"></a>

<h3>开源的 AI 训练加速 agent：自主分析、优化，<br>只保留通过固定评测验证的加速</h3>

<p>
<a href="https://ai4ai-for-anything.github.io/blog/"><img src="docs/assets/readme/button-blog-zh.png" alt="阅读项目 Blog" height="56"></a>
<a href="#已有结果"><img src="docs/assets/readme/button-results-zh.png" alt="查看全部结果" height="56"></a>
<a href="#快速开始"><img src="docs/assets/readme/button-quickstart-zh.png" alt="快速开始" height="56"></a>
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
<a href="#交流社区"><img alt="WeChat group" src="https://img.shields.io/badge/WeChat-group-07C160?style=flat-square&logo=wechat&logoColor=white"></a>
</p>

<a href="README.md">English</a> · <b>简体中文</b>

</div>

<br>

**同样的 GPU、同样的训练语义，研究迭代还能快多少？** ResearchBoost-Agent 从研究者日常使用的训练代码入手，用 AI 加快实验迭代。它自主分析性能瓶颈、实现优化，并按照预先固定的评测规则验证加速效果，让研究者在相同算力预算下开展更多实验。有希望加速的项目？[提交到 Wishlist](https://ai4ai-for-anything.github.io/#wishing-list)。

## 动态

- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-12-22** · **[LLaVA-OneVision-2.5](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5)** 已把 RBA 的训练加速合入上游（[LLaVA-OneVision-2.5#217](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5/pull/217)，来自 [@GONGSHUKAI](https://github.com/GONGSHUKAI)）：LLaVA-OV-2.5 4B 训练加速 **2.61×**，LLaVA-OV-2.5 35B-A3B MoE 训练加速 **2.53×**。
- <img src="https://img.shields.io/badge/采用-1BAF7A?style=flat-square" alt="采用" height="18"> **2026-12-03** · **[RSI-Infra Bench](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench)** 已被 MiniMax 官方采用，用于评估 **MiniMax M4** 的 RSI-Infra 能力。结果见[排行榜](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html)。
- <img src="https://img.shields.io/badge/发布-6250D6?style=flat-square" alt="发布" height="18"> **2026-11-30** · **[RBA 在昇腾 910C 上的训练加速](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/ascend)**：GLM-5.4 在 8 张 910C 上优化 10 小时，将 LLaVA-1.5-7B 微调速度提升至基线的 **6.84 倍**。[项目博客](https://ai4ai-for-anything.github.io/blog/ascend-910c/)对比了 910C 与 H200 上的优化结果。
- <img src="https://img.shields.io/badge/发布-6250D6?style=flat-square" alt="发布" height="18"> **2026-11-17** · **[RSI-Infra Bench](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench)** 预览版发布：8 个真实训练任务，每个 10 小时，由 RBA 的冻结评测程序判分。8 个模型的结果见[排行榜](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html)，它们差在哪里见[博客](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/)。

<details>
<summary>更早</summary>

- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-12-18** · **[MovieRoll](https://github.com/Tencent-Hunyuan/MovieRoll)** 已把借助 RBA 完成的消费级 GPU 推理加速合入上游（[`993e5d3`](https://github.com/Tencent-Hunyuan/MovieRoll/commit/993e5d3)，来自 [@yunyangge](https://github.com/yunyangge)）：单卡 RTX 5090 生成 1 分钟（1,441 帧，864×480）视频加速 **3.25×**（`553.9 → 170.2 s`），`8gb` 无分块档加速 **2.55×**（峰值显存 `7.13 GiB`）。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-11-29** · **[Faster-MetaQuery](https://github.com/RuiyangSi/Faster-MetaQuery)**，来自 [@RuiyangSi](https://github.com/RuiyangSi)：2 × NVIDIA B300 上 MetaQuery-B 文生图预训练（LLaVA-OneVision-0.5B + Sana-1.6B）加速 **2.62×**，统计评测通过（N1）。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-11-25** · **[Faster-State](https://github.com/YHDGD5/Faster-State)**，来自 [@YHDGD5](https://github.com/YHDGD5)：单张 A800 上 State（Arc Institute）在 Tahoe-100M 上的训练加速 **1.68×**。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-11-25** · **[Faster-VGGT](https://github.com/SuperFCR/Faster-VGGT)**，来自 [@SuperFCR](https://github.com/SuperFCR)：单张 A100 上 VGGT-1B 微调加速 **2.19×**（N2，峰值显存 −31.7%）/ **1.86×**（纯无损 N1）。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-11-25** · **[Faster-SuperMimic](https://github.com/hwbhwbhwb/Faster-SuperMimic)**，来自 [@hwbhwbhwb](https://github.com/hwbhwbhwb)：SuperMimic 世界模型 + BPTT 训练（40 段 LAFAN1）加速 **1.38×**，统计评测通过；2 万次迭代的完整训练与原版一致（基准回报 0.862，原版 0.860）。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-11-25** · **[G-STAR](https://github.com/DAGroup-PKU/G-STAR)** 是一个自回归文生图模型，用分组的离散 token 表示图像，压缩率 32× / 64×。它已把 RBA 的推理加速合进上游（[G-STAR#2](https://github.com/DAGroup-PKU/G-STAR/pull/2)）：单张 H200 上每张图，G-STAR-Pro-8B 配一步 refiner 加速 **6.18×**，配 52 步 refiner 加速 **2.73×**，G-STAR-Flash-1.7B 加速 **2.72×**，图像 code 逐位一致。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-11-24** · **[Faster-Wan22-VSA-MUSA](https://github.com/JoeyXuquant11/Faster-Wan22-VSA-MUSA)** 和 **[Faster-SANA-WM-MUSA](https://github.com/JoeyXuquant11/Faster-SANA-WM-MUSA)**，来自 [@JoeyXuquant11](https://github.com/JoeyXuquant11)：在摩尔线程 MTT S5000 上，Wan2.2-TI2V-5B + VSA 微调加速 **5.28×**，SANA-WM Stage-1 训练加速 **4.85×**，是**第一批 NVIDIA GPU 以外的案例**。感谢 [@JoeyXuquant11](https://github.com/JoeyXuquant11)！
- <img src="https://img.shields.io/badge/更新-0891B2?style=flat-square" alt="更新" height="18"> **2026-11-22** · **Gemini 4 Neon、Carbon 和 Hydrogen** 加入 [RSI-Infra Bench 排行榜](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html)，现有 13 个模型：Gemini 4 Neon 以 43.19 分排第一，高于 Claude Opus 5.5（40.00）；Hydrogen 和 Carbon 分列第四、第五。24 次运行的 trace 都在排行榜网站上。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-11-20** · **[SolarWM](https://github.com/Junchao-cs/SolarWM)** 已把 RBA 的 SolarWM-H3 训练加速合入上游（[SolarWM#25](https://github.com/Junchao-cs/SolarWM/pull/25)，来自 [@GONGSHUKAI](https://github.com/GONGSHUKAI)）：8 × Hopper GPU 上，Stage0.5 FM 加速 **1.85×**（`35.64 → 19.24 s`）、Stage1 TF-AnyFlow 加速 **2.12×**（`95.81 → 45.15 s`）、Stage2 SGF 加速 **1.88×**（`79.69 → 42.45 s`），通过三道统计等价验证与 38 项 CUDA 单元测试。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-11-09** · **[LLaVA-OneVision-2](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2)** 已把 RBA 的训练加速合入主分支（[LLaVA-OneVision-2#205](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2/pull/205)，来自 [@GONGSHUKAI](https://github.com/GONGSHUKAI)）：4B SFT 在 Blackwell / Hopper 上分别加速 **3.0×** / **2.2×**，MFU 从 11.6% / 22.1% 提升到 32.5% / 45.5%。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-11-07** · 与 NextTransformer 团队合作，RBA 的训练加速已合入 **[NextTransformer](https://github.com/Interactive-Active-AI/NextTransformer)**（[NextTransformer#26](https://github.com/Interactive-Active-AI/NextTransformer/pull/26)）：团队 8 卡复测每次更新加速 **1.38×**，与默认训练逐位一致。感谢 NextTransformer 团队！
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-11-07** · **[Original 3DGS 与 PIDG](docs/results/3d-reconstruction.md)**，来自 [@HaoqinHong](https://github.com/HaoqinHong)：单张 A800 上，三场景完整 3DGS 流程合计 **1.13×**，PIDG 光流模块组 **4.17×**。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-11-07** · **[Faster-Protenix](https://github.com/micky-li-hd/Faster-Protenix)**，来自 [@micky-li-hd](https://github.com/micky-li-hd)：Protenix 2.0.0 训练在固定的 128 次更新上加速 **1.55×**，经人工复核验证。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-11-06** · **[Faster-FermiNet](https://github.com/sen-ye/faster-ferminet)**，来自 [@sen-ye](https://github.com/sen-ye)：FermiNet 全电子训练（Fe / Kr / Cd / Xe）加速 **1.25×**。
- <img src="https://img.shields.io/badge/功能-2A78D6?style=flat-square" alt="功能" height="18"> **2026-11-05** · 轻量化 check：统计检查改为单种子 3σ，agent 自己的 `check` 只计时一次候选版本、与固定的基线计时比较，“基线 → 候选版本 → 基线”计时留给最终评测。每次 check 更快，一次运行中更多时间用于优化（[check 模式](docs/judge.md#check-modes)）。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-11-05** · **[OpenWAM](https://github.com/OpenWAM-Official/OpenWAM)** 已把 RBA 的训练加速合入上游（[OpenWAM#58](https://github.com/OpenWAM-Official/OpenWAM/pull/58)，来自 [@GONGSHUKAI](https://github.com/GONGSHUKAI)）：OpenWAM-α 微调在 7 个 SFT 基准上加速 **2.54–2.77×**。
- <img src="https://img.shields.io/badge/技能-8C0000?style=flat-square" alt="技能" height="18"> **2026-11-01** · 新增技能文档 [`kernel-utilization-analysis`](skills/kernel-utilization-analysis)：SM 占用、受启动开销限制的内核、实际带宽与峰值之比成为标准的性能分析步骤（[#8](https://github.com/DAGroup-PKU/ResearchBoost-Agent/pull/8)）。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-11-01** · **[Faster-ProteinMPNN](https://github.com/micky-li-hd/Faster-ProteinMPNN)**，来自 [@micky-li-hd](https://github.com/micky-li-hd)：ProteinMPNN 训练加速 **2.25×**，第一个 AI for Science 案例。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-10-30** · **[Faster-MiniMax-H3](https://github.com/2018cx/Faster-MiniMax-H3)**，来自 [@2018cx](https://github.com/2018cx)：MiniMax-H3 LoRA 微调加速 **1.86×**。
- <img src="https://img.shields.io/badge/功能-2A78D6?style=flat-square" alt="功能" height="18"> **2026-10-30** · 大模型支持：数值记录器逐步释放张量，沙箱可把共享路径设为只读，并支持后台运行（[#6](https://github.com/DAGroup-PKU/ResearchBoost-Agent/pull/6)）。
- <img src="https://img.shields.io/badge/社区-1BAF7A?style=flat-square" alt="社区" height="18"> **2026-10-29** · **[Faster-NanoChat](https://github.com/AI4AI-for-Anything/Faster-NanoChat)** 和 **[Faster-LLM2Vec](https://github.com/AI4AI-for-Anything/Faster-LLM2Vec)**，来自 [@Bool1020](https://github.com/Bool1020)。案例提交向所有人开放，见[贡献案例](#贡献案例)。
- <img src="https://img.shields.io/badge/功能-2A78D6?style=flat-square" alt="功能" height="18"> **2026-10-28** · 快速开始把整个流程交给编程 agent：粘贴一段话即可，无需填写任何内容（[#4](https://github.com/DAGroup-PKU/ResearchBoost-Agent/pull/4)）。
- <img src="https://img.shields.io/badge/发布-6250D6?style=flat-square" alt="发布" height="18"> **2026-10-19** · ResearchBoost-Agent 开源。

</details>

## 快速开始

在 Linux GPU 主机上打开 **Claude Code**、**Codex** 或 **Antigravity（`agy`）**（在你的训练仓库里或空文件夹里均可），粘贴：

```text
用 ResearchBoost-Agent（https://github.com/DAGroup-PKU/ResearchBoost-Agent）加速我的训练。
把它克隆到我的仓库之外，从 goal/templates/FORMULATOR_BRIEF.md 第 0.5 节开始执行。
```

不需要填写任何内容。agent 会先查看环境（当前仓库、GPU、磁盘空间），只询问需要你决定的事项（训练命令、GPU、精度与目标加速比），其余由它自动完成：安装并启动 [claw-orchestrator](https://github.com/Enderfga/claw-orchestrator)，搭建并验证冻结评测，在沙箱内执行优化循环，最后报告经验证的加速比。

<details>
<summary>Codex 提问表单与复现内置任务</summary>

- Codex 用 `codex --enable default_mode_request_user_input` 启动时会弹出提问表单；不加该参数时，agent 会在一条消息里问同样的问题。
- 主机装有 [bubblewrap](https://github.com/containers/bubblewrap) 时用它隔离负责优化的 agent；没有时也能运行，评测程序由哈希校验保护。
- 复现本仓库中的任务（例如 `tasks/dmd2`）：

```text
用 ResearchBoost-Agent（https://github.com/DAGroup-PKU/ResearchBoost-Agent）复现它的任务 tasks/dmd2。
克隆它，按 docs/run-a-task.md 执行；用哪些 GPU、在哪个工作目录，先查看主机情况再列出选项问我。
```

</details>

## 亮点

<a href="#已有结果"><img src="docs/assets/readme/card-results-zh.png" alt="最高 14.71× 加速，覆盖八个研究领域：43 个项目，每个都与自身的基线对比。" width="100%"></a>

<a href="#快速开始"><img src="docs/assets/readme/card-prompt-zh.png" alt="在 Codex 或 Claude Code 里粘贴一段话；agent 自己找到代码，只问需要你决定的事，其余全部自己完成。" width="100%"></a>

<a href="#评测"><img src="docs/assets/readme/card-judge-zh.png" alt="评测固定并记录哈希，只保留与基线逐位一致、或差异不超过基线自身随机种子波动的改动。" width="100%"></a>

<a href="docs/goal-mode.md"><img src="docs/assets/readme/card-loop-zh.png" alt="一个 /goal 会话在沙箱里每轮攻克一个瓶颈，参考 9 份技能文档，由外部监督。" width="100%"></a>

## 已有结果

<a href="https://ai4ai-for-anything.github.io/#research"><img src="docs/figures/results-overview.zh-CN.svg" alt="精选 18 / 43 个项目按相对自身基线的加速比排名，从 9.59×（Motus）到 1.26×（NanoChat），优先展示合入上游与 RSI-Infra Bench 标杆案例" width="100%"></a>

<img src="docs/figures/results-time.zh-CN.svg" alt="6 个项目的基线与优化后耗时对比，例如 Motus 微调每次迭代从 7.47 s 降到 0.78 s，RoboTwin 完整评测从 73.5 h 降到 16.8 h" width="100%">

在 **[官网交互式排行榜 ↗](https://ai4ai-for-anything.github.io/#research)** 按**领域、类别、芯片生态与验证等级（N0 / N1 / N2）**浏览全部 **43 个项目**，或展开下方各领域表格。

<!-- BEGIN:RESULTS_TABLES -->
<details>
<summary><strong>语言模型</strong> · 4 个项目 — NanoChat, YOCO, LLM2Vec, NextTransformer</summary>

| 项目 | 工作负载 | 加速比 |
|---|---|---:|
| [Faster-NanoChat](https://github.com/AI4AI-for-Anything/Faster-NanoChat)（[@Bool1020](https://github.com/Bool1020) 贡献） | D24 预训练（Tensorwise FP8） | **1.26×** ([bench 成绩](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-nanochat-gneon.html)) · 作者报告 1.20× |
| [Faster-YOCO](https://github.com/AI4AI-for-Anything/Faster-YOCO) | YOCO-3B 预训练 | **2.68×** ([bench 成绩](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-yoco-opus.html)) · 公开代码 2.12× |
| [Faster-LLM2Vec](https://github.com/AI4AI-for-Anything/Faster-LLM2Vec)（[@Bool1020](https://github.com/Bool1020) 贡献） | Mistral-7B · BF16 LoRA；MNTP / SimCSE（独立阶段） | **1.2900× / 1.6009×** |
| [Faster-NextTransformer](https://github.com/kaikai23/Faster-NextTransformer)（[@kaikai23](https://github.com/kaikai23) 贡献）（已合入上游 [NextTransformer#121](https://github.com/Interactive-Active-AI/NextTransformer/pull/121)） | NextTransformer `dense_full`（1.356B）· 32 × H100 BF16 预训练 | **1.29×** |

[实验设置与验证记录（英文） →](docs/results/llm.md)

</details>

<details>
<summary><strong>多模态模型</strong> · 7 个项目 — LLaVA, BAGEL, R3, LLaVA-OneVision-2, LLaVA-OV-2.5, MetaQuery, Qwen3-VL</summary>

| 项目 | 工作负载 | 加速比 |
|---|---|---:|
| [Faster-LLaVA](https://github.com/AI4AI-for-Anything/Faster-LLaVA) | LLaVA-1.5-7B 第二阶段微调 | **3.12×** ([bench 成绩](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-llava-gneon.html)) · 公开代码 2.39× |
| [Faster-BAGEL](https://github.com/AI4AI-for-Anything/Faster-BAGEL) | BAGEL-7B-MoT 监督微调 | **2.50×** ([bench 成绩](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-bagel_sft-gneon.html)) · 公开代码 1.82× |
| [Faster-R3](https://github.com/AI4AI-for-Anything/Faster-R3) | BAGEL-7B-MoT Tree-RL | **2.41×** ([bench 成绩](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-r3-opus.html)) · 公开代码 2.08× |
| [LLaVA-OneVision-2](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2#training-acceleration)（[@GONGSHUKAI](https://github.com/GONGSHUKAI) 贡献） | 4B 监督微调 · 一个 epoch · 已合入上游 | **2.2–3.0×** |
| [LLaVA-OneVision-2.5](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5#training-acceleration)（[@GONGSHUKAI](https://github.com/GONGSHUKAI) 贡献） | 4B 稠密（131k）与 35B-A3B MoE（102k）监督微调 · 已合入上游 | 基准 **2.53–2.61×** · 1k-iter 端到端 **2.37–2.55×** |
| [Faster-MetaQuery](https://github.com/RuiyangSi/Faster-MetaQuery)（[@RuiyangSi](https://github.com/RuiyangSi) 贡献） | MetaQuery-B 文生图预训练 · LLaVA-OV-0.5B + Sana-1.6B | **2.62×** |
| [Faster-qwen3vl](https://github.com/Lau-pq/Faster-qwen3vl)（[@Lau-pq](https://github.com/Lau-pq) 贡献） | 在 ALLaVA 上对 Qwen3-VL-2B-Instruct 进行全参数监督微调 | **11.05×** |

[实验设置与验证记录（英文） →](docs/results/multimodal.md)

</details>

<details>
<summary><strong>图像生成</strong> · 4 个项目 — G-STAR, RAE, DMD2, JiT</summary>

| 项目 | 工作负载 | 加速比 |
|---|---|---:|
| [G-STAR](https://github.com/DAGroup-PKU/G-STAR)（已合进上游） | 文生图推理 · Pro-8B 配一步 / 52 步 refiner，Flash-1.7B | **2.72–6.18×** |
| [Faster-RAE](https://github.com/AI4AI-for-Anything/Faster-RAE) | Stage-1 解码器 + GAN 训练 | **5.41×** |
| [Faster-DMD](https://github.com/AI4AI-for-Anything/Faster-DMD) | SD1.5 一步蒸馏 + GAN | **1.67×** |
| [Faster-JiT](https://github.com/AI4AI-for-Anything/Faster-JiT) | JiT-B/16 ImageNet 256 训练 | **1.56×** |

[实验设置与验证记录（英文） →](docs/results/image-generation.md)

</details>

<details>
<summary><strong>视频生成</strong> · 7 个项目 — Wan2.2-VSA, SANA-WM, MovieRoll, SolarWM-H3, Self-Forcing, ForgeWM, MiniMax-H3</summary>

| 项目 | 工作负载 | 加速比 |
|---|---|---:|
| [Faster-Wan22-VSA-MUSA](https://github.com/JoeyXuquant11/Faster-Wan22-VSA-MUSA)（[@JoeyXuquant11](https://github.com/JoeyXuquant11) 贡献） | Wan2.2-TI2V-5B + VSA 全量微调 · 8× MTT S5000 | **5.28×** |
| [Faster-SANA-WM-MUSA](https://github.com/JoeyXuquant11/Faster-SANA-WM-MUSA)（[@JoeyXuquant11](https://github.com/JoeyXuquant11) 贡献） | SANA-WM Stage-1 双向 720p FSDP2 · 4× MTT S5000 | **4.85×** |
| [MovieRoll](https://github.com/Tencent-Hunyuan/MovieRoll#int8-8gb)（[@yunyangge](https://github.com/yunyangge) 贡献） | MovieRoll-Distilled 1 分钟（1,441 帧，864×480 @ 24fps）视频生成推理 · 已合入上游 | **3.25×**（`32gb`）/ **2.55×**（`8gb`，7.13 GiB） |
| [SolarWM-H3](https://github.com/Junchao-cs/SolarWM)（[@GONGSHUKAI](https://github.com/GONGSHUKAI) 贡献） | MiniMax-H3 33B 世界模型 · Stage0.5 FM / Stage1 TF-AnyFlow / Stage2 SGF · 已合入上游 | **1.85× / 2.12× / 1.88×**（Stage0.5 / Stage1 / Stage2） |
| [Faster-SelfForcing](https://github.com/AI4AI-for-Anything/Faster-SelfForcing) | 视频 DMD 训练 | **2.08×** |
| [Faster-ForgeWM](https://github.com/asdfo123/Faster-ForgeWM)（[@asdfo123](https://github.com/asdfo123) 贡献）· [DMD](https://github.com/asdfo123/Faster-ForgeWM-DMD) | Wan2.1-1.3B + ActionModule · Stage-1 TF（2× H20）/ Stage-3 DMD（4× H20） | **2.01× / 2.06×** |
| [Faster-MiniMax-H3](https://github.com/2018cx/Faster-MiniMax-H3)（[@2018cx](https://github.com/2018cx) 贡献） | MiniMax-H3 FL2VA · BF16 LoRA / ZeRO-3 | **1.8570×** |

[实验设置与验证记录（英文） →](docs/results/video-generation.md)

</details>

<details>
<summary><strong>具身智能</strong> · 6 个项目 — RoboTwin, Motus, FastWAM, OpenWAM, SuperMimic, RLinf</summary>

| 项目 | 工作负载 | 加速比 |
|---|---|---:|
| [Faster-RoboTwin](https://github.com/AI4AI-for-Anything/Faster-RoboTwin) | RoboTwin 2.0 π0.5 策略评测 | **4.38×**（估算） |
| [Faster-Motus](https://github.com/AI4AI-for-Anything/Faster-Motus) | RoboTwin 2.0 微调 | **9.59×** |
| [Faster-FastWAM](https://github.com/AI4AI-for-Anything/Faster-FastWAM) | FastWAM-LIBERO 训练 | **3.46×** |
| [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM#training-acceleration)（[@GONGSHUKAI](https://github.com/GONGSHUKAI) 贡献） | OpenWAM-α 微调 · 7 个 SFT 基准 · 已合入上游 | **2.54–2.77×** |
| [Faster-SuperMimic](https://github.com/hwbhwbhwb/Faster-SuperMimic)（[@hwbhwbhwb](https://github.com/hwbhwbhwb) 贡献） | SuperMimic 世界模型 + BPTT 训练 · 40 段 LAFAN1 | **1.38×** |
| [Faster-RLinf](https://github.com/xiwen1/faster-rlinf)（[@xiwen1](https://github.com/xiwen1) 贡献） | RLinf 具身强化学习训练 · π0.5、GR00T N1.5、OpenVLA-OFT（LIBERO） | **1.57–2.18×** |

[实验设置与验证记录（英文） →](docs/results/embodied-ai.md)

</details>

<details>
<summary><strong>AI for Science</strong> · 4 个项目 — ProteinMPNN, Protenix, FermiNet, State</summary>

| 项目 | 工作负载 | 加速比 |
|---|---|---:|
| [Faster-ProteinMPNN](https://github.com/micky-li-hd/Faster-ProteinMPNN)（[@micky-li-hd](https://github.com/micky-li-hd) 贡献） | ProteinMPNN v_48_020 训练（完整公开数据集） | **2.25×** |
| [Faster-Protenix](https://github.com/micky-li-hd/Faster-Protenix)（[@micky-li-hd](https://github.com/micky-li-hd) 贡献） | Protenix 2.0.0 训练 · 128 次更新 · crop 384 | **1.55×** |
| [Faster-FermiNet](https://github.com/sen-ye/faster-ferminet)（[@sen-ye](https://github.com/sen-ye) 贡献） | Fe / Kr / Cd / Xe 全电子训练 · KFAC，每卡 1024 walkers | **1.25×** |
| [Faster-State](https://github.com/YHDGD5/Faster-State)（[@YHDGD5](https://github.com/YHDGD5) 贡献） | State 状态转移模型 · Tahoe-100M 单步训练 | **1.68×** |

[实验设置与验证记录（英文） →](docs/results/ai4s.md)

</details>

<details>
<summary><strong>三维重建</strong> · 5 个项目 — 3DGS, Original 3DGS, PIDG, VGGT, 4DGaussians</summary>

| 项目 | 工作负载 | 加速比 |
|---|---|---:|
| [3DGS](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-3dgs-opus.html) | Tanks & Temples truck · 完整 30,000 次训练迭代，基线为上游代码加其加速版光栅化器 | **5.82×**（[bench 成绩](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-3dgs-opus.html)） |
| [Original 3DGS](https://github.com/HaoqinHong/Physics-Informed-Deformable-Gaussian-Splatting-ResearchBoost)（[@HaoqinHong](https://github.com/HaoqinHong) 贡献） | Mip-NeRF360 · bonsai / bicycle / garden · 完整 30000 步原生流程 | 合计 **1.13×**；分场景 **1.07–1.29×** |
| [PIDG](https://github.com/HaoqinHong/Physics-Informed-Deformable-Gaussian-Splatting-ResearchBoost)（[@HaoqinHong](https://github.com/HaoqinHong) 贡献） | dry_ice · 光流模块组 | **4.17×** |
| [Faster-VGGT](https://github.com/SuperFCR/Faster-VGGT)（[@SuperFCR](https://github.com/SuperFCR) 贡献） | VGGT-1B 微调 · Virtual KITTI 2.0.3 | **2.19×**（N2）/ **1.86×**（N1） |
| [Faster-4DGaussians](https://github.com/Tzy010822/Faster-4DGaussians)（[@Tzy010822](https://github.com/Tzy010822) 贡献） | 4DGaussians 训练 · D-NeRF（`bouncingballs` / `lego`，N2）与 HyperNeRF（裁判范围外） | 稳态 **14.71×**（全程端到端 `~9.4–11.0×`） |

[实验设置、画质与验证记录（英文） →](docs/results/3d-reconstruction.md)

</details>

<details>
<summary><strong>计算机视觉</strong> · 6 个项目 — TransMorph, M3D-CLIP, fastMRI, RF-DETR-Seg, CoTracker3, nnU-Net</summary>

| 项目 | 工作负载 | 加速比 |
|---|---|---:|
| [Faster-TransMorph](https://github.com/cai114514/Faster-TransMorph)（[@cai114514](https://github.com/cai114514) 贡献） | TransMorph 在 IXI 上的 3D 脑部 MRI 形变配准训练（N2） | **7.28×**（相对正常 FP32-NCC 基线 4.39×；完整 E2E 5.87×） |
| [Faster-M3D-CLIP](https://github.com/cai114514/Faster-M3D-CLIP)（[@cai114514](https://github.com/cai114514) 贡献） | M3D-CLIP 在 M3D-Cap 上的 3D CT-报告对比预训练（BF16，bs=8） | **4.26×** |
| [Faster-fastMRI](https://github.com/cai114514/Faster-fastMRI)（[@cai114514](https://github.com/cai114514) 贡献） | E2E-VarNet 在 Stanford-Knee-3D-FSE 上的多线圈膝关节 MRI 重建训练 | **3.63×** |
| [Faster-RF-DETR-Seg](https://github.com/moonight3547/Faster-RF-DETR-Seg-RBA)（[@moonight3547](https://github.com/moonight3547) 贡献） | RFDETRSegLarge 在 COCO 2017 上的检测与实例分割训练 | **3.16×** |
| [Faster-CoTracker3](https://github.com/moonight3547/Faster-CoTracker3-RBA)（[@moonight3547](https://github.com/moonight3547) 贡献） | CoTracker3 Offline 在 Kubric 上的点跟踪训练 | **3.07×** |
| [Faster-nnUNet](https://github.com/cai114514/Faster-nnUNet)（[@cai114514](https://github.com/cai114514) 贡献） | nnU-Net v2 3d_fullres 在 MSD Spleen 上的医学图像分割训练 | **1.42×** |

[实验设置与验证记录（英文） →](docs/results/computer-vision.md)

</details>
<!-- END:RESULTS_TABLES -->

[完整结果索引（英文） →](docs/results/README.md) · [交互式官网 ↗](https://ai4ai-for-anything.github.io/#research) · [贡献你的结果 →](#贡献案例)

## RSI-Infra Bench

<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench"><img src="docs/assets/readme/bench-banner-en.jpg" alt="RSI-Infra Bench：agent 能让真实训练快多少？" width="100%"></a>

把 RBA 的冻结评测程序变成考 agent 本身的基准。**[RSI-Infra Bench](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench)** 给编码 agent 一个真实训练任务、1–4 张 Hopper GPU 和 10 小时，评测程序只接受训练不变、速度更快的改动。预览版有 8 道题、23 个模型，基于 [Harbor](https://pypi.org/project/harbor/0.24.0/) 运行。

<a href="https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html"><img src="docs/assets/readme/bench-leaderboard-en.png" alt="RSI-Infra Bench 预览版综合分数（ECI；Claude Opus 5.5 = 40，Kimi k3.1-pro = 10）：Gemini 4 Neon 43.22, Gemini 4 Helium 41.16, Claude Opus 5.5 40.00, Claude Sonnet 5.5 36.57, GPT-6.3 Astra 35.19, Gemini 4 Hydrogen 32.07, Gemini 4 Carbon 32.02, GPT-6.2 Astra 28.58, DeepSeek V4.1 Flash-1214 26.53, Kimi K3.2-Flash 24.02, MiniMax M4 22.66, GPT-6.2 Sol 22.40, GLM-5.4 20.85, MiniMax M3.1 Flash 20.66, Claude Haiku 5.5 19.87, Qwen4-Max 15.48, Step-5 Preview 14.62, DeepSeek V4.1 Flash-1017 14.24, GLM-5.3 13.80, GPT-6 Astra (suspected nerf) 13.48, Qwen4-35B-A3B 11.25, Kimi k3.1-pro 10.00, Hy4 2.27" width="100%"></a>

<a href="https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html#pareto"><img src="docs/assets/readme/bench-pareto.svg" alt="RSI-Infra Bench 综合分数与 API 费用的帕累托前沿，Kimi K3.2-Flash 得分 24.02，费用 26 美元" width="100%"></a>

<p align="center">
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench"><img src="docs/assets/readme/button-bench-run-zh.png" alt="基准与运行方法（英文）" height="56"></a>
<a href="https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html"><img src="docs/assets/readme/button-bench-board-zh.png" alt="排行榜与 trace" height="56"></a>
<a href="https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/"><img src="docs/assets/readme/button-bench-blog-zh.png" alt="博客" height="56"></a>
</p>

## 工作原理

### 运行流程

<img src="docs/assets/readme/run-zh.png" alt="一次运行分三个阶段：第一轮之前定义任务并固定评测；goal 模式下，一个 /goal 会话在 bubblewrap 沙箱中循环分析、修改、计时、评测和记录，由 claw-orchestrator 运行、监督者在外部观察；验收时，最终评测要求通过、达到目标加速比且评测文件未改动，再用端到端运行确认" width="100%">

1. **定义并固定。** 任务负责人先明确必须保持不变的设置：上游训练工作负载、每张 GPU 的负载、基线数值精度和训练计算逻辑。负责准备任务的 agent 搭建评测程序（`bench/` 和一份固定版本的 [`numerics/`](numerics)），记录两次基线并确认逐位一致，固定基线在不同随机种子之间的标准差 σ，用已知有问题的候选版本验证各项检查都能拒绝错误，然后记录评测哈希、编写 `GOAL.md`。准备过程的材料对负责优化的 agent 不可见，评测本身对它只读。
2. **goal 模式。** 在 bubblewrap 沙箱内，为一个 Codex、Claude Code 或 Antigravity 的 `/goal` 会话提供工作区、分配的 GPU 和技能文档，评测目录只读。每轮先分析当前最佳版本的性能，再优化一个瓶颈，并用配置开关控制是否启用；用 `bench.py time` 计时，达到目标后运行 `bench.py check`，最后把本轮结果（包括失败的轮次）写入 `WORK_LOG.md`。会话由 [claw-orchestrator](https://github.com/Enderfga/claw-orchestrator) 运行：主机重启或模型接口达到用量上限后，它会接回同一个会话继续；agent 停下后，由它亲自运行最终评测。监督者在沙箱外观察，只针对规则执行和事实核对进行干预，不指导优化方向。详见 [docs/goal-mode.md](docs/goal-mode.md)。
3. **验收。** 最终评测是唯一的结论：`bench.py check --final` 必须通过，加速比必须达到 `GOAL.md` 中的目标，所有评测文件以及运行最终评测的脚本必须与启动时逐字节一致。最终评测失败时，结果会退回同一会话，再给一次修复机会。通过后，再用实际的端到端训练或评测确认结果。

### 评测

候选版本必须通过预先固定的评测。评测依次执行以下检查；某项检查失败后，不再继续：

0. **结构检查**：通过 AST 比对确认评测所调用的训练入口未被修改；数据加载结果逐位一致；训练阶段、调用次数、随机数状态指纹、学习率和跨进程同步等要求精确匹配的项目全部一致。
1. **性能检查**：agent 自己运行的检查只计时一次候选版本，与任务准备时固定的基线计时比较；最终检查由 harness 运行，按“基线 → 候选版本 → 基线”的顺序在独立进程中分别计时。加速比若不超过 `max(1.02, 1 + 2 × 基线计时的相对差异)`，则判定为无性能收益（`no_benefit`），不再进行数值精度检查。
2. **逐位一致性检查**：在确定性的短序列测试中，如果记录的全部张量与基线逐位一致，则通过评测。
3. **统计检查**：如果未达到逐位一致，则用第一个固定的随机种子各跑一条基线和候选版本的配对训练轨迹。每个终点指标与基线的偏差必须在 3σ 以内，σ 是基线在不同随机种子下该指标的标准差，在评测任何候选版本之前固定。

评测程序在优化开始前固定，并记录哈希用于校验，后续不因候选结果而放宽评测规则。详见 [docs/judge.md](docs/judge.md)。

## 贡献案例

用 ResearchBoost-Agent 跑出了结果？欢迎加入[已有结果](#已有结果)。

<img src="docs/assets/readme/contribute-zh.png" alt="贡献案例四步：在自己的代码上运行快速开始，按模板提交 case，我们对照评测审核，PR 合并后结果加入已有结果，你成为 contributor" width="100%">

1. 在你自己的训练代码上跑一遍[快速开始](#快速开始)。
2. 如果加速比不错，或者优化过程有值得分享的轨迹，按 [case 提交模板](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/new?template=case-submission.yml)开一个 issue（表单为英文）。
3. 审核通过后，提一个只新增单个文件 `cases/<your-project>.yaml` 的 pull request；合入后 CI 会自动更新中英文 README 表格、领域报告、SVG 与卡片。
4. PR 合并后，你会出现在本仓库的 contributors 中。

审核标准和 PR 格式见 [CONTRIBUTING.md](CONTRIBUTING.md)（英文）。如果是希望我们帮你加速某个项目，请提交到 [Wishlist](https://ai4ai-for-anything.github.io/#wishing-list)。

## 创建新任务

快速开始中的那段话会让 agent 完成这些工作。手动操作时：先阅读 [AGENTS.md](AGENTS.md) 和 [docs/methodology.md](docs/methodology.md)，用 [`goal/init_task.sh`](goal/init_task.sh) 建好任务目录，再将 [`goal/templates/FORMULATOR_BRIEF.md`](goal/templates/FORMULATOR_BRIEF.md) 交给负责准备任务的 agent。以 [`tasks/dmd2`](tasks/dmd2) 为模板，准备任务说明 `GOAL.md`、提供 `check` / `time` / `profile` 命令的评测目录 `bench/`、对接 [`numerics/`](numerics) 的任务适配器，以及用于重建环境和固定基线的准备脚本。

## 目录

| 路径 | 内容 |
|---|---|
| [`cases/`](cases) | 全部 43 个案例的单一数据源（`cases/<slug>.yaml`），CI 自动生成中英文 README 表格、`docs/results/*`、SVG、卡片与 `cases.json` |
| [`docs/results/`](docs/results) | 43 个项目的分类报告、测量范围与验证记录（英文） |
| [`docs/`](docs) | 英文文档：[方法](docs/methodology.md)、[评测](docs/judge.md)、[goal 模式](docs/goal-mode.md)、[任务运行指南](docs/run-a-task.md)、[四个任务的经验](docs/lessons.md) |
| [`goal/`](goal) | 在 claw-orchestrator 上运行 Codex、Claude Code 或 Antigravity `/goal` 会话的工具：建任务目录的脚本、沙箱、各引擎的模型访问配置、启动 / 查看状态 / 发送提醒 / 恢复运行的脚本和最终评测、监控脚本，以及任务准备和监督 agent 的说明 |
| [`numerics/`](numerics) | 各任务评测复制并固定版本的数值等价性检查组件：数据记录、逐位和分级比对、配对随机种子的训练轨迹比对、任务适配器基类及自测 |
| [`skills/`](skills) | 选择优化方向前阅读的 9 份技能文档：`train-opt-*`（性能分析、计时、分阶段优化步骤、数值验证、算子融合方法、FSDP 多次前向计算）、`kernel-utilization-analysis`（SM 占用、受启动开销限制的内核、实际带宽与峰值之比、重复出现的小内核链，附 trace 分析脚本）和 `sglang-diffusion-*`（扩散模型的性能测试与优化方法）；另有 14 份昇腾 NPU 技能文档，见 [`ascend-opt`](skills/ascend-opt) |
| [`tasks/`](tasks) | 各任务的材料：agent 使用的 `GOAL.md`、固定版本的评测代码、评测结果存档、监督记录和准备脚本 |

## 交流社区

<table>
<tr>
<td align="center" width="270"><img src="docs/assets/wechat-group.png" alt="微信群二维码" width="240"><br><sub>微信群 · 二维码每周更新</sub></td>
<td valign="middle">有问题、想法，或者运行遇到了意外？欢迎加入 <a href="https://discord.gg/qE7u3j9xzg">Discord</a>，或扫码加入微信群。<br><br>也欢迎通过 issue 或 pull request 报告问题、提交修复和新案例，见 <a href="CONTRIBUTING.md">CONTRIBUTING.md</a>（英文）。</td>
</tr>
</table>

## 致谢

感谢 [SGLang](https://github.com/sgl-project/sglang) 项目。本仓库的部分计算内核优化技能文档移植自 SGLang：[`skills/sglang-diffusion-benchmark-profile`](skills/sglang-diffusion-benchmark-profile) 和 [`skills/sglang-diffusion-performance`](skills/sglang-diffusion-performance) 改编自 [`python/sglang/multimodal_gen/.agents/skills`](https://github.com/sgl-project/sglang/tree/main/python/sglang/multimodal_gen/.agents/skills) 中的技能文档，这些文档采用 Apache-2.0 许可证。

同时感谢 [Enderfga](https://github.com/Enderfga) 开发的 [claw-orchestrator](https://github.com/Enderfga/claw-orchestrator)，为我们的 goal 模式提供会话编排支持。

感谢 [NextTransformer](https://github.com/Interactive-Active-AI/NextTransformer)，本 README 的版式和风格参考了它的主页设计。

## 引用

如果你在研究中使用了 ResearchBoost-Agent，请引用：

```bibtex
@misc{researchboost2026infra,
  author = {{ResearchBoost Team}},
  title = {{ResearchBoost}: {RSI} starts with Infra},
  year = {2026},
  url = {https://ai4ai-for-anything.github.io/blog/}
}
```

## 许可证

本仓库基于 [Apache-2.0 License](LICENSE) 开源。

## 🌟 Star History

[![Star History Chart](https://api.star-history.com/svg?repos=AI4AI-for-Anything/ResearchBoost-Agent&type=Date)](https://star-history.com/#AI4AI-for-Anything/ResearchBoost-Agent&Date)
