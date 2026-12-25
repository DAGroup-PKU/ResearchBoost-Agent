<div align="center">

<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent"><img src="docs/assets/readme/banner-en.jpg" alt="RSI-Infra Bench: how much faster can an agent make real training?" width="100%"></a>

<h3>Eight training-speed tasks for coding agents on Harbor,<br>scored by a frozen judge that accepts only the same training, faster</h3>

<p>
<a href="#leaderboard"><img src="docs/assets/readme/button-leaderboard-en.png" alt="Leaderboard" height="48"></a>
<a href="https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/"><img src="docs/assets/readme/button-blog-en.png" alt="Blog post" height="48"></a>
<a href="#how-to-run"><img src="docs/assets/readme/button-run-en.png" alt="How to run" height="48"></a>
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/main"><img src="docs/assets/readme/button-agent-en.png" alt="RBA Home" height="48"></a>
</p>

<p>
<a href="https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html"><img alt="Leaderboard" src="https://img.shields.io/badge/leaderboard-live-8C0000?style=flat-square"></a>
<a href="docs/eval-protocol.md"><img alt="Eight tasks" src="https://img.shields.io/badge/tasks-8-0891B2?style=flat-square"></a>
<a href="https://pypi.org/project/harbor/0.24.0/"><img alt="Harbor 0.24" src="https://img.shields.io/badge/Harbor-0.24.0-7C3AED?style=flat-square"></a>
<a href="docs/how-to-run.md#hardware"><img alt="Hopper and L20X GPUs" src="https://img.shields.io/badge/GPUs-Hopper%20%7C%20L20X-2A78D6?style=flat-square"></a>
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent"><img alt="GitHub stars" src="https://img.shields.io/github/stars/DAGroup-PKU/ResearchBoost-Agent?style=flat-square&logo=github&color=241B1C"></a>
<a href="https://discord.gg/5k7Rr9hut"><img alt="Discord" src="https://img.shields.io/badge/Discord-join-5865F2?style=flat-square&logo=discord&logoColor=white"></a>
</p>

</div>

<br>

## News

- <img src="https://img.shields.io/badge/UPDATE-0891B2?style=flat-square" alt="UPDATE" height="18"> **2026-12-23** · **Kimi K3.2-Flash** (#10) joins the [leaderboard](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html), now 23 models.
- <img src="https://img.shields.io/badge/UPDATE-0891B2?style=flat-square" alt="UPDATE" height="18"> **2026-12-21** · **Qwen4-35B-A3B** (#20) joins the [leaderboard](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html), now 22 models.
- <img src="https://img.shields.io/badge/UPDATE-0891B2?style=flat-square" alt="UPDATE" height="18"> **2026-12-20** · **Gemini 4 Helium** (#2) joins the [leaderboard](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html), now 21 models.
- <img src="https://img.shields.io/badge/UPDATE-0891B2?style=flat-square" alt="UPDATE" height="18"> **2026-12-16** · **DeepSeek V4.1 Flash-1214** (#8) joins the [leaderboard](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html), now 20 models.
- <img src="https://img.shields.io/badge/UPDATE-0891B2?style=flat-square" alt="UPDATE" height="18"> **2026-12-13** · **GPT-6.3 Astra** (#4) joins the [leaderboard](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html), now 19 models.
- <img src="https://img.shields.io/badge/UPDATE-0891B2?style=flat-square" alt="UPDATE" height="18"> **2026-12-03** · **MiniMax M4** (#7) joins the [leaderboard](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html), now 18 models. **RSI-Infra Bench** has also been officially adopted by MiniMax to evaluate **MiniMax M4**'s RSI-Infra capability.
- <img src="https://img.shields.io/badge/UPDATE-0891B2?style=flat-square" alt="UPDATE" height="18"> **2026-11-25** · **GLM-5.4** (#9) joins the [leaderboard](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html), now 17 models.
- <img src="https://img.shields.io/badge/UPDATE-0891B2?style=flat-square" alt="UPDATE" height="18"> **2026-11-23** · **Qwen4-Max** (#10), **Step-5 Preview** (#11) and **Hy4** (#16) join the [leaderboard](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html), now 16 models.
- <img src="https://img.shields.io/badge/UPDATE-0891B2?style=flat-square" alt="UPDATE" height="18"> **2026-11-22** · **Gemini 4 Neon, Carbon and Hydrogen** join the [leaderboard](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html), now 13 models. Gemini 4 Neon ranks first with 43.19, ahead of Claude Opus 5.5 (40.00); Hydrogen and Carbon rank fourth and fifth. The traces of all 24 runs are on the leaderboard site.
- <img src="https://img.shields.io/badge/RELEASE-6250D6?style=flat-square" alt="RELEASE" height="18"> **2026-11-17** · We release **RSI-Infra Bench Preview**. See the [leaderboard](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html) and the [blog post](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/) on what separates the models.

## LeaderBoard

### 8 training-optimization tasks · 10 hours per task

#### Overall

![Overall](docs/assets/readme/leaderboard-scores.png)

#### Score vs. API cost

<a href="https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html#pareto"><img src="docs/assets/readme/bench-pareto.svg" alt="RSI-Infra Bench score vs. API cost. Kimi K3.2-Flash sits on the Pareto frontier at 24.02 ECI and $26." width="100%"></a>

#### Per-Task

![Per-Task](docs/assets/readme/leaderboard-table.png)

Final judged speedups against each task’s baseline.

<p align="center">
<a href="https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html"><img src="docs/assets/readme/button-bench-board-en.png" alt="Interactive leaderboard and run traces" height="56"></a>
<a href="https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/#analysis"><img src="docs/assets/readme/button-bench-blog-en.png" alt="How the models differ, in the blog post" height="56"></a>
</p>

<sub>\* GPT-6 Astra: suspected nerf; it feels different from our early testing.</sub>

## Eval Protocol

Each agent optimizes a fixed training workload on the same GPUs.
A frozen judge verifies correctness and measures the final speedup.

- **Correctness:** bitwise identity or statistical equivalence,
  depending on the task.
- **Timing:** startup and warmup are excluded; the judge measures
  the task’s fixed workload.
- **Score:** an ECI-style fit of the eight normalized log-speedups,
  anchored at Claude Opus 5.5 = 40 and Kimi k3.1-pro = 10.

[Tasks, numerical checks and scoring details →](docs/eval-protocol.md)

## How To Run

Requires Linux, Docker with NVIDIA GPU support, and the task’s
[required number of matching Hopper or L20X GPUs](docs/how-to-run.md#hardware).

1. Clone the benchmark and install Harbor:

   ```bash
   git clone --branch bench --single-branch \
     https://github.com/DAGroup-PKU/ResearchBoost-Agent.git RSI-Infra-Bench
   cd RSI-Infra-Bench
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install harbor==0.24.0
   python scripts/validate_config.py tasks/*
   cp researchboost.env.example researchboost.env
   ```

2. Configure `researchboost.env`, put your API credentials in `keys.env`, and prepare the task’s assets following the [setup guide](docs/how-to-run.md).

3. Run a task with the **RBA evaluation harness** (`agents/*`, used for all official leaderboard runs — injects the round protocol, `/opt/researchboost/skills` cards, and 10-hour goal-mode session continuation):

   ```bash
   python3 scripts/run_trials.py --env-file researchboost.env --secrets-env-file keys.env \
     --harness rba --trial llava:agents.codex_npm:CodexNpm:openai/gpt-5.4 \
     -- --ak version=0.162.1 --ak reasoning_effort=high
   harbor view ./jobs
   ```

   For a direct Harbor run, export the Anthropic key in your shell first. This bypasses runner-managed snapshots, pause allowances and log redaction.

   ```bash
   PYTHONPATH=. harbor run -p tasks -i llava --env-file researchboost.env \
     -a agents.claude_code_npm:ClaudeCodeNpm -m anthropic/claude-opus-4-6 \
     --ak harness=rba --ak agent_timeout_sec=36000 -n 1
   ```

[Leaderboard Reproduction & Auto-Rollback Guide →](docs/reproduction.md) · [RBA harness, agent wrappers, GPU & asset setup →](docs/how-to-run.md) · [Multi-trial `slotd` & transparent `oversub-v2` guide →](docs/slotd-oversub.md)

## Citation

```bibtex
@misc{researchBoost_Agent_Team_RSI_Infra_Bench_2026,
  author = {{researchBoost-Agent Team}},
  title = {{RSI-Infra Bench Preview}},
  url = {https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/},
  year = {2026}
}
```
