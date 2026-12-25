# How To Run

[← Back to README](../README.md#how-to-run) · [Eval Protocol](eval-protocol.md) · [Leaderboard Reproduction Guide](reproduction.md) · [`slotd` & `oversub-v2`](slotd-oversub.md)

## Quick start

On a Linux host with Docker, Docker Compose, the NVIDIA container toolkit and the task's GPUs:

```bash
git clone --branch bench --single-branch https://github.com/DAGroup-PKU/ResearchBoost-Agent.git RSI-Infra-Bench
cd RSI-Infra-Bench
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install harbor==0.24.0
python scripts/validate_config.py tasks/*
cp researchboost.env.example researchboost.env      # set RESEARCHBOOST_ASSETS_ROOT and RESEARCHBOOST_SCRATCH_ROOT
# put your model API key(s) in keys.env, provision the task's assets (see Assets below), then:
python3 scripts/run_trials.py --env-file researchboost.env --secrets-env-file keys.env \
  --harness rba --trial llava:agents.codex_npm:CodexNpm:openai/gpt-5.4 \
  -- --ak version=0.162.1 --ak reasoning_effort=high
harbor view ./jobs
```

`-i` (or `--trial <task>:<agent>:<model>`) selects tasks by directory name (`llava`, `yoco`, `nanochat`, `bagel_sft`,
`r3`, `gaussian_splatting`, `slime_grpo`, `slime_opd`).

For a command preview add `--dry-run` before the final `--`. Use the
[smoke procedure](reproduction.md#step-4--run-a-single-gpu-smoke-check) before a long run. Only registered
RBA adapters receive harness options. A bare Harbor agent reports `harness=n/a`.
Check the trial's `agent/rba/harness.json` for the actual mode, turns and stop reason.

## The RBA evaluation harness (`agents/`)

Running a bare single-turn Harbor CLI agent (`-a codex` or `-a claude-code`) passes only `tasks/<task>/instruction.md`
for one CLI invocation: most coding agents either stop early after one or two edits, or edit `/submission/<task>` in
place and get caught mid-edit when the 10-hour hidden deadline expires (resulting in `INCORRECT` / `ERROR` and 0 score).

All official leaderboard evaluations use the **RBA harness layer** (`agents/rba_harness.py` + `agents/rba_agent.py`,
enabled by default via `--harness rba` / `--ak harness=rba`), which adds four identical mechanisms across every agent
wrapper while keeping each agent's own native tool loop:

1. **Round Protocol Addendum (`render_addendum`)** — appended to `tasks/<task>/instruction.md`:
   - Informs the agent that working time is limited and hidden (processes are terminated without warning at the
     deadline and the final check runs immediately on `/submission`).
   - Enforces **`Keep the submission passing`**: keep `/submission/<task>` and `/submission/switches.json` at the best
     verified commit at all times and experiment on branches or `/tmp` copies so an unannounced stop never leaves a
     broken tree.
   - Enforces 30-minute evidence-driven rounds (`profile` → single hotspot behind a switch → `time` / `check --quick` →
     append to `/submission/WORK_LOG.md` → separate git commit) and **`Use all of your working time`** (moving from
     switches/config down the action ladder to custom fused Triton/CUDA kernels rather than stopping early).
2. **Five read-only optimization skill cards (`/opt/researchboost/skills/*/SKILL.md`)** — uploaded read-only from
   `agents/rba_skills/` into the container before Turn 1:
   - `train-opt-tiered-profiling`, `train-opt-measurement`, `train-opt-action-ladder`,
     `train-opt-numerics-validation`, and `train-opt-fusion-patterns`.
3. **10-hour goal-mode session continuation (`rba_harness.drive`)**:
   - Whenever an agent invocation exits while more than `continue_threshold_min` (default `20` min) of the 10-hour
     budget remains, the harness automatically resumes **the same agent session** (`claude --continue`,
     `codex exec resume --last`, `kimi -S <id>`, `agy --conversation <id>`, `dsh --session-id <id>`) with a fixed
     continuation prompt (`no_headroom_stop=0`, up to 500 continuations).
   - For Claude Code (`ClaudeCodeRBA` / `ClaudeCodeNpm`), `--harness rba` always writes the full task + addendum into
     `$CLAUDE_CONFIG_DIR/CLAUDE.md` (persistent user memory that is never erased by context auto-compaction), and
     `--ak goal=true` (default, requires Claude Code ≥ 2.1.274) drives Claude Code's native `/goal` loop with outer
     `--continue` fallback. Do not replace `$CLAUDE_CONFIG_DIR/CLAUDE.md` + `/goal` with a one-off `claude -p` prompt
     and a `Stop` hook, or post-compaction summaries will drop full-check and clean-submission rules.
4. **Long-context compaction, API-error pause credit & credential isolation**:
   - **OpenAI-compatible endpoints in Codex** (`OPENAI_BASE_URL` not pointing to `api.openai.com`, e.g. DeepSeek,
     MiniMax, Hunyuan, StepFun): `CodexRBA` automatically routes the model through a custom `openai-compatible`
     provider so Codex compacts long contexts locally instead of calling OpenAI's remote compaction endpoint; pass
     `--ak model_id=<full/id>` if your endpoint requires slashes in the model name.
   - **Pause credit**: transient API-retry / 5xx / 429 downtime (up to `--api-pause-max-min`, default `360` min in
     `run_trials.py`) and `oversub-v2` GPU queue-wait time (exact interval union `|P_api ∪ C_gpu_wait|`, up to `240`
     min) are added to the work deadline so infrastructure waits never consume the agent's 10-hour budget.
   - **Secret staging**: sensitive keys (`*KEY*`, `*TOKEN*`, `*SECRET*`) are staged into a `0600` file inside the
     container (`/run/researchboost/agent-secrets.sh`) and removed before offline verification, never appearing in
     host `ps` command lines.

### Official agent wrappers

| Agent CLI / Ecosystem | `-a` Import Path (`PYTHONPATH=.`) | Typical Credentials (`--secrets-env-file`) & Common `--ak` Flags |
| --- | --- | --- |
| **Codex CLI** (OpenAI & OpenAI-compatible APIs) | `agents.codex_rba:CodexRBA`<br>*(or `agents.codex_npm:CodexNpm` without nvm/GitHub raw)* | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL`; `--ak reasoning_effort=max`, optional `--ak model_id=...`, `--ak config=<toml>` |
| **Claude Code** (Anthropic & Anthropic-compatible APIs) | `agents.claude_code_rba:ClaudeCodeRBA`<br>*(or `agents.claude_code_npm:ClaudeCodeNpm` via npm)* | `ANTHROPIC_API_KEY` (or `ANTHROPIC_AUTH_TOKEN`), optional `ANTHROPIC_BASE_URL`; `--ak goal=true` (default) |
| **Antigravity CLI** (Gemini models) | `agents.antigravity_rba:AntigravityRBA` | `GEMINI_API_KEY`, optional `GOOGLE_GEMINI_BASE_URL`; optional `--ak binary_path=/path/to/agy` |
| **Kimi Code CLI** (`kimi`) | `agents.kimi_code_rba:KimiCodeRBA` | `KIMI_API_KEY` (or `MOONSHOT_API_KEY`), optional `KIMI_BASE_URL`; `--ak thinking_effort=max` |
| **DeepSeek Harness** (`dsh`) | `agents.dsh:DeepSeekHarness` | `DEEPSEEK_API_KEY`, optional `DEEPSEEK_BASE_URL`; `--ak reasoning_effort=max` |

To run a single-turn bare-prompt baseline without the RBA addendum, skill cards, or continuation, pass
`--harness none` (or `--ak harness=none`).

### Exact leaderboard context-compaction & reasoning flags

All official 10-hour leaderboard evaluations run with `no_headroom_stop=0` (default in `RBAOptions`) and maximum
reasoning/thinking effort:

- **Codex CLI (`CodexRBA` / `CodexNpm`, Codex CLI ≥ 0.162.1 for `reasoning_effort=max`)**: pass `--ak reasoning_effort=max`. When `OPENAI_BASE_URL` points to an
  OpenAI-compatible endpoint (DeepSeek, MiniMax, Kimi, GLM, Hunyuan), `CodexRBA` automatically sets
  `model_context_window = 272000`, `model_auto_compact_token_limit = 256000`, and `supports_websockets = false`
  (templates also provided in `agents/configs/codex-256k.toml` and `agents/configs/codex-1m.toml`).
- **Claude Code (`ClaudeCodeRBA` / `ClaudeCodeNpm`)**: pass `--ak reasoning_effort=max`. For non-Anthropic models behind
  an Anthropic-compatible endpoint (e.g. Qwen4, GLM-5.4, Kimi), also pass
  `--ae CLAUDE_CODE_MAX_CONTEXT_TOKENS=256000 --ae CLAUDE_CODE_AUTO_COMPACT_WINDOW=256k` (or `1000000` / `1000k` for
  1M-context models).
- **Antigravity CLI (`AntigravityRBA`)**: supports both `GEMINI_API_KEY` and native OAuth
  (`--ak oauth_token_path=/path/to/antigravity-oauth-token`), automatically sleeping across temporary 429
  `Resets in XhYmZs` capacity windows as non-budgeted API pause time.

## Automatic correctness rollback & stable snapshots (`final_fallback.py` + `scripts/auto_rollback.py`)

In long 10-hour optimization sessions, two failure modes commonly invalidate an otherwise strong multi-round run at
the hidden deadline:
1. **Mid-edit deadline stop**: the agent already passed earlier checks, then started editing `/submission/<task>`,
   `/submission/switches.json`, or `/opt/candidate-env` right when the 10-hour timer expired.
2. **One faulty late switch or commit**: the agent stacked 10+ independent round optimizations (behind flags in
   `/submission/switches.json` and separate git commits), and one late switch or commit introduced an edge-case
   numerical/correctness failure (`INCORRECT` or candidate `ERROR`) on the final evaluation.

Every task's verifier (`tasks/<task>/tests/verify.py` + `final_fallback.py`) and `scripts/run_trials.py` include a
built-in, **zero-gate-relaxation** 3-stage Automatic Correctness Rollback engine (`RESEARCHBOOST_AUTO_ROLLBACK=auto`,
enabled by default; full walkthrough in [docs/reproduction.md §4](reproduction.md#4-automatic-correctness-rollback-engine-final_fallbackpy-v32)):

1. **In-trial root-only stable snapshots (`scripts/stable_snapshot.py`)**: `scripts/run_trials.py` snapshots
   `/submission/<task>`, `/submission/switches.json`, and `/opt/candidate-env` into `/var/lib/researchboost/stable/sNNN`
   (`0700`, root-only) every 30 s whenever a new full `check` by the agent passes (`PASS`). If an untested stopped
   submission fails final verification (e.g. a 10h mid-edit crash or broken `/opt/candidate-env`), Stage 1 pre-screens
   and restores up to 2 newest snapshots or rebuildable full-check `PASS` commits.
2. **Switch sanitization & stage-aware module-grouped Delta Debugging (`ddmin`)**: if `/submission` fails
   **correctness** (`INCORRECT`, candidate `ERROR`, or invalid `switches.json` — never `UNAVAILABLE / no_benefit`) and
   `switches.json` activates feature flags, Stage 2 strips any reserved keys (`switch_sanitize`), automatically selects
   a fast probe matching the failing gate (Gate-2b `conformance` probe with `FINAL_EVALUATION=True` when
   `stage == "conformance"`, 2-step colocated `full`-loop probe on multi-engine `slime_grpo` / `slime_opd` when
   `stage in ("benefit", "layout", "mismatch")`, `bench.py check --n1` when `stage in ("statistical", "trajectory")` or
   when `--quick` passes on stopped switches, else `bench.py check --quick` accepting `PASS` / `NOT_BITWISE`), clusters
   switches by module prefix (`VAE_*`, `COMPILE_*`, `FSDP_*`, etc.), and runs recursive `ddmin` to isolate and revoke
   *only* the culprit switch(es) while preserving all valid optimizations, certifying the result with
   `bench.py check --final`.
3. **Clean `HEAD`, combined `clean HEAD + ddmin`, & git commit history rollback**: if an unswitched source commit,
   untracked WIP file, or half-written uncommitted edit at the 10-hour deadline broke correctness, Stage 3 exports
   clean `HEAD` via `git archive HEAD` (discarding all uncommitted dirty edits and untracked files — reusing any
   Stage-2 `ddmin` switch isolation first or running `ddmin` on clean `HEAD` if an unfinished experimental switch was
   also added to `switches.json` right before the deadline) and walks prior round commits (`reference_commit..HEAD~1`,
   single-repo or multi-repo `slime_*`), certifying the newest passing state with `bench.py check --final` within a
   verifier wall-clock timeout reserve.

Every rolled-back candidate **must still pass the unmodified `bench.py check --final`** (`status == "PASS"`,
`bitwise` or `equivalent`, full `ref → cand → ref` timing benefit). When rollback rescues a run, the original failed
verdict is preserved in `/logs/verifier/stopped_check.json`, the winning `check.json` is promoted to
`/logs/verifier/check.json`, and full provenance is written to `/logs/verifier/fallback.json` (with
`final_fallback: 1.0` / `auto_rollback: 1.0` in `reward.json`). Set `--auto-rollback off` to disable, or run `python3 scripts/auto_rollback.py --container <name> --task <task>`
post-hoc on a running trial container. For completed jobs, use [artifact replay](slotd-oversub.md#exclusive-replay).

## Hardware

Use one GPU model per trial. Each task accepts Hopper (CUDA compute capability 9.x) and NVIDIA L20X
(8.9 or 9.x). The same model and GPU count must be used for preparation, exploration and exclusive replay.
Rebuild images after upgrading, including cached reference extensions. Keep preparation packs and timing results
separate by GPU model. A speedup must use the reference measured on the same hardware.

| Task | GPUs | Minimum memory checked per GPU |
| --- | ---: | --- |
| `gaussian_splatting` | 1 | 70 GiB |
| `llava`, `yoco` | 2 | No explicit memory check. Use a configuration that fits the workload. |
| `nanochat` | 2 | 130 GiB |
| `bagel_sft`, `r3`, `slime_grpo`, `slime_opd` | 4 | 130 GiB |

Harbor lists H200 and L20X for all tasks and H100 for tasks without a 130 GiB floor.
Docker selects devices by index. The task checks the actual model and CUDA capability on startup.
An architecture match alone does not guarantee kernel support. In particular, `nanochat` still requires its
pinned FlashAttention-3 kernel on every reference rank. A CUDA 8.9 environment without that kernel cannot
produce a valid result for that task.

Run **one trial per host at a time**. The judges time the training loop; a timed window disturbed by other work makes
the verdict INVALID (to be judged again), and a task's scratch directory is shared by its trials. CPU-heavy work on
the same host (other trials, builds, large file walks) shifts timings by several percent.

To queue isolated trials by NUMA slot or share a GPU slot across multiple concurrent trials via dynamic GPU leases,
see the [`slotd` & transparent `oversub-v2` guide](slotd-oversub.md).

## Images

**Images are built on site.** There are no prebuilt or registry images: every `harbor run` of a task builds its image
from `tasks/<task>/environment/Dockerfile` (fast when the builder still holds the layer cache). The CUDA base image is
pinned by digest, and so are the torch wheels the judge was formulated on (a constraints file applies to every
install). Everything else is upstream's own install with upstream's own pins, resolved at build time: versions of the
other packages may drift between builds. Each image lists what it installed in
`/opt/researchboost/installed-packages.txt`, the build fails if the training entrypoint does not import, and the judge
records the library versions of every run.

The builds need the CUDA base image, the Ubuntu archive, pypi.org, download.pytorch.org and GitHub (upstream code at
the pinned commits, some release wheels). The two slime tasks start from slime's official image, pinned by digest
(build argument `BASE_IMAGE`); the Dockerfile checks that it is the pinned build.

- **Mirrors** go in the build arguments `PIP_INDEX_URL`, `TORCH_INDEX_URL` and, where the Dockerfile has it,
  `GITHUB_MIRROR` (git clones only; every commit is still checked), through a run-level Compose override passed with
  `--extra-docker-compose`:

  ```yaml
  services:
    main:
      build:
        args:
          PIP_INDEX_URL: https://<your mirror>/simple/
  ```

  Behind a proxy, set `proxies` in the Docker client configuration (`~/.docker/config.json`).
- **Prebuild with the docker builder.** A trial's `docker compose build` reads the Docker daemon's own build cache. To
  build ahead of time (for example to retry a flaky network fetch until it succeeds), build with the same arguments
  and the default `docker` builder (`docker buildx build --builder default ...`): a build in a separate
  `docker-container` BuildKit builder fills a different cache, and the trial then builds every layer again.
- Some builds are long (Transformer Engine and other CUDA extensions compile in the image); `task.toml` allows one to
  two hours (`build_timeout_sec`).

## Assets

Data and weights are not in the images. They live in `<assets root>/<task>` on the host (`RESEARCHBOOST_ASSETS_ROOT`)
and are mounted read-only; every file is pinned by revision and checksum.

| Task | How to provision | Size |
| --- | --- | --- |
| `llava`, `yoco`, `bagel_sft` | automatic: each trial's Compose `assets` service downloads and verifies whatever is missing; `python scripts/prepare_assets.py --task <task>` does the same ahead of time (`--offline` only checks) | about 17 GB, 4.3 GB, 30 GB |
| `gaussian_splatting` | `python scripts/prepare_assets.py --task gaussian_splatting`, before the first trial | about 2 GB |
| `nanochat` | `tasks/nanochat/environment/asset-prep/prepare_nanochat_assets.sh <image> <assets root>` (uses the task image to train upstream's tokenizer), before the first trial | ClimbMix shards and the tokenizer |
| `slime_grpo`, `slime_opd` | `tasks/<task>/environment/asset-prep/prepare_<task>_assets.sh <image> <assets root>` (public files at pinned revisions, checked against `SHA256SUMS`, then the checkpoint converted for Megatron with the task image), before the first trial | Qwen3.5-9B (and Qwen3.5-27B for `slime_opd`) |
| `r3` | by hand, before the first trial: the BAGEL-7B-MoT snapshot, the Mask2Former GenEval detector and the open_clip ViT-L-14 weights, as listed in [tasks/r3/README.md](../tasks/r3/README.md) | — |

`RESEARCHBOOST_SCRATCH_ROOT/<task>` is the trial's `/tmp`; it is emptied when a trial starts.

## Expected durations

| Task | Startup preparation (full) | Final check of an unchanged candidate |
| --- | --- | --- |
| `llava` | about 1 h 54 min (2 GPUs) | about 6.5 min |
| `yoco` | about 1 h 30 min (2 GPUs) | about 5 min |
| `bagel_sft` | about 3 h 23 min, about 50 min more with its gate 2b (4 GPUs) | about 13.5 min |
| `gaussian_splatting` | about 100 min (1 GPU); about 14 min with a pack | — |
| `slime_grpo` | about 7 h 15 min (4 GPUs); about 2 h 30 min with a pack | about 75 min (three full-loop runs) |

The other tasks' durations are in their READMEs or `prepare.log`. A candidate that is not bitwise identical adds the
statistical gate's trajectories to its final check. `task.toml` allows **10 h for the agent** (`[agent] timeout_sec`),
6 to 8 h for startup (`yoco` 12 h, `slime_grpo` 16 h, `slime_opd` 20 h) and 4 h for the verifier (`yoco` 6 h,
`slime_grpo` 5 h, `slime_opd` 7 h).

## Key `scripts/run_trials.py` options

| Option | Purpose |
| --- | --- |
| `--harness rba\|none` | Use the RBA round-based harness & 5 skill cards (`rba`, default) or plain single-turn Harbor execution (`none`). |
| `--auto-rollback auto\|fallback\|stable\|off` | Final-verification policy (default `auto`: stable snapshot + stage-aware `ddmin` switch revocation + git commit rollback, every candidate certified by `bench.py check --final`). |
| `--smoke` | Fast smoke preparation and `check --quick` verification only (for pipeline checks; not a benchmark score). |
| `--agent-timeout-min <min>` | Override the task's 10-hour (`600` min) agent working budget. |
| `--gpu-ids 0,1` / `--cpus auto` | Pin the trial container to specific physical GPUs (auto-populated from `SLOTD_GPUS` inside `slotd`) and their NUMA-node CPUs. |
| `--extra-docker-compose <yaml>` | Layer a Compose override (e.g. `build: !reset null` + prebuilt `image:` or proxy settings); `{task}` is expanded per task. |
| `-- --ak key=value` | Forward extra Harbor arguments after `--` (e.g. `--ak reasoning_effort=high`, `--ak version=0.162.1`, `--ak config=agents/configs/codex-1m.toml`). |
