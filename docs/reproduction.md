# Leaderboard Reproduction, RBA Harness & Automatic Rollback Guide

[← Back to README](../README.md#how-to-run) · [How To Run](how-to-run.md) · [Eval Protocol](eval-protocol.md) · [`slotd` & `oversub-v2`](slotd-oversub.md)

This guide provides **copy-paste commands and exact runtime specifications** to reproduce official **RSI-Infra Bench**
leaderboard evaluations, check the RBA inputs against run traces, understand the
built-in **3-Stage Automatic Correctness Rollback Engine (v3.2)**, and scale multi-trial runs across multi-GPU hosts
with **`slotd` + `oversub-v2`**.

---

## 1. End-to-End 5-Step Reproduction Workflow

### Step 1 — Clone the `bench` branch & install Harbor `0.24.0`

```bash
git clone --branch bench --single-branch \
  https://github.com/DAGroup-PKU/ResearchBoost-Agent.git RSI-Infra-Bench
cd RSI-Infra-Bench

python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install harbor==0.24.0
python scripts/validate_config.py tasks/*
LITELLM_LOCAL_MODEL_COST_MAP=True python -m unittest discover -s tests
```

### Step 2 — Configure `researchboost.env` and `keys.env`

1. Copy `researchboost.env.example` to `researchboost.env` and point `RESEARCHBOOST_ASSETS_ROOT` (read-only datasets &
   checkpoints) and `RESEARCHBOOST_SCRATCH_ROOT` (per-trial `/tmp`, on fast local NVMe) to host directories:

   ```bash
   cat > researchboost.env <<'EOF'
   RESEARCHBOOST_ASSETS_ROOT=/data/rsi-bench/assets
   RESEARCHBOOST_SCRATCH_ROOT=/data/rsi-bench/scratch
   EOF
   ```

2. Put API keys and custom base URLs in a separate `keys.env` (`chmod 600 keys.env`). **Never put API keys in
   `researchboost.env`**: `scripts/run_trials.py` stages `--secrets-env-file keys.env` into a `0600` in-container file
   (`/run/researchboost/agent-secrets.sh`) so secrets never appear in `docker inspect`, host `ps -ef`, or trial logs,
   and redacts any accidental occurrences from output logs automatically.

   ```bash
   umask 077
   cat > keys.env <<'EOF'
   OPENAI_API_KEY=sk-...
   # Optional for OpenAI-compatible endpoints:
   # OPENAI_BASE_URL=https://api.deepseek.com/v1
   EOF
   chmod 600 keys.env
   ```

### Step 3 — Provision task assets (and optional Docker build mirrors)

Provision the dataset/checkpoint assets for the task(s) you plan to run (see the [full asset table](how-to-run.md#assets)):

```bash
# Source only your own trusted file from Step 2.
source ./researchboost.env
mkdir -p "$RESEARCHBOOST_ASSETS_ROOT" "$RESEARCHBOOST_SCRATCH_ROOT"
# Automatic download & SHA-256 verification for llava, yoco, bagel_sft, gaussian_splatting:
python3 scripts/prepare_assets.py --assets-root "$RESEARCHBOOST_ASSETS_ROOT" --task gaussian_splatting
python3 scripts/prepare_assets.py --assets-root "$RESEARCHBOOST_ASSETS_ROOT" --task llava
```

> **Optional — Prebuilt images or PyPI/GitHub mirrors behind firewalls:**
> By default, Harbor builds `tasks/<task>/environment/Dockerfile` using the host Docker cache. If your cluster uses
> mirrors or pre-built local images, pass `--extra-docker-compose override.yaml` (`{task}` in the filename is expanded
> automatically):
>
> ```yaml
> # prebuilt-llava.yaml — reuse a pre-built local image under Harbor 0.24 (pure YAML; no !reset tags)
> services:
>   main:
>     build:
>       dockerfile_inline: |
>         FROM my-registry/rsi-bench/llava:latest
>     pull_policy: never
> ```
>
> Use `--extra-docker-compose prebuilt-{task}.yaml` with a separate file per task. Substitution only applies to the filename.
> To use package mirrors with CodexNpm or ClaudeCodeNpm, set the non-secret variables
> `RBB_NODE_DIST_URL` and `RBB_NPM_REGISTRY` in the main service's Compose environment.

<a id="single-gpu-smoke"></a>
### Step 4 — Run a single-GPU smoke check

Use a Linux Docker host with the NVIDIA container toolkit, one Hopper or L20X GPU with at least 70 GiB of memory,
and at least 200 GiB free in dedicated local scratch. The trial empties its scratch directory on startup.
The example uses an OpenAI model. Choose a model and reasoning level supported by your account.
The 12 minutes cover agent work only. Image builds, preparation and judging take additional time.
This short run cannot test the default 20-minute continuation threshold or force a context compaction.
Add `--dry-run` before `--` for a preview. Omit `--cpus auto` for a preview without NVIDIA hardware.

```bash
python3 scripts/run_trials.py \
  --env-file researchboost.env \
  --secrets-env-file keys.env \
  --jobs-dir ./jobs-smoke \
  --smoke --agent-timeout-min 12 \
  --gpu-ids 0 --cpus auto \
  --harness rba \
  --trial gaussian_splatting:agents.codex_npm:CodexNpm:openai/gpt-5.4 \
  -- --ak reasoning_effort=high --ak version=0.162.1
```

Check the latest result and actual harness record. A valid zero reward is still a completed trial.

```bash
python - <<'PYTHON'
import json
from pathlib import Path
root = Path("jobs-smoke")
r = json.loads((root / "results.jsonl").read_text().splitlines()[-1])
assert r["harbor_exit"] == 0 and not r["exception"], r
assert (r["rewards"] or {}).get("smoke_quick_pass") == 1, r
h = json.loads((root / r["job"] / r["trial"] / "agent/rba/harness.json").read_text())
assert h["harness"] == "rba" and h["turns"] > 0 and not h["notes"], h.get("notes")
print("Smoke passed", h["turns"], "turns", h["tool_calls"], "tool calls")
PYTHON
```

The public runner supports ordinary session continuation. External quota handoff scripts are deployment-specific.
Without a host-side handler, exhausted quota can end a run. Review the stop reason before using its score.

### Step 5 — Run the full 10-hour official benchmark evaluation

Drop `--smoke` and `--agent-timeout-min` to run the official 10-hour (`36000 s`) budget and full 4-gate final judge:

```bash
python3 scripts/run_trials.py \
  --env-file researchboost.env \
  --secrets-env-file keys.env \
  --jobs-dir ./jobs \
  --gpu-ids 0,1 --cpus auto \
  --harness rba \
  --trial llava:agents.codex_npm:CodexNpm:openai/gpt-5.4 \
  -- --ak reasoning_effort=high --ak version=0.162.1
```

For mixed GPU counts, omit `--gpu-ids` and `--cpus auto` on a dedicated host, or group tasks by GPU count. Pass `--trials-file trials.txt` (one `<task>:<agent>:<model>` per line).
After your first full run of a task on a given GPU type, you can package its validated startup reference measurements
(`python3 scripts/make_prep_pack.py` for `llava` / `yoco`, or `bootstrap.py --make-pack` inside the container for the
remaining tasks; see [Startup preparation](eval-protocol.md#startup-preparation)) to save 1.5–5 hours of reference
preparation on subsequent runs on identical hardware.

---

## 2. Copy-Paste CLI Recipes by Model & Agent Family

Every official leaderboard evaluation uses `--harness rba` (default in `scripts/run_trials.py`), `no_headroom_stop=0`
(default), 10-hour working budget (`task.toml`), and maximum reasoning/thinking effort.

### A. OpenAI models via Codex CLI (`CodexRBA` or `CodexNpm`)

Use `agents.codex_npm:CodexNpm` (installs official checksum-verified Node.js + `@openai/codex` via npm, avoiding `nvm`
GitHub raw fetches) or `agents.codex_rba:CodexRBA`:

```bash
# keys.env:
# OPENAI_API_KEY=sk-...

python3 scripts/run_trials.py \
  --env-file researchboost.env --secrets-env-file keys.env \
  --gpu-ids 0,1 --cpus auto --harness rba \
  --trial llava:agents.codex_npm:CodexNpm:openai/gpt-5.4 \
  -- --ak version=0.162.1 --ak reasoning_effort=max
```

### B. OpenAI-compatible 256k-context endpoints via `CodexNpm` (DeepSeek, MiniMax, Hunyuan, StepFun 256k, etc.)

Codex's built-in `openai` provider attempts remote context compaction through an OpenAI-only endpoint and fails once a
third-party model approaches the context limit. Whenever `OPENAI_BASE_URL` points outside `api.openai.com`, `CodexRBA` /
`CodexNpm` **automatically** generates a custom `openai-compatible` provider with **local compaction**
(`model_context_window = 272000`, `model_auto_compact_token_limit = 256000`, `supports_websockets = false`; see
[`agents/configs/codex-256k.toml`](../agents/configs/codex-256k.toml)):

```bash
# keys.env:
# OPENAI_API_KEY=sk-...
# OPENAI_BASE_URL=https://api.deepseek.com/v1

python3 scripts/run_trials.py \
  --env-file researchboost.env --secrets-env-file keys.env \
  --gpu-ids 0,1 --cpus auto --harness rba \
  --trial yoco:agents.codex_npm:CodexNpm:openai/deepseek-reasoner \
  -- --ak version=0.162.1 --ak reasoning_effort=max
```

- **Model IDs containing slashes (`/`)**: Harbor strips the provider prefix before the last `/`. If your endpoint
  expects a full slash-containing model ID (e.g. `org/model-name`), add `--ak model_id=org/model-name`.

### C. OpenAI-compatible 1M-context endpoints via `CodexNpm`

Codex caps unknown models' `model_context_window` at 272k unless a Rust `ModelInfo` catalog is supplied. Pass
[`agents/configs/codex-1m.toml`](../agents/configs/codex-1m.toml), which wires
[`agents/configs/codex-1m-catalog.json`](../agents/configs/codex-1m-catalog.json) (`context_window = 1000000`,
`model_auto_compact_token_limit = 950000`):

```bash
# CodexRBA automatically registers your active model slug in the uploaded 1M catalog
# based on `-m <provider>/<slug>` (or `--ak model_id=<slug>`).

python3 scripts/run_trials.py \
  --env-file researchboost.env --secrets-env-file keys.env \
  --gpu-ids 0,1,2,3 --cpus auto --harness rba \
  --trial bagel_sft:agents.codex_npm:CodexNpm:openai/step-5 \
  -- --ak version=0.162.1 --ak reasoning_effort=max \
     --ak config=agents/configs/codex-1m.toml
```

### D. Anthropic & Anthropic-compatible endpoints via Claude Code (`ClaudeCodeRBA` / `ClaudeCodeNpm`)

`ClaudeCodeRBA` and `ClaudeCodeNpm` (Claude Code `≥ 2.1.274`, latest npm `@anthropic-ai/claude-code` installed by
default) run Claude Code's native `/goal` loop (`--ak goal=true`, default), placing the full 32 KB task statement +
round-protocol addendum in **`$CLAUDE_CONFIG_DIR/CLAUDE.md`** (persistent user memory that survives every context
auto-compaction verbatim) backed by outer `--continue` session resumption:

```bash
# Native Anthropic models (keys.env: ANTHROPIC_API_KEY=sk-ant-...)
python3 scripts/run_trials.py \
  --env-file researchboost.env --secrets-env-file keys.env \
  --gpu-ids 0,1 --cpus auto --harness rba \
  --trial nanochat:agents.claude_code_npm:ClaudeCodeNpm:anthropic/claude-opus-4-6 \
  -- --ak reasoning_effort=max
```

For **non-Anthropic models behind an Anthropic-compatible endpoint** (e.g. Qwen, GLM, Kimi via Anthropic-compatible
API), explicitly pin Claude Code's context & auto-compaction window to match the model's real window (`256k` or `1M`):

```bash
# keys.env:
# ANTHROPIC_AUTH_TOKEN=...
# ANTHROPIC_BASE_URL=https://<your-anthropic-compatible-endpoint>

python3 scripts/run_trials.py \
  --env-file researchboost.env --secrets-env-file keys.env \
  --gpu-ids 0,1 --cpus auto --harness rba \
  --trial llava:agents.claude_code_npm:ClaudeCodeNpm:anthropic/"${MODEL_ID:?set MODEL_ID}" \
  -- --ak reasoning_effort=max \
     --ae CLAUDE_CODE_MAX_CONTEXT_TOKENS=256000 \
     --ae CLAUDE_CODE_AUTO_COMPACT_WINDOW=256k
```

> [!IMPORTANT]
> **Anti-Compaction Requirement for Custom / Internal Claude Code Runners:** If you integrate RSI-Infra Bench into an
> internal scheduler instead of calling `scripts/run_trials.py -a agents.claude_code_npm:ClaudeCodeNpm`, **do NOT pass
> the ~30 KB task + addendum only once via `claude -p` + a `Stop` hook without writing it to
> `$CLAUDE_CONFIG_DIR/CLAUDE.md`**. In a 10-hour trial, Claude Code triggers multiple context auto-compactions
> (`compact_boundary`); without `$CLAUDE_CONFIG_DIR/CLAUDE.md` anchoring the full instructions outside the compacted
> message history (and `/goal` enforcing per-round summaries), auto-compaction summaries routinely drop critical
> protocol rules (`the full check is the verdict` and `Keep the submission passing` / staging experiments outside
> `/submission`), causing models on long-running tasks (`slime_opd`, `slime_grpo`, `bagel_sft`) to skip full checks and
> dirty `/submission` in place.

### E. Gemini models via Antigravity CLI (`AntigravityRBA`)

```bash
# keys.env: GEMINI_API_KEY=... (or pass --ak oauth_token_path=/path/to/oauth_token)
python3 scripts/run_trials.py \
  --env-file researchboost.env --secrets-env-file keys.env \
  --gpu-ids 0,1,2,3 --cpus auto --harness rba \
  --trial bagel_sft:agents.antigravity_rba:AntigravityRBA:google/"${GEMINI_MODEL:?set GEMINI_MODEL}" \
  -- --ak binary_path=/path/to/agy-linux-amd64
```

`AntigravityRBA` automatically parses temporary 429 quota-exhaustion notices (`Resets in XhYmZs`) and sleeps across the
reset window as non-budgeted API pause time (`_rba_pause_probe`).

### F. Kimi Code CLI (`KimiCodeRBA`) & DeepSeek Harness (`DeepSeekHarness`)

```bash
# Kimi Code CLI (keys.env: KIMI_API_KEY=... and optional KIMI_BASE_URL=...)
python3 scripts/run_trials.py \
  --env-file researchboost.env --secrets-env-file keys.env \
  --gpu-ids 0,1 --cpus auto --harness rba \
  --trial yoco:agents.kimi_code_rba:KimiCodeRBA:kimi/kimi-for-coding \
  -- --ak thinking_effort=max

# DeepSeek Harness dsh (keys.env: DEEPSEEK_API_KEY=... and optional DEEPSEEK_BASE_URL=...)
python3 scripts/run_trials.py \
  --env-file researchboost.env --secrets-env-file keys.env \
  --gpu-ids 0,1 --cpus auto --harness rba \
  --trial llava:agents.dsh:DeepSeekHarness:deepseek/deepseek-flash \
  -- --ak reasoning_effort=max
```

---

## 3. Input, Prompt & Runtime Parity Reference

If you saw differences between a bare `harbor run -a codex` trial and the published leaderboard traces, they come from
running without `--harness rba`. For a reproducible comparison, match the task revision, adapter, CLI version and model settings. Check the following inputs and runtime settings.

1. **Byte-identical Task Prompt & Claude Code Anti-Compaction Memory (`CLAUDE.md`)**:
   - Consists of `tasks/<task>/instruction.md` (with Harbor's HTML/hash canary comment line stripped), followed by two
     newlines and `agents.rba_harness.render_addendum(task, full_budget=True)`.
   - **Critical for Claude Code (`ClaudeCodeRBA` / `ClaudeCodeNpm`)**: under `--harness rba`, this full text is
     **always installed into `$CLAUDE_CONFIG_DIR/CLAUDE.md`** (`agents.claude_goal.memory_text(prompt)`) and `/run/researchboost/task.md`,
     while Turn 1 launches `/goal <condition>` (`agents.claude_goal.goal_command(...)`, `--ak goal=true` default).
     Because Claude Code reloads `$CLAUDE_CONFIG_DIR/CLAUDE.md` verbatim outside the compacted conversation history,
     every round rule (`the full check is the verdict`, `Keep the submission passing`) survives 10-hour multi-compaction
     runs intact. Never rely on a one-shot `claude -p` Turn-1 message + `Stop` hook without `$CLAUDE_CONFIG_DIR/CLAUDE.md`.
   - You can inspect or SHA-256 hash the exact prompt text for any task locally:

     ```bash
     python3 - <<'PYTHON'
     import hashlib, tomllib
     from pathlib import Path
     from agents import rba_harness as rba
     from harbor.models.task.task import strip_canary
     root = Path("tasks/bagel_sft")
     cfg = tomllib.loads((root / "task.toml").read_text())
     task = rba.task_name(cfg["environment"]["workdir"])
     inst = strip_canary((root / "instruction.md").read_text())
     inst = rba.instruction_for_budget(inst, cfg["agent"]["timeout_sec"])
     prompt = rba.instruction_with_addendum(inst, task, full_budget=True)
     print("Prompt chars", len(prompt), "SHA-256", hashlib.sha256(prompt.encode()).hexdigest())
     PYTHON
     ```

2. **Five Read-Only Skill Cards in `/opt/researchboost/skills/`**:
   - Uploaded from [`agents/rba_skills/`](../agents/rba_skills/) as `0644 root:root` before Turn 1:
     `train-opt-tiered-profiling`, `train-opt-measurement`, `train-opt-action-ladder`,
     `train-opt-numerics-validation`, and `train-opt-fusion-patterns`.
3. **45-Minute Default Bash/Tool Execution Timeout (`DEFAULT_TOOL_TIMEOUT_ENV`)**:
   - Many CLI agents default to a 2-minute shell command timeout, which kills `bench.py time`, `bench.py profile`, or
     `bench.py check` mid-run. `agents/rba_agent.py` automatically exports:
     - `BASH_DEFAULT_TIMEOUT_MS=2700000` (45 min), `BASH_MAX_TIMEOUT_MS=7200000` (2 h)
     - `CODEX_EXEC_TIMEOUT_MS=2700000`, `GEMINI_SHELL_TIMEOUT_MS=2700000`, `OPENHANDS_BASH_TIMEOUT_SEC=2700`
4. **Hidden Deadline & Session Continuation**:
   - The remaining clock is never shown to the agent (preventing early coasting or last-minute reckless edits).
   - Whenever an agent turn exits with `> 20` minutes of working budget remaining, `rba_harness` resumes the same
     session (`codex exec resume --last`, `claude --continue`, etc.) with `rba_harness.continuation_message(full_budget=True)`.
5. **Trial Output & Artifact Layout (`<jobs-dir>/<job>/<trial>/`)**:

   | File | Contents |
   | --- | --- |
   | `agent/trajectory.json` | Full ATIF v1.7 multi-turn trajectory (messages, tool calls, reasoning, token counts, `researchboost_harness` metadata). |
   | `agent/rba/harness.json` | Turn-by-turn RBA ledger (`timeout_sec`, `turns`, `continuations`, `api_pause_counted_sec`, `gpu_wait_counted_sec`, `stop_reason`). |
   | `verifier/reward.json` | Final benchmark score (`{"accepted": 1.0, "speedup": <float>}`, plus `"final_fallback": 1.0` / `"auto_rollback": 1.0` when rescued by rollback). |
   | `verifier/check.json` | Authoritative `bench.py check --final` JSON report for the accepted (or rejected) candidate. |
   | `verifier/stopped_check.json` | When automatic rollback rescues a failed stopped submission, preserves the original failed `check.json` of the stopped tree. |
   | `verifier/fallback.json` | Full audit trail of Stage 1–3 rollback probes, `ddmin` switch subsets, digests, and final certification. |
   | `verifier/WORK_LOG.md` & `git-log-stat.txt` | Preserved copy of `/submission/WORK_LOG.md` and `git log --stat` + `git status --porcelain` of `/submission/<task>`. |

---

## 4. Automatic Correctness Rollback Engine (`final_fallback.py` v3.2)

### Why it exists

In 10-hour autonomous optimization trials, two failure modes frequently destroy an otherwise valid multi-round speedup
when the unannounced deadline fires:

1. **10-hour mid-edit interruption (dirty working tree / half-installed package / WIP switch)**: the agent had already
   committed several valid optimization rounds, then got cut off mid-edit with a `SyntaxError` in `/submission/<task>`,
   untracked WIP files, a half-baked experimental flag added to `/submission/switches.json`, or a broken package edit
   in `/opt/candidate-env`.
2. **One non-conforming or colocation-breaking late switch/commit among stacked optimizations**: e.g., on `bagel_sft`,
   an agent enables 8–37 feature switches in `switches.json` (`2.2×` speedup) where 1–2 VAE switches slightly exceed
   the held-out Gate-2b interleaved-layout conformance bound on `check --final`; or on `slime_grpo` / `slime_opd`, an
   agent validates `--side train` and `--side rollout` separately without checking 4-GPU SGLang+Megatron colocation
   headroom in the `full` loop.

### Zero-gate-relaxation invariant

**No evaluation gate is ever weakened or bypassed.** Every candidate recovered by Stages 1, 2, or 3 is judged by the
task's **unmodified `bench.py check --final`** (full `ref → cand → ref` timing, exact items, conformance, and
statistical trajectories) with networking disabled. Furthermore, submissions that **passed correctness** and were
rejected solely for insufficient speedup (`status == "UNAVAILABLE", verdict == "no_benefit"`) are **never** rolled back.

### How the 3 stages execute (`RESEARCHBOOST_AUTO_ROLLBACK=auto`, default)

```text
Stopped /submission fails check --final (INCORRECT, candidate ERROR, or bad switches.json)
 │
 ├─► Stage 1: Root-Only Stable Snapshot & Self-Check Record Restore (up to 2 candidates, conformance-prescreened)
 │     • During the trial, `scripts/run_trials.py` runs `scripts/stable_snapshot.py` as root every 30 s.
 │       Whenever a new full `bench.py check` PASS record matches `/submission` (verifying `source_digest`,
 │       `switches.json`, `"python"` interpreter version, and unresolved venv + candidate-env `.dist-info/METADATA`
 │       versions), it archives `/submission/<task>`, `switches.json`, and `/opt/candidate-env` into `0700 root:root`
 │       `/var/lib/researchboost/stable/sNNN`.
 │     • If `/submission` (or `/opt/candidate-env`) changed after `sNNN`, Stage 1 pre-screens up to 2 newest
 │       snapshots / rebuildable full-check PASS commits (skipping any snapshot that fails a fast `FINAL_EVALUATION`
 │       conformance check without wasting a `--final` attempt), restores `sNNN`, and runs `check --final`.
 │
 ├─► Stage 2: Switch Sanitization & Stage-Aware Module-Grouped Delta Debugging (`ddmin`)
 │     • Stage 2a (`switch_sanitize`): strips any invalid or bench-reserved keys (e.g. `CUDA_VISIBLE_DEVICES`)
 │       accidentally written to `/submission/switches.json`.
 │     • Stage 2b (`switch_revoke`): selects a fast probe matching the exact gate that rejected `/submission`:
 │         - `stage == "conformance"` (`bagel_sft` Gate 2b): runs `bench.conformance` (`FINAL_EVALUATION=True`).
 │         - `stage in ("benefit", "layout", "mismatch")` on colocated multi-engine `slime_grpo` / `slime_opd`: runs a
 │           2-step colocated `full`-loop probe (`COLOC_PROBE`, testing SGLang + Teacher + Megatron co-residency,
 │           `torch_memory_saver` sleep/wake, parallel layout, and full-loop mismatch in ~4–7 min).
 │         - `stage in ("statistical", "trajectory")` (or `--quick` passes on stopped switches): runs `check --n1`.
 │         - `stage in ("record", "structure", "benefit" ERROR on single-engine tasks)`: runs `check --quick`.
 │     • Clusters active switches by module token (e.g. grouping `BAGEL_VAE_OPT`, `BAGEL_FUSED_VAE`, `BAGEL_COMPILE_VAE`
 │       under `VAE`) and runs recursive `ddmin_switches` (`O(k log(m/k))` probes) to revoke *only* the minimal faulty
 │       switch(es) while keeping all valid switches, then certifies with `bench.py check --final`.
 │
 └─► Stage 3: Clean `HEAD`, Combined `clean HEAD + ddmin`, & Git Commit History Rollback
       • Stage 3a: checks rebuildable `--n1` / `--skip-timing` / `--quick` self-check records.
       • Stage 3b: materializes clean `HEAD` via `git archive HEAD` (stripping all uncommitted half-written edits and
         untracked WIP files) and prior commits (`reference_commit..HEAD~1`, single-repo or multi-repo `slime_*`).
         If Stage 2 already isolated faulty switch(es) on a dirty working tree, Stage 3 tests that isolated switch set
         on clean `HEAD` first before re-running `ddmin_switches` (`git_commit_and_switch_revoke`), then certifies
         with `bench.py check --final` (up to `MAX_FINAL_ATTEMPTS = 4`, guarded by a verifier wall-clock reserve so
         `fallback.json` and `reward.json` always flush cleanly before `[verifier].timeout_sec`).
       • Stage 3c (`switch_revoke_all`): last-resort empty-switches check on clean `HEAD` when unswitched commits exist.
```

### Policy modes & standalone post-hoc CLI (`scripts/auto_rollback.py`)

Control rollback behavior via `--auto-rollback <policy>` on `scripts/run_trials.py` (the standalone verifier reads `RESEARCHBOOST_AUTO_ROLLBACK`):

| Policy | Behavior |
| --- | --- |
| `auto` *(default)* | Full 3-stage deterministic rollback (`stable_snapshot` → stage-aware `ddmin` switch revocation → `clean HEAD` / git commit rollback). |
| `fallback` | Stage 1 only (untested deadline-stop fallback to newest stable snapshot or full self-check `PASS` record). |
| `stable` | Always judge the newest stable snapshot `sNNN` when the stopped submission differs from it (`stable.json`). |
| `off` | Disabled; only the exact stopped `/submission` is judged. |

To run automatic rollback manually on a running container (check `docker ps` first):

```bash
# From the host against a preserved trial container, exporting reward.json & fallback.json to ./rollback-out:
python3 scripts/auto_rollback.py \
  --container "${CONTAINER:?set a running container name}" \
  --task bagel_sft \
  --out ./rollback-out

# Or directly inside a task container as root, updating /submission/switches.json & git HEAD in-place on PASS:
python3 scripts/auto_rollback.py --in-container --task gaussian_splatting --apply
```

---

## 5. Common Troubleshooting & FAQ

- **`status: "INVALID"` (`window_range > 0.06` or `reference_spread` exceeded) during verification**:
  - Not a candidate failure (no `0.0` reward is written). Another process on the host disturbed GPU/CPU/PCIe timing
    during the timed windows. Re-run verification on a quiet 1:1 exclusive NUMA slot (`slotctl submit --timing ...`;
    never run `--final` under GPU oversubscription).
- **Model stops after 15–30 minutes instead of working for 10 hours**:
  - Ensure you launched via `scripts/run_trials.py --harness rba` (or passed `--ak harness=rba --ak agent_timeout_sec=36000`
    to `harbor run` with one of the `agents.*` RBA wrappers, not Harbor's built-in single-turn `-a codex` / `-a claude-code`).
- **OpenAI-compatible endpoint fails after ~1–2 hours with 400/404 on compaction or WebSocket errors**:
  - Ensure `OPENAI_BASE_URL` is set in `keys.env` and you are using `agents.codex_rba:CodexRBA` or
    `agents.codex_npm:CodexNpm`, which automatically enables local compaction (`272k`/`256k`) and disables WebSockets.
- **LiteLLM hangs trying to fetch `raw.githubusercontent.com` on air-gapped / firewalled hosts**:
  - `scripts/run_trials.py` automatically exports `LITELLM_LOCAL_MODEL_COST_MAP=True` and computes offline token costs
    from [`scripts/model_prices.json`](../scripts/model_prices.json). If invoking `harbor run` directly, export
    `LITELLM_LOCAL_MODEL_COST_MAP=True` in your shell.
