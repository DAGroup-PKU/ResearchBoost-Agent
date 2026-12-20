# Contributing

## Contribute a case

1. Run the [Quick start](README.md#quick-start) on your own training code.
2. Export your sanitized optimization log and agent trace bundle into your repository:

   ```bash
   WORK=/path/to/work goal/export_case_trace.sh <task> --out /path/to/Faster-YourProject/rba-trace --tarball none
   ```

3. If you get a solid speedup or a non-trivial optimization trajectory, open a [case submission](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/new?template=case-submission.yml).
4. An [automatic check](#the-automatic-check) comments on the issue with what it could verify from your repository. We review it. Once it is labelled `accepted`, open a pull request that adds **one file**: `cases/<project-slug>.yaml`.
5. When the pull request is merged, CI automatically updates the English/Chinese README tables, domain reports, SVG charts, PNG cards, and `docs/results/cases.json`, and you appear among this repository's contributors.

### What we look for

- **A frozen judge PASS.** `bench.py check --final` passes (bitwise or statistical) on the original workload, and the judge's hash is the one recorded before optimization started.
- **Complete `WORK_LOG.md` and full sanitized Agent Trace.** Every new case must include both the complete `WORK_LOG.md` (including failed, OOM, or rejected rounds) **and** the sanitized raw session trace (`sessions/*.sanitized.jsonl.gz`, not only a summary `TRACE.md`), exported via `goal/export_case_trace.sh`. Both the automatic issue verifier (`scripts/verify_case.py`) and the PR CI check enforce this.
- **A real gain or a trajectory worth reading.** A speedup that clears the judge's benefit gate, or rounds that teach something: what was tried, what the judge rejected and why.
- **Reproducibility.** A public repository and commands that reproduce the numbers. Extrapolated numbers are marked as estimates.

Labels: `needs-review` → `accepted` or `changes-requested`. Cases we consider for the benchmark also get `bench-candidate`. We may ask for logs or rerun the judge.

### Exporting `WORK_LOG.md` and sanitized Agent Trace (`goal/export_case_trace.sh`)

After a goal-mode run finishes, run one command from this repository:

```bash
# Default: exports to $WORK/<task>/rba-trace/ and $WORK/<task>/<task>-rba-trace.tar.gz
WORK=/path/to/work goal/export_case_trace.sh <task>

# Or export directly into your public case repository (skipping the tarball):
WORK=/path/to/work goal/export_case_trace.sh <task> --out /path/to/Faster-YourProject/rba-trace --tarball none
```

If you launched the optimizer outside `clawo` (for example via an external Claude Code subagent), pass the raw session JSONL explicitly:

```bash
WORK=/path/to/work goal/export_case_trace.sh <task> \
  --extra-session ~/.claude/projects/<project>/subagents/agent-<id>.jsonl \
  --out /path/to/Faster-YourProject/rba-trace --tarball none
```

What `goal/export_case_trace.sh` packages into `rba-trace/`:

| File | Content |
|---|---|
| `WORK_LOG.md` | Full round-by-round engineering log from `ws/WORK_LOG.md` (including failed/reverted rounds), sanitized |
| `SUPERVISOR.md` | Supervision and judge-integrity log (auto-discovered from the task or `<task>_formulation/` directory) |
| `final_check.json` | Authoritative final judge verdict (`clawo-final/latest/check.json`) |
| `judge.sha256` / `FINAL.json` | Launch judge digest manifest and final candidate pointer (when present) |
| `trace.json` | Machine-readable structured trace (`schema: rba-trace@1`): final verdict, token/tool telemetry, round timeline, redaction report |
| `TRACE.md` | Human-readable summary of the run, telemetry, tool breakdown, and round timeline |
| `sessions/*.sanitized.jsonl.gz` | Sanitized, gzip-compressed session JSONL from `home/.codex`, `home/.claude`, or `home/.gemini` |

Expected `rba-trace/` layout inside your repository:

```text
Faster-YourProject/
└── rba-trace/
    ├── WORK_LOG.md                         # REQUIRED: full round-by-round log (incl. failed/OOM/rejected rounds)
    ├── SUPERVISOR.md                       # Recommended: judge freeze, heartbeat audits, diff review
    ├── final_check.json                    # REQUIRED: authoritative check --final verdict
    ├── judge.sha256                        # Frozen judge manifest recorded before round 1
    ├── FINAL.json                          # Final candidate tree & switch pointer
    ├── TRACE.md                            # Auto-generated run summary & round table
    ├── trace.json                          # Auto-generated machine-readable summary (schema: rba-trace@1)
    └── sessions/
        └── 01-<engine>.sanitized.jsonl.gz  # REQUIRED: full sanitized raw session trace (codex / claude / agy)
```

<details>
<summary>Example auto-generated <code>rba-trace/TRACE.md</code> preview</summary>

```markdown
# `my-task` — ResearchBoost-Agent Optimization Trace

## Run Summary

| Field | Value |
|---|---|
| **Task** | `my-task` |
| **Agent engine(s)** | `claude` |
| **Model(s)** | `claude-opus-5-5` |
| **Final check verdict** | `PASS` (`final=True`, tier `N1`, speedup **4.7973×**) |
| **Frozen `evaluator_sha256`** | `758e79b1...` |
| **Candidate `source_digest`** | `0e639be4...` |
| **Session files exported** | `1` (`2956.6 KiB` gzipped from `13444.5 KiB`) |
| **LLM requests** | `717` |
| **Tool calls** | `719` (`Bash: 635`, `Read: 42`, `Write: 19`, ...) |

## Sanitization Audit
- **Redactions applied**: `{"path:generic": 9884, "secret:private_ip": 141}`
- **Residual secret self-check**: `0 hits` (`PASS`)
```

</details>

**Automatic security & size hygiene:**

- Credential files (`auth.json`, `.credentials.json`, `antigravity-oauth-token`, `*.env`, `*.pem`, `*.key`) are never copied.
- API keys (`sk-*`, `sk-ant-*`, `ghp_*`, `hf_*`, `AIza*`, `AKIA*`), OAuth/JWT tokens, `Bearer` headers, private IPs, and host/cluster user paths (`/home/<user>`, `/cpfs01/<user>`, `/pfs/...`) are automatically redacted, followed by a residual-secret self-audit.
- **Lossless compression (no truncation):** Session JSONLs are **never truncated** by default — every turn, thought/message, code read/write, and tool output is preserved 100% intact and losslessly compressed with standard `gzip` (`.sanitized.jsonl.gz`, typically ~4× smaller, e.g. ~1–5 MiB even for multi-hour runs with hundreds of turns — well under GitHub's 100 MiB file limit). Always review the bundle once before pushing to a public repository.

### The automatic check

When a case issue is opened or edited, a workflow reads the optimized repository and posts one comment, updated on every edit, with a row per check. It reads the records the repository commits; it does not rerun the judge, and it never runs code from the repository. Each row is PASS, MISMATCH, NOT FOUND (the repository has nothing to check), NOT APPLICABLE (for example gate 3 on a bitwise N0 case) or NOT AVAILABLE (the check cannot compute it, for example a judge hash defined in a form it does not know). Reviewers start from that comment and check by hand what it could not.

| Check | What it compares | What the repository needs |
|---|---|---|
| Judge manifest | every line of `judge.sha256` with the committed file | `judge.sha256`, taken before the agent started, and the judge files it lists |
| `evaluator_sha256` | the hash recomputed from the committed judge, with the final `check.json`, `task/formulation.json` and the issue | `bench/`, `task/` and `numerics/` as frozen (a `numerics/` taken unchanged from this repository at some commit can be left out) |
| `source_digest` | the candidate tree digest recomputed from the judged commit, with the final `check.json` | the judged tree as a commit, named in the issue's "Judged commit" |
| Final check | `status` PASS, `final` true, not `quick`, `n1` or `skip_timing`, tier N2 or below; its speedup with the issue's | the final check's `check.json` |
| Gate 3 | `numerics.trajectory.bound` recomputed with this repository's `numerics`, with the committed trajectory report | the final check's trajectory recordings in its directory, and the frozen trajectory file |
| Trajectory σ | σ recomputed from the reference recordings, with the frozen trajectory file | the reference trajectory recordings |
| Calibration | the leave-one-out of gate 3 (`numerics.trajectory.leave_one_out`, once this repository's `numerics` has it) on the legitimate variant and the control arm | their trajectory recordings, and the leave-one-out report (`numerics-trajectory-loo@1`) that names them |
| Agent trace | presence and JSONL validity of both `WORK_LOG.md` and at least one raw agent session trace (`*.jsonl` / `*.jsonl.gz`) | `WORK_LOG.md` and `rba-trace/sessions/*.sanitized.jsonl.gz` exported via `goal/export_case_trace.sh` (a summary `TRACE.md` alone reports `MISMATCH`) |

Records can be anywhere in the repository; the check finds them by file name and schema (`check.json`-style results with `status` and `evaluator_sha256`, `numerics-trajectory@1` recordings, `numerics-trajectory-frozen@2`). If the default branch holds none, it reads the branch that holds the most. To see the comment before you submit, run the same check:

```bash
python3 scripts/verify_case.py --repo https://github.com/you/Faster-Project --commit <judged commit> --issue-body issue.md
```

### The pull request (single-file YAML — zero merge conflicts)

Results are maintained from a single source of truth under [`cases/`](cases/). **Your pull request only needs to add one file: `cases/<project-slug>.yaml`.**

Do **not** edit `README.md`, `README.zh-CN.md`, `docs/results/*.md`, `docs/figures/*.svg`, or `docs/assets/readme/card-results-*.png` by hand — this avoids merge conflicts when multiple case PRs are open at the same time.

1. Copy [`cases/_template.yaml`](cases/_template.yaml) to `cases/<project-slug>.yaml` (lowercase kebab-case, e.g. `cases/faster-qwen3-tts.yaml`) and fill in your case fields:

   ```yaml
   project: Faster-YourProject
   domain: cv              # llm | mllm | img | vid | emb | sci | 3d | cv | omni
   speedup: 2.10           # number or [low, high] range
   tier: N1                # N0 | N1 | N2 | task | explore | manual
   chip: NVIDIA            # NVIDIA | MUSA | Ascend
   repo_url: https://github.com/you/Faster-YourProject
   contributor: you
   upstream_pr: null       # URL if merged into the upstream repo
   trace_url: https://github.com/you/Faster-YourProject/blob/main/rba-trace/WORK_LOG.md
   agent_trace_url: https://github.com/you/Faster-YourProject/tree/main/rba-trace  # must contain sessions/*.sanitized.jsonl.gz
   issue: 123
   hardware: "1 × NVIDIA H200 141GB"
   workload_en: "One-line description of the training workload"
   measurement_scope: "Steady-state iteration time (ref -> cand -> ref)"
   validation_summary: "Frozen judge PASS (Tier N1, statistical equivalence)"
   summary: |
     Brief summary of key bottlenecks, optimizations kept, failed/reverted rounds, and validation.
   ```

2. Validate locally before pushing:

   ```bash
   python3 scripts/build_results.py --validate-only --require-trace cases/<project-slug>.yaml
   ```

3. Commit with an email linked to your GitHub account (so GitHub credits you as a contributor) and open the pull request.
4. On the pull request, the `Results` GitHub Action validates your YAML, dry-runs the full generator, and uploads a rendered preview artifact (`results-preview`) without requiring you to commit generated files.
5. Once your PR is merged into `main`, the `Results` workflow automatically regenerates `README.md`, `README.zh-CN.md`, `docs/results/*.md`, `docs/results/cases.json`, the SVG figures, and stale PNG cards.

For a brand-new domain not yet listed in `cases/_domains.yaml`, ask a maintainer in your case issue to register it first (or include a one-block entry in `cases/_domains.yaml`).

## Other contributions

Bug reports, fixes and documentation are welcome as issues or pull requests. Questions: [Discord](https://discord.gg/qE7u3j9xzg) or the [WeChat group](docs/assets/wechat-group.png).
