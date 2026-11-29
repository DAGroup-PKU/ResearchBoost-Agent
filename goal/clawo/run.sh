#!/bin/bash
# Start one goal-mode run of <task> on claw-orchestrator: a /goal on one Codex thread, Claude Code session or
# Antigravity conversation inside the task's sandbox, judged by the task's frozen bench when the agent stops.
#   usage: run.sh <task> "<gpu indices>"
#
# Variables:
#   WORK                one directory per task: $WORK/<task>/{ws,home,logs}   (required)
#   MIN_SPEEDUP         the speedup the final judge must reach; the minimum stated in GOAL.md   (required)
#   ENGINE              codex | claude | agy   (default: what setup_home.sh recorded in $WORK/<task>/engine, else codex)
#   BENCH               the bench entry point inside ws/   (default bench/bench.py; RAE uses bench/run.py)
#   CHECK_TIMEOUT_MIN   wall clock for the final full check   (default 360)
#   REAL_PATH           optional: the owner's real-path script, written at formulation (template:
#                       goal/templates/real_path.sh.example). Copied into $WORK/<task>/clawo/ at launch and run by
#                       real_path.sh on the candidate after the final full check passed: a short real training run
#                       through the paths the judge does not exercise (checkpoint save and resume, the real data)
#   REAL_PATH_TIMEOUT_MIN   wall clock for it   (default 60)
#   MAX_REPAIRS         times a failed final check is sent back to the same thread   (default 1)
#   TOKEN_BUDGET        tokens the goal may spend   (default: none)
#   GOAL_TIMEOUT_MIN    wall clock for one goal pass   (default: none)
#   THREAD              start on this existing Codex thread, Claude Code session or Antigravity conversation, its
#                       history kept (to go on after a run was cancelled or failed for an infrastructure reason)
#   AGY_MODEL, AGY_EFFORT   Antigravity only: the model and effort the goal runs on (default: goal/agy.env's, else
#                       agy's own default)
#   CLAWO               the clawo CLI   (default clawo on PATH); `clawo serve` is started if it is not running
#   ASSETS, LOCAL, CODEX_ENV, CLAUDE_ENV, AGY_ENV, TOOLS, SANDBOX_MODE, SANDBOX_NET, BWRAP, RO_PATHS   passed on to
#                       sandbox.sh when set
#
# Writes $WORK/<task>/clawo/{objective.txt,contract.json,judge.sha256,run_id} (and real-path.sh with REAL_PATH).
# Follow the run with status.sh.
set -euo pipefail
TASK=$1; GPUS=$2
HERE=$(cd "$(dirname "$0")" && pwd)
SANDBOX=$(cd "$HERE/../sandbox" && pwd)/sandbox.sh
T=${WORK:?set WORK}/$TASK; W=$T/ws; C=$T/clawo
: "${MIN_SPEEDUP:?set MIN_SPEEDUP to the minimum speedup in GOAL.md}"
CLAWO=${CLAWO:-clawo}
ENGINE=${ENGINE:-$(cat "$T/engine" 2>/dev/null || echo codex)}
[ -f "$W/GOAL_LINE.txt" ] || { echo "no $W/GOAL_LINE.txt"; exit 1; }
case $ENGINE in
  codex) [ -f "$T/home/.codex/config.toml" ] || { echo "no Codex home for $TASK: run goal/setup_home.sh $TASK first"; exit 1; } ;;
  claude) [ -d "$T/home/.claude" ] || { echo "no Claude Code home for $TASK: ENGINE=claude goal/setup_home.sh $TASK first"; exit 1; } ;;
  agy) [ -d "$T/home/.gemini/config" ] || { echo "no Antigravity home for $TASK: ENGINE=agy goal/setup_home.sh $TASK first"; exit 1; } ;;
  *) echo "ENGINE must be codex, claude or agy"; exit 1 ;;
esac
CLAWO=$CLAWO "$HERE/serve.sh"
if [ "$ENGINE" = claude ] && ! "$CLAWO" goal --help | grep -q -- '--engine'; then
  echo "this claw-orchestrator cannot run a goal on Claude Code: npm install -g @enderfga/claw-orchestrator@latest"
  exit 1
fi
# On Antigravity the goal is agy's own /goal loop (clawo goal --native-goal, claw-orchestrator 7.38.0 or later), as it
# is Codex's and Claude Code's own on those engines.
if [ "$ENGINE" = agy ] && ! "$CLAWO" goal --help | grep -q -- '--native-goal'; then
  echo "this claw-orchestrator cannot run Antigravity's own /goal: npm install -g @enderfga/claw-orchestrator@latest"
  exit 1
fi
mkdir -p "$C" "$T/logs"

# The objective is the task's own /goal line. One sentence is added: the harness, not the agent, runs the final
# full check, so it has to be told which candidate to judge. It is worded as something the agent can finish:
# Claude Code's /goal is judged by a separate model against this text, and a goal that seems to wait for the
# harness's verdict could never be met from inside.
python3 - "$W/GOAL_LINE.txt" "$C/objective.txt" <<'PY'
import sys
line = open(sys.argv[1]).read().strip()
if line.startswith('/goal'):
    line = line[len('/goal'):].strip()
line += (' Keep FINAL.json in the workspace root at all times as {"tree": "<candidate directory>", "config":'
         ' "<switch file, or null without one>"}, naming the best version you have evidence for, and update it'
         ' whenever that changes: your working time is limited and you may be stopped at any time. After you stop,'
         ' the harness runs its own full check on that version with the frozen bench; you will not see that run,'
         ' and this goal does not wait for it.')
open(sys.argv[2], 'w').write(line + '\n')
PY

# The real-path script as it is now: the run keeps its own copy (read-only inside the sandbox), and the check pins
# that copy, so an edit to the original after launch changes nothing and an edit to the copy fails the check.
RP=
if [ -n "${REAL_PATH:-}" ]; then
  [ -f "$REAL_PATH" ] || { echo "REAL_PATH=$REAL_PATH does not exist"; exit 1; }
  RP=$C/real-path.sh; install -m 644 "$REAL_PATH" "$RP"
fi

# The judge as it is now, file by file: accept.py refuses a verdict from a judge that changed since launch.
(cd "$W" && find bench numerics task -type f ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum) \
  > "$C/judge.sha256"

# Codex and the checks are started by `clawo serve`, which does not have this shell's environment. Everything
# sandbox.sh reads is passed explicitly, in front of each command.
ENVP=(/usr/bin/env "WORK=$WORK")
for v in ASSETS LOCAL CODEX_ENV CLAUDE_ENV AGY_ENV TOOLS SANDBOX_MODE SANDBOX_NET BWRAP RO_PATHS; do
  if [ -n "${!v:-}" ]; then ENVP+=("$v=${!v}"); fi
done

# The checks are written here, by the caller; the agent never sees or edits them.
python3 - "$C/contract.json" "$HERE" "$SANDBOX" "$TASK" "$GPUS" "${BENCH:-bench/bench.py}" "$MIN_SPEEDUP" \
  "${CHECK_TIMEOUT_MIN:-360}" "$RP" "${REAL_PATH_TIMEOUT_MIN:-60}" "${ENVP[@]}" <<'PY'
import hashlib, json, os, sys
out, here, sandbox, task, gpus, bench, min_speedup, minutes, real_path, real_minutes, *envp = sys.argv[1:]
# The final check's own programs, and the judge digests accept.py compares against, as they are now. The digests
# go into the check's arguments, so they are kept in clawo's run record (outside the sandbox, whose HOME is a
# tmpfs) and in the contract's fingerprint: a script or judge.sha256 that changed since launch, by a pull of this
# repository or otherwise, fails this check, which runs first, so the full check is not spent on it.
pinned = [f'{here}/judge.sh', f'{here}/accept.py', sandbox, os.path.join(os.path.dirname(out), 'judge.sha256')]
if real_path:
    pinned += [f'{here}/real_path.sh', real_path]
digests = [f'{hashlib.sha256(open(p, "rb").read()).hexdigest()}  {p}' for p in pinned]
json.dump({
    'id': f'{task}-final-check',
    # The bench is the only verdict; the runtime's test-file snapshot does not apply to a judged workspace.
    'protectTests': False,
    'checks': [
        {'id': 'harness-unchanged', 'type': 'command', 'cmd': 'sh',
         'args': ['-c', 'printf "%s\\n" "$@" | sha256sum -c -', 'sh', *digests], 'timeoutMs': 60_000},
        {'id': 'full-check', 'type': 'command', 'cmd': envp[0],
         'args': [*envp[1:], f'{here}/judge.sh', task, gpus, bench], 'timeoutMs': int(float(minutes) * 60_000)},
        {'id': 'accept', 'type': 'command', 'cmd': envp[0],
         'args': [*envp[1:], 'python3', f'{here}/accept.py', task, min_speedup], 'timeoutMs': 60_000},
    ] + ([
        # The owner's short real training run on the accepted candidate: runs only after a full check that passed.
        {'id': 'real-path', 'type': 'command', 'cmd': envp[0],
         'args': [*envp[1:], f'{here}/real_path.sh', task, gpus, real_path],
         'timeoutMs': int(float(real_minutes) * 60_000)},
    ] if real_path else []),
}, open(out, 'w'), indent=1)
PY

LAUNCH=()
for a in "${ENVP[@]}" "$SANDBOX" "$TASK" "$GPUS"; do LAUNCH+=(--launcher "$a"); done
args=(goal --objective-file "$C/objective.txt" --cwd "$W" "${LAUNCH[@]}"
      --sandbox danger-full-access --contract "$C/contract.json"
      --max-repairs "${MAX_REPAIRS:-1}" --json)
# The engine is always named: a goal that names none runs on clawo's configured default engine, which is Claude
# Code out of the box from clawo 7.30.0. A clawo whose goal has no --engine flag runs Codex only.
if "$CLAWO" goal --help | grep -q -- '--engine'; then args+=(--engine "$ENGINE"); fi
if [ -n "${THREAD:-}" ]; then args+=(--thread "$THREAD"); fi
if [ -n "${TOKEN_BUDGET:-}" ]; then args+=(--token-budget "$TOKEN_BUDGET"); fi
if [ -n "${GOAL_TIMEOUT_MIN:-}" ]; then args+=(--goal-timeout "$GOAL_TIMEOUT_MIN"); fi
if [ "$ENGINE" = agy ]; then
  args+=(--native-goal)
  # The model and effort: this shell's AGY_MODEL / AGY_EFFORT, else the env file's (read in a clean subshell so the
  # key in it stays out of this shell while honoring quotes, exports and comments).
  AGYF=${AGY_ENV:-$HERE/../agy.env}
  agy_setting() {
    if [ -f "$AGYF" ]; then
      env -i PATH="$PATH" bash -c 'set +u; . "$1" 2>/dev/null || exit 0; printf "%s" "${!2:-}"' _ "$AGYF" "$1"
    fi
  }
  MODEL=${AGY_MODEL:-$(agy_setting AGY_MODEL)}; EFFORT=${AGY_EFFORT:-$(agy_setting AGY_EFFORT)}
  if [ -n "$MODEL" ]; then args+=(--model "$MODEL"); fi
  if [ -n "$EFFORT" ]; then args+=(--effort "$EFFORT"); fi
fi
"$CLAWO" "${args[@]}" | tee "$C/start.json"
python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["runId"])' "$C/start.json" > "$C/run_id"
echo "run $(cat "$C/run_id") ($ENGINE); follow it with goal/clawo/status.sh $TASK"
