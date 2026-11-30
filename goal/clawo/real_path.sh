#!/bin/bash
# The real-path check, run by claw-orchestrator after the final full check when run.sh was given REAL_PATH: the
# owner's short real training run on the candidate in ws/FINAL.json, inside the task's sandbox with the same GPUs.
# It covers what the judge does not exercise: saving and resuming a checkpoint, the real data pipeline, one-time
# startup cost (docs/judge.md, "Known limits of the judge").
#   usage: real_path.sh <task> "<gpu indices>" <script>
# The script runs in the sandbox from ws/ with TREE (the candidate directory), CONFIG (its switch file, or empty) and
# OUT (a directory under ws/runs/clawo-final/ for its outputs) set, and exits 0 when the run did what it should. Its
# output is this check's log; this wrapper adds the exit code and the wall time. It runs only after a final full check
# that passed: on any other verdict it exits at once, since the run is rejected either way.
set -uo pipefail
TASK=$1; GPUS=$2; SCRIPT=$3
HERE=$(cd "$(dirname "$0")" && pwd)
SANDBOX=$(cd "$HERE/../sandbox" && pwd)/sandbox.sh
W=${WORK:?set WORK}/$TASK/ws
[ -f "$SCRIPT" ] || { echo "no real-path script $SCRIPT"; exit 2; }
[ -f "$W/FINAL.json" ] || { echo "no FINAL.json in the workspace: the agent did not name a candidate"; exit 2; }
status=$(python3 - "$W/runs/clawo-final/latest/check.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    # Only a full --final check counts, as for accept.py.
    flags = ('final', 'n1', 'quick', 'skip_timing')
    if d.get('final') is True and not any(d.get(k) for k in flags[1:]):
        print(d.get('status') or 'none')
    else:
        print('from a run that was not a full --final check (' + ', '.join(f'{k}={d.get(k)}' for k in flags) + ')')
except (OSError, ValueError):
    print('missing')
PY
)
[ "$status" = PASS ] || { echo "real-path run not started: the final full check must have passed; its verdict is $status"; exit 3; }
read -r TREE CONFIG < <(python3 - "$W/FINAL.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(d.get('tree') or '', d.get('config') or '')
PY
)
[ -n "$TREE" ] || { echo "FINAL.json names no tree"; exit 2; }
OUT=runs/clawo-final/real-path-$(date +%m%d_%H%M%S)
mkdir -p "$W/$OUT"
echo "real-path run: tree=$TREE config=${CONFIG:-none} -> ws/$OUT"
start=$(date +%s)
"$SANDBOX" "$TASK" "$GPUS" env TREE="$TREE" CONFIG="$CONFIG" OUT="$OUT" bash "$SCRIPT"
rc=$?
echo "real-path run: exit $rc after $(( $(date +%s) - start )) s"
exit $rc
