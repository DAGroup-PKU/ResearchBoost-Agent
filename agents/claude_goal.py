"""Claude Code's native `/goal` mode for the bench's harness (agents/claude_code_rba.py, harness=rba).

The task statement with the round-protocol addendum is longer than a goal condition may be (4,000 characters), so it
goes into Claude Code's user memory, `$CLAUDE_CONFIG_DIR/CLAUDE.md` (Harbor points CLAUDE_CONFIG_DIR at the agent log
directory's sessions/; Claude Code loads that file in `--print` mode too), with a read-only copy at TASK_COPY. The
first prompt is `/goal <condition>`: Claude Code then keeps taking turns, and after each one a small model without
tools judges the condition from the conversation alone. The condition below mirrors the harness's stop rules that
the agent can see (NO-HEADROOM; the time is not shown to it) and asks for a round summary at the end of every turn,
so that the evaluator can see it.

Measured with Claude Code 2.1.309 (`claude --print`, prompt on stdin, DeepSeek's Anthropic endpoint):
`/goal` from stdin runs its loop in one invocation; `--continue` restores a goal that is still active (also after an
interrupted run); `--max-turns` counts the goal's turns; `total_cost_usd` is cumulative over a resumed session. The
session log records every goal event as an `attachment` of type `goal_status`:

    set           {"met": false, "sentinel": true}
    not yet met   {"met": false, "reason": ...}
    met           {"met": true, "reason": ...}
    impossible    {"met": false, "failed": true, "reason": ...}
    cleared       {"met": true, "sentinel": true}   (and a "Goal cleared: ..." local command)

/goal arrived in 2.1.139; 2.1.274 fixed an active goal being lost when resuming a session that had compacted, which
a five-hour run will do, so use 2.1.274 or later.
"""
from collections.abc import Iterable
import json
from pathlib import Path
from typing import Any

from . import rba_harness

GOAL_MAX_CHARS = 4000
MIN_VERSION = "2.1.139"          # /goal added
RECOMMENDED_MIN_VERSION = "2.1.274"   # an active goal survives resuming a compacted session
TASK_COPY = rba_harness.DEADLINE_DIR + "/task.md"
MEMORY_FILENAME = "CLAUDE.md"

GOAL_STATES = ("active", "met", "impossible", "cleared")


def version_tuple(version: str | None) -> tuple[int, ...] | None:
    """(2, 1, 309) from "2.1.309" or "2.1.309 (Claude Code)"; None when unknown."""
    import re
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", version or "")
    return tuple(int(part) for part in match.groups()) if match else None


def goal_support(version: str | None) -> tuple[bool, str | None]:
    """Whether to use /goal with this Claude Code version, and a note for the harness record."""
    found = version_tuple(version)
    if found is None:
        return True, f"Claude Code version unknown; /goal needs {MIN_VERSION}+, {RECOMMENDED_MIN_VERSION}+ advised"
    if found < version_tuple(MIN_VERSION):
        return False, f"Claude Code {version} has no /goal (added in {MIN_VERSION}): the harness's continuation only"
    if found < version_tuple(RECOMMENDED_MIN_VERSION):
        return True, (f"Claude Code {version} may lose an active goal when resuming a compacted session (fixed in "
                      f"{RECOMMENDED_MIN_VERSION})")
    return True, None


def goal_condition(threshold_min: float, full_budget: bool = False) -> str:
    """The /goal condition: the same for every task (the task itself is in CLAUDE.md). The agent is not told its
    time, so the time never meets the goal: the run ends when Harbor stops it at the deadline. threshold_min is kept for the callers; the condition does not use it."""
    head = (
        "Work on the optimization task in your instructions (your CLAUDE.md user memory: the task statement and its "
        f"round protocol; a copy is at {TASK_COPY}), one round after another, until you are stopped: your working "
        "time is limited, you are not told how much is left, and when it ends your processes are stopped without "
        "warning. End every turn with a short summary of the round: what you changed, the `time` result, and what you "
        f"appended to {rba_harness.WORK_LOG} and committed. The evaluator of this goal cannot run tools, so it judges "
        "only what you print. ")
    # full_budget is kept for the callers: no reply ends a run early any more (user decision 2026-11-05).
    return head + (
        "This goal is never met while you work: the run uses all of your working time, and no reply ends it "
        "early. A failed or no-gain round never makes the goal impossible: log it and start the next round, "
        "moving on to the expensive levers (rewrites, fused or custom kernels) when the cheap ones are exhausted.")


def goal_command(threshold_min: float, full_budget: bool = False) -> str:
    condition = goal_condition(threshold_min, full_budget)
    if len(condition) > GOAL_MAX_CHARS:
        raise ValueError(f"goal condition of {len(condition)} characters; Claude Code allows {GOAL_MAX_CHARS}")
    return "/goal " + condition


def memory_text(prompt: str) -> str:
    """CLAUDE.md: the whole task (statement, test notes, addendum), as the agent would otherwise get it."""
    return ("# Your task\n\n"
            "This is the task you work on under the active /goal. It is the complete task statement; the round "
            "protocol at its end is part of it.\n\n" + prompt.rstrip("\n") + "\n")


def goal_events(lines: Iterable[str]) -> list[dict[str, Any]]:
    """The goal events of a Claude Code session log, in order: each `goal_status` attachment, and a `cleared` marker
    for a "Goal cleared" message (also the one after an unrecoverable error)."""
    events = []
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        attachment = record.get("attachment") if record.get("type") == "attachment" else None
        if isinstance(attachment, dict) and attachment.get("type") == "goal_status":
            events.append(attachment)
        elif record.get("type") == "system" and "Goal cleared" in str(record.get("content") or ""):
            events.append({"type": "goal_cleared"})
    return events


def goal_state(events: list[dict[str, Any]]) -> str | None:
    """`active`, `met`, `impossible` or `cleared` after the last goal event; None without any."""
    for event in reversed(events):
        if event.get("type") == "goal_cleared":
            return "cleared"
        if event.get("type") != "goal_status":
            continue
        if event.get("failed"):
            return "impossible"
        if event.get("met"):
            return "cleared" if event.get("sentinel") else "met"
        return "active"
    return None


def goal_evaluations(events: list[dict[str, Any]]) -> int:
    """How many times the evaluator judged the condition (each verdict carries a reason)."""
    return sum(1 for event in events if event.get("type") == "goal_status" and "reason" in event)


def session_goal_events(sessions_dir: Path) -> list[dict[str, Any]]:
    """Goal events of the main session logs under <CLAUDE_CONFIG_DIR>/projects (subagent logs excluded)."""
    events: list[dict[str, Any]] = []
    root = Path(sessions_dir) / "projects"
    if not root.is_dir():
        return events
    for path in sorted(p for p in root.rglob("*.jsonl") if "subagents" not in p.parts):
        try:
            with path.open(errors="replace") as handle:
                events += goal_events(handle)
        except OSError:
            continue
    return events


class GoalContinuationPolicy(rba_harness.ContinuationPolicy):
    """The harness's stop rules, plus: a run whose goal was met with NO-HEADROOM in its last reply ends the run (the
    condition's case (b)); a goal met or cleared otherwise while time remains is set again."""

    def stop_reason(self, turns, now, deadline):
        reason = super().stop_reason(turns, now, deadline)
        if reason is not None or not turns:
            return reason
        last = turns[-1]
        if not self.full_budget and last.extra.get("goal_state") == "met" and last.no_headroom:
            return f"goal met with {rba_harness.NO_HEADROOM_MARKER}"
        return None
