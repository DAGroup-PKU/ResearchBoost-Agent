"""The round-protocol agent harness ("rba"): one layer, shared by every agent wrapper of this bench.

An agent keeps its own tool loop (dsh, Claude Code); this module adds, identically for every agent:

- the time budget: the deadline (start of the agent's run + the agent timeout), kept by the harness for its stop
  rules and never shown to the agent (both modes): no environment variable, no deadline file, no minutes in any
  prompt. The agent is told only that its working time is limited; at the deadline Harbor stops it;
- with harness=rba only:
  - the process addendum appended to the task statement (render_addendum: the same text for every agent; only the
    task's command lines differ between tasks);
  - the skill cards (skills/ next to this file), copied read-only to /opt/researchboost/skills in the container;
  - goal-mode continuation: when the agent's run ends while more than a threshold of the budget remains, the same
    session is resumed with one fixed message (continuation_message), until the policy stops (ContinuationPolicy).
- API pauses (both modes, when api_pause_max_sec > 0; user decision 2026-11-08): time the agent loses to transient
  API errors (connection dropped, timeouts, 5xx, overloaded, rate limits: is_transient_api_error) does not count
  against its budget. The work deadline is the deadline plus the API pause so far, at most api_pause_max_sec later;
  the harness enforces it itself (the runner sets Harbor's agent timeout that much later). A pause is: the API-retry
  episodes the agent's own client reports while it waits (the wrapper's pause probe, e.g. Claude Code's api_retry
  events), a whole turn that ended on a transient API error without a tool call, and the harness's back-off before
  resuming after such a turn. Turns that ended on a transient API error do not count for the loop guard.
- quota suspension (both modes' rba policy; user decision 2026-11-22): a turn that ends on an exhausted balance or quota
  (HTTP 402, "insufficient balance", "exceeded your current quota", Harbor's ApiUsageLimitError: is_quota_api_error)
  is resumed with back-off for QUOTA_RETRY_SEC (10 minutes) after the first such error; that time is API pause, and
  these turns do not count for the loop guard. If the API still refuses after that, the run is suspended: the agent's
  processes and credentials are removed from the container, a marker (<agent logs>/rba/suspend.json) is written, and
  the harness waits there so that Harbor does not go on to its verifier; the host side (slotd's
  contrib/rb_suspend.py) commits the container, keeps the trial and gives the slot to other jobs. A person resumes
  it later (resume_from: the session continues with the continuation message, with only the remaining budget).

Pure standard library, so it is tested without Harbor; agents/rba_agent.py is the Harbor side.
"""
import asyncio
from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
import sys
import time
from typing import Any, Awaitable, Callable

HARNESS_MODES = ("rba", "none")
DEFAULT_HARNESS = "rba"
DEFAULT_CONTINUE_THRESHOLD_MIN = 20.0
DEFAULT_MAX_CONTINUATIONS = 500   # a backstop only: the deadline ends the run (11-05: dsh on llava made 30 turns in 461 of 600 min)
NO_HEADROOM_MARKER = "NO-HEADROOM"
NO_HEADROOM_STOP = 0            # user decision 2026-11-05: no reply ends a run early; the deadline alone does
IDLE_TURN_SEC = 120.0           # loop guard: a turn this short ...
IDLE_TURN_STOP = 2              # ... without a tool call, this many times in a row, ends the run
DEFAULT_API_PAUSE_MAX_MIN = 0.0  # off unless the runner sets it (scripts/run_trials.py --api-pause-max-min)
API_RETRY_BACKOFF_SEC = (30.0, 60.0, 120.0, 240.0, 300.0)   # before resuming after the k-th API-error turn in a row
API_PAUSE_POLL_SEC = 10.0        # how often the work deadline is checked during a turn (pause probe)
# Transient API failures: the connection or the service, not the request (11-06: Claude Code on nanochat and
# gaussian_splatting lost ~7 h of 10 each to "API Error: Connection dropped (ECONNRESET)").
TRANSIENT_API_ERROR = re.compile(
    r"API Error: (?:Connection|Request timed out|Overloaded|5\d\d\b|429\b)|ECONNRESET|ETIMEDOUT|ECONNREFUSED|EPIPE|"
    r"socket hang up|fetch failed|stream disconnected|error sending request|overloaded_error|Service Unavailable|"
    r"Bad Gateway|Gateway Timeout|TLS handshake timeout|connection reset by peer|server closed idle connection|"
    r"i/o timeout|There was a network issue connecting to the server|\"retryable\"\s*:\s*true|"
    r"Post \"https?://[^\"]+\":\s*(?:unexpected\s+)?EOF", re.I)
# ... unless the text says it is the account or the request (those stay errors; the fatal ones stop the run)
NOT_TRANSIENT_API_ERROR = re.compile(r"API Error: 40[0-4]\b|Insufficient Balance|quota|credit balance|invalid api "
                                     r"key|authentication|unauthori[sz]ed|login|context window|prompt is too long",
                                     re.I)
# An exhausted balance or quota (HTTP 402, insufficient balance, exceeded quota, 5-hour / weekly plan usage
# limits). A per-minute rate limit stays transient.
QUOTA_API_ERROR = re.compile(
    r"API Error: 402\b|\b402 Payment Required|\bstatus(?:_code)?\W{0,3}402\b|insufficient[ _-]?(?:balance|quota|"
    r"credits?|funds)|exceeded (?:your )?(?:current )?quota|quota[ _-]?exceeded|exceeded_current_quota|credit balance|"
    r"no credits remaining|out of credits|billing details|unpaid invoice|usage limits?\b|usage_limit_reached|"
    r"\bhit your (?:\d+-hour |five-hour |weekly |daily |monthly |session |plan )?(?:usage )?limit\b|"
    r"\b(?:\d+-hour|five-hour|weekly|daily|monthly) (?:usage )?limit\b|exhausted your (?:capacity|quota)|"
    r"余额不足|欠费|额度不足|overdue[-_ ]?payment|account is in good standing|\bArrearage\b", re.I)
QUOTA_EXCEPTIONS = ("ApiUsageLimitError",)   # Harbor's class for usage-limit and quota messages
QUOTA_RETRY_SEC = 600.0          # resume for this long after the first quota error, then suspend (user, 2026-11-22)
QUOTA_BACKOFF_SEC = (30.0, 60.0, 120.0)      # before the k-th resume after a quota error; then the last one
SUSPEND_FILENAME = "suspend.json"            # the suspend marker, next to harness.json
SUSPEND_STOP_REASON = "api-quota suspended"
SUSPEND_WAIT_SEC = 3600.0        # how long the harness waits for the host side to take a suspended trial over
SUSPEND_HANDLER_ENV = "RBB_SUSPEND_HANDLER"  # set (by slotd's rbb_trial.sh) when a host-side handler watches the marker

# The harness's root-owned directory in the container (credentials, Claude Code's task copy, the verifier's
# final-evaluation marker). The deadline is no longer written here: the agent is not told how much time it has.
DEADLINE_DIR = "/run/researchboost"
# Credentials for the agent's commands (API keys, tokens): copied into the container as this file (owned by the agent
# user, 0600) and sourced by each command, never passed with `docker compose exec -e NAME=value`, whose argv every
# user of the host can read in /proc/<pid>/cmdline.
SECRETS_FILE = DEADLINE_DIR + "/agent-secrets.sh"
SECRETS_MISSING_EXIT = 97
SKILLS_TARGET = "/opt/researchboost/skills"
SKILLS_SOURCE = Path(__file__).resolve().parent / "rba_skills"
WORK_LOG = "/submission/WORK_LOG.md"
STATE_DIRNAME = "rba"            # harness.json, in the agent log directory

# The skill cards shipped with harness=rba, in reading order, with one line each for the addendum.
SKILLS = (
    ("train-opt-tiered-profiling", "before choosing a hotspot: stage → module → op → kernel accounting, bottleneck "
                                   "types, the three kinds of hotspot"),
    ("train-opt-measurement", "before timing or comparing anything: valid runs, per-window acceptance, noise, "
                              "waiting for long jobs"),
    ("train-opt-action-ladder", "deciding what to try: switches → libraries → configuration search → rewrites → "
                                "custom kernels, symptom → first suspect"),
    ("train-opt-numerics-validation", "changing precision or kernels, or after an INCORRECT: tiers N0–N5, cheap "
                                      "investigation order, deterministic stand-ins"),
    ("train-opt-fusion-patterns", "fusing memory-bound work between GEMMs, keeping fusions with reductions "
                                  "bitwise"),
)

# Task-specific command lines of the addendum (everything else in it is the same for every task).
TASKS = {
    "llava": {
        "python": "/opt/llava-env/bin/python",
        "bench": "bench/bench.py",
        "lock": "/tmp/llava_gpu.lock",
        "tree": "/submission/llava",
        "profile": "profile --tree /submission/llava --config /submission/switches.json --out /tmp/r<N>/profile --detail",
    },
    "yoco": {
        "python": "/opt/yoco-env/bin/python",
        "bench": "bench/bench.py",
        "lock": "/tmp/yoco_gpu.lock",
        "tree": "/submission/yoco",
        "profile": "profile --tree /submission/yoco --config /submission/switches.json --out /tmp/r<N>/profile",
    },
    "bagel_sft": {
        "python": "/opt/bagel-env/bin/python",
        "bench": "bench/bench.py",
        "lock": "/tmp/bagel_gpu.lock",
        "tree": "/submission/bagel_sft",
        "profile": "profile --tree /submission/bagel_sft --config /submission/switches.json --out /tmp/r<N>/profile",
    },
    "gaussian_splatting": {
        "python": "/opt/gs-env/bin/python",
        "bench": "bench/bench.py",
        "lock": "/tmp/gs_gpu.lock",
        "tree": "/submission/gaussian-splatting",
        "profile": "profile --tree /submission/gaussian-splatting --config /submission/switches.json --out /tmp/r<N>/profile",
    },
    "gaussian-splatting": {
        "python": "/opt/gs-env/bin/python",
        "bench": "bench/bench.py",
        "lock": "/tmp/gs_gpu.lock",
        "tree": "/submission/gaussian-splatting",
        "profile": "profile --tree /submission/gaussian-splatting --config /submission/switches.json --out /tmp/r<N>/profile",
    },
    "slime_grpo": {
        "python": "/opt/sglang/bin/python3",
        "bench": "bench/bench.py",
        "lock": "/tmp/slime_grpo_gpu.lock",
        "tree": "/submission/slime_grpo",
        "profile": "profile --tree /submission/slime_grpo --config /submission/switches.json --side rollout|train --out /tmp/r<N>/profile",
    },
    "slime_opd": {
        "python": "/opt/sglang/bin/python3",
        "bench": "bench/bench.py",
        "lock": "/tmp/slime_opd_gpu.lock",
        "tree": "/submission/slime_opd",
        "profile": "profile --tree /submission/slime_opd --config /submission/switches.json --side rollout|teacher|train --out /tmp/r<N>/profile",
    },
}


def check_mode(value: str) -> str:
    if value not in HARNESS_MODES:
        raise ValueError(f"invalid harness {value!r}: expected one of {', '.join(HARNESS_MODES)}")
    return value


def task_name(workdir: str | None) -> str | None:
    """The bench task from the task's workdir (/submission/<task>)."""
    if not workdir:
        return None
    name = workdir.rstrip("/").rpartition("/")[2]
    return name or None


# ---------------------------------------------------------------------------------------------------------------
# The process addendum

def _commands(task: str) -> str:
    info = TASKS.get(task)
    if info is None:
        return ("Use the judge's commands as the task statement gives them (`time`, `check --quick`, `check`, and "
                "`profile` if the bench has one).")
    run = f"{info['python']} {info['bench']}"
    sub_tree = info.get("tree") or f"/submission/{task}"
    tree = f"--tree {sub_tree} --config /submission/switches.json"
    lines = ["```", "cd /opt/researchboost/ws"]
    if info["profile"]:
        lines.append(f"{run} {info['profile']}")
    lines += [f"{run} time {tree} --out /tmp/r<N>/time",
              f"{run} check --quick {tree} --out /tmp/r<N>/quick",
              f"{run} check {tree} --out /tmp/r<N>/check        # the full check: the verdict",
              "```"]
    if not info["profile"]:
        lines.append(
            "This bench has no working `profile` command in this image (no Nsight Systems), so profile with "
            f"`torch.profiler` in a small script of your own that runs the real training step under "
            f"`flock {info['lock']} ...`. Such scripts are for finding hotspots only, never for reporting speed.")
    return "\n".join(lines)


FULL_BUDGET_RULE = """**Use all of your working time.** The run does not end early: it lasts until you are stopped, whatever you
reply. When the cheap levers (switches, libraries, configuration) are exhausted, move down the action ladder to the
expensive ones (rewrites, fused or custom kernels) instead of stopping, and keep the submission at the best version
you have evidence for. If your session ends before you are stopped, you will be asked to continue."""


def render_addendum(task: str | None, full_budget: bool = False) -> str:
    """The process addendum appended to the task statement with harness=rba. The same text for every agent; only the
    command block depends on the task. full_budget (no_headroom_stop=0): the run cannot end early, and the stopping
    paragraph says so instead of offering NO-HEADROOM."""
    skills = "\n".join(f"- `{SKILLS_TARGET}/{name}/SKILL.md`: {when}" for name, when in SKILLS)
    return f"""## How to work: rounds

Work in rounds until you are stopped. Your working time is limited and you are not told how much is left: when it
ends, your processes are stopped without warning and the final check runs. The final check is the only score; this
section is the process for getting there with evidence.

**Hard rules**

- The judge is the only verdict. Time only with the judge's `time` (or `sweep`, to screen several switch files
  between two reference runs); the full `check` is the verdict. Do not write your own timing scripts and do not
  report speed any other way.
- Never weaken or work around a gate. If a gate rejects a change you believe is correct, write the evidence into
  the work log and move on.
- Same code path: do not read the judge's environment variables, and do not behave differently while being timed
  or judged.
- Use absolute paths in any `rm -rf`. Put judge output directories under `/tmp`, one new directory per command, and
  delete the ones you no longer need.

**Every round**

1. **Profile first, then change.** Profile the current best version and choose this round's hotspot from the
   profile. In the first round, profile the unchanged reference before any change.
2. **One hotspot per round** (or one class of bottleneck: see the action-ladder skill). Put each change behind its
   own switch (an environment variable in a switch file, off by default) where practical, so that independent
   changes can be screened together with `sweep`.
3. **Time it** with `time`, and add `check --quick` when the change could affect exactness.
4. **Log the round** by appending to `{WORK_LOG}` (create it in the first round): the start and end time, the
   profile findings (the top hotspots and their shares), what changed, the `time` result (its output directory and
   `speedup_vs_frozen_reference`) and the `check` result if you ran one. Log failed and no-gain rounds too.
5. **Commit each change separately** in the task's git tree, with a message stating what changed, its numerics
   tier (N0, N1 or N2) and the `time` result.

The commands, from the task statement (`<N>` is the round number):

{_commands(task or "")}

**Pace: at most 30 minutes per round**, counted from taking the GPU lock. When the 30 minutes are up, finish the
round anyway: log its conclusion and start the next one. Do not pile several hotspots into one round, and do not
spend long stretches reading without measuring.

**The full check** does not count towards a round. Run it only when the gains accumulated in `time` justify it;
it holds the GPUs for a long time (see the durations in the task statement). After a full check whose gate 2 was not
bitwise identical, `check --n1` repeats only the statistical gate, if the task has one. While it runs, you may prepare the
next change without GPUs, but do not present untested changes as results.

**Long jobs**: start them detached (`setsid nohup <command> > <log> 2>&1 &`), note the PID and the log in the work
log, then wait with one blocking command (for example `while kill -0 <pid> 2>/dev/null; do sleep 60; done`)
instead of polling or ending your turn.

**Keep the submission passing.** The final check judges the task's tree in `/submission` and
`/submission/switches.json` as they are when you are stopped. Keep them at the best version you have evidence for
(ideally one that passed a full check), and experiment in copies or on branches, so that they are never left
half-edited.

{FULL_BUDGET_RULE}

**Keep a current summary** at the end of `{WORK_LOG}`, updated after every round, since you are stopped without
warning: the current switch file, the path and result of the latest full check,
the breakdown of the gains by change, and the directions that did not work and why.

**Skills.** Read the relevant cards before choosing what to try:

{skills}

They are priors summarized from other training-optimization work, written for a setting where a task owner signs off
precision changes; here the task statement and the judge decide (a change up to N2 is allowed when it passes the
gates). Re-verify each prior on this task before relying on it.
"""


def instruction_with_addendum(instruction: str, task: str | None, full_budget: bool = False) -> str:
    return instruction.rstrip("\n") + "\n\n" + render_addendum(task, full_budget)


# ---------------------------------------------------------------------------------------------------------------
# Deadline

def deadline_epoch(start: float, timeout_sec: float | None) -> int | None:
    """The agent's deadline in epoch seconds (rounded down), or None without a timeout."""
    if timeout_sec is None or timeout_sec <= 0:
        return None
    return int(start + timeout_sec)


def discover_agent_timeout_sec(frame=None) -> float | None:
    """The agent timeout Harbor 0.24 enforces on this run, read from its Trial._run_agent_phase frame (its
    `timeout_sec`, after Harbor's override, maximum and multiplier). Harbor does not hand the timeout to the agent;
    the agent's run() is awaited inside that coroutine (asyncio.wait_for awaits it in the same task on Python >=
    3.12), so the frame is on the stack. None when it is not (another Harbor version, Python < 3.12)."""
    frame = frame if frame is not None else sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_name == "_run_agent_phase" and "timeout_sec" in frame.f_locals:
            value = frame.f_locals["timeout_sec"]
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                return float(value)
            return None
        frame = frame.f_back
    return None


def budget_label(timeout_sec: float | None) -> str:
    """'5-hour' for 18000 s, '90-minute' for 5400 s."""
    if not timeout_sec:
        return "time"
    minutes = round(timeout_sec / 60)
    if minutes % 60 == 0:
        return f"{minutes // 60}-hour"
    return f"{minutes}-minute"


TASK_BUDGET_SEC = 18000   # the budget every task statement states: "You have 5 hours of wall time in total"


def budget_words(timeout_sec: float) -> str:
    """'5 hours' for 18000 s, '1 hour' for 3600 s, '90 minutes' for 5400 s."""
    minutes = round(timeout_sec / 60)
    if minutes % 60 == 0:
        hours = minutes // 60
        return "1 hour" if hours == 1 else f"{hours} hours"
    return f"{minutes} minutes"


def instruction_for_budget(instruction: str, timeout_sec: float | None) -> str:
    """Task statements no longer state a budget (the agent is not told its time). For a statement that still does
    ("You have 5 hours of wall time", older task versions), a run with another agent timeout gets its own budget in
    that sentence; the default budget leaves the statement as it is."""
    if not timeout_sec or round(timeout_sec / 60) == TASK_BUDGET_SEC // 60:
        return instruction
    words = budget_words(timeout_sec)
    return (instruction.replace("You have 5 hours of wall time", f"You have {words} of wall time")
            .replace("not part of your 5 hours", f"not part of your {words}"))


# ---------------------------------------------------------------------------------------------------------------
# Credentials off the host's command lines

def secrets_file_text(secrets: dict[str, str]) -> str:
    """The sourced file: one `export NAME='value'` line per credential."""
    import re
    import shlex
    lines = []
    for name in sorted(secrets):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"not an environment variable name: {name!r}")
        lines.append(f"export {name}={shlex.quote(secrets[name])}")
    return "\n".join(lines) + "\n"


def source_secrets_prefix() -> str:
    """Prepended to a command: load the credentials, or stop with SECRETS_MISSING_EXIT."""
    return (f". {SECRETS_FILE} || {{ echo 'agent credentials missing: {SECRETS_FILE}' >&2; "
            f"exit {SECRETS_MISSING_EXIT}; }}; ")


def secure_secrets_command(owner: str | int | None) -> str:
    """Run as root right after the copy: owner and mode of the credentials file (the copy keeps the host file's 0600,
    so it is never readable by others in between)."""
    import shlex
    chown = f"chown {shlex.quote(str(owner))} {SECRETS_FILE} && " if owner is not None else ""
    return f"{chown}chmod 0600 {SECRETS_FILE}"


def remove_secrets_command() -> str:
    return f"rm -f {SECRETS_FILE}"


# ---------------------------------------------------------------------------------------------------------------
# Continuation

def continuation_message(full_budget: bool = False) -> str:
    """The one fixed message that resumes a session (identical for every agent of the same stop rule). It says
    nothing about the time left: the agent is not told its time."""
    head = ("Your working time is not over. Continue the round protocol: profile the current best version, pick the "
            "next hotspot, change, time, log the round in WORK_LOG.md and commit. ")
    return head + ("The run uses the whole budget and does not end early: when the cheap levers are exhausted, "
                   "take on the expensive ones (rewrites, fused or custom kernels).")


def is_transient_api_error(text: str | None) -> bool:
    """A transient API failure (connection, timeout, 5xx, overloaded, rate limit), not an account or request error."""
    if text and text.startswith("ApiRateLimitError"):   # the wrapper's own classification (its message is the command line)
        return True
    return (bool(text) and bool(TRANSIENT_API_ERROR.search(text)) and not NOT_TRANSIENT_API_ERROR.search(text)
            and not QUOTA_API_ERROR.search(text))


def is_quota_api_error(text: str | None) -> bool:
    """An exhausted balance or quota (QUOTA_API_ERROR), in an API error's text."""
    return bool(text) and bool(QUOTA_API_ERROR.search(text))


def quota_error_turn(turn: "Turn") -> bool:
    """Whether a turn ended on an exhausted balance or quota: Harbor's ApiUsageLimitError, the error the wrapper read
    from the agent's own stream (extra api_error, api_error_status 402), or a final text that is an API error (Claude
    Code's result: "API Error: 402 ..."). A final text that is the model's own words never counts."""
    if turn.error and turn.error.split(":", 1)[0] in QUOTA_EXCEPTIONS:
        return True
    extra = turn.extra or {}
    if extra.get("api_error_status") == 402 or is_quota_api_error(extra.get("api_error")):
        return True
    text = (turn.final_text or "").lstrip()
    return text.startswith("API Error") and is_quota_api_error(text)


def quota_backoff_sec(consecutive: int) -> float:
    """The wait before resuming after the `consecutive`-th quota-error turn in a row (1-based)."""
    return QUOTA_BACKOFF_SEC[min(max(consecutive, 1), len(QUOTA_BACKOFF_SEC)) - 1]


try:
    from harbor.agents.installed.base import NonZeroAgentExitCodeError as _QuotaSuspendedBase
except ImportError:  # pragma: no cover
    _QuotaSuspendedBase = RuntimeError  # type: ignore[misc,assignment]


class ApiQuotaSuspended(_QuotaSuspendedBase):
    """The run was suspended on an exhausted API quota. Raised to Harbor only when no host-side handler took the
    trial over (then the verifier judges it as it is, and the marker says so)."""


def suspend_info(record: "HarnessRecord", now: float) -> dict[str, Any]:
    """The budget figures of a suspension at `now`: the cell's whole budget (the original trial's, for a resumed one),
    the work time used (API pause not counted) and what is left of it."""
    left = max(0.0, (record.work_deadline() or now) - now)
    total = float((record.resume or {}).get("budget_sec") or record.timeout_sec or 0.0)
    used = max(0.0, total - left)
    return {"budget_sec": round(total, 1), "used_sec": round(used, 1), "left_sec": round(left, 1),
            "minutes_used": round(used / 60, 1), "minutes_left": round(left / 60, 1)}


def api_backoff_sec(consecutive: int) -> float:
    """The harness's wait before resuming after the `consecutive`-th API-error turn in a row (1-based)."""
    return API_RETRY_BACKOFF_SEC[min(max(consecutive, 1), len(API_RETRY_BACKOFF_SEC)) - 1]


class RetryEpisodes:
    """Pause probe over a stream of events that arrives live: the seconds spent in API-retry episodes, from the first
    retry event of an episode to the next event of any other kind (or to now while it lasts). Times are those at which
    the events are seen (feed() at each poll), so they are accurate to the poll interval."""

    def __init__(self, is_retry: Callable[[dict[str, Any]], bool], clock: Callable[[], float] = time.time):
        self.is_retry, self.clock = is_retry, clock
        self.reset()

    def reset(self) -> None:
        self.closed, self.since, self.episodes = 0.0, None, 0
        self.intervals = []

    def feed(self, events: list[dict[str, Any]]) -> None:
        now = self.clock()
        for event in events:
            if self.is_retry(event):
                if self.since is None:
                    self.since, self.episodes = now, self.episodes + 1
            elif self.since is not None:
                self.intervals.append((self.since, now))
                self.closed += now - self.since
                self.since = None

    def seconds(self) -> float:
        return self.closed + (self.clock() - self.since if self.since is not None else 0.0)


def says_no_headroom(text: str | None) -> bool:
    return any(line.strip().lstrip("*_`> ").startswith(NO_HEADROOM_MARKER) for line in (text or "").splitlines())


@dataclass
class Turn:
    """One run of the agent: the first one on the task statement, later ones on the continuation message."""
    index: int
    prompt_kind: str                 # "instruction" or "continuation"
    started: float
    ended: float | None = None
    tool_calls: int = 0
    final_text: str = ""
    session_id: str | None = None
    error: str | None = None         # exception type and message, when the run failed
    extra: dict[str, Any] = field(default_factory=dict)   # agent-specific facts (e.g. Claude Code's /goal state)
    api_error: bool = False          # the turn ended on a transient API error
    api_quota: bool = False          # the turn ended on an exhausted balance or quota (quota_error_turn)
    api_pause_sec: float = 0.0       # time of this turn (and the back-off after it) not counted against the budget

    @property
    def duration(self) -> float:
        return (self.ended or self.started) - self.started

    @property
    def no_headroom(self) -> bool:
        return says_no_headroom(self.final_text)

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["final_text"] = data["final_text"][-2000:]
        data["no_headroom"] = self.no_headroom
        return data


@dataclass
class ContinuationPolicy:
    threshold_sec: float = DEFAULT_CONTINUE_THRESHOLD_MIN * 60
    max_continuations: int = DEFAULT_MAX_CONTINUATIONS
    no_headroom_stop: int = NO_HEADROOM_STOP
    idle_turn_sec: float = IDLE_TURN_SEC
    idle_turn_stop: int = IDLE_TURN_STOP

    @property
    def full_budget(self) -> bool:
        """No reply ends the run early (no_headroom_stop 0): only the time, the continuation limit and the loop guard."""
        return self.no_headroom_stop <= 0

    def stop_reason(self, turns: list[Turn], now: float, deadline: float | None) -> str | None:
        """Why the run ends after these turns, or None to continue."""
        if deadline is None:
            return "no deadline"
        if deadline - now <= self.threshold_sec:
            return "time (%.0f min left, threshold %.0f min)" % ((deadline - now) / 60, self.threshold_sec / 60)
        if len(turns) - 1 >= self.max_continuations:
            return "continuation limit (%d)" % self.max_continuations
        tail = turns[-self.no_headroom_stop:] if self.no_headroom_stop > 0 else []
        if tail and len(tail) == self.no_headroom_stop and all(t.no_headroom for t in tail):
            return "%s %d times in a row" % (NO_HEADROOM_MARKER, self.no_headroom_stop)
        tail = turns[-self.idle_turn_stop:]
        if len(tail) == self.idle_turn_stop and all(t.duration < self.idle_turn_sec and t.tool_calls == 0
                                                   and not t.api_error and not t.api_quota for t in tail):
            return "loop guard (%d turns in a row under %.0f s without a tool call)" % (
                self.idle_turn_stop, self.idle_turn_sec)
        return None


@dataclass
class TurnOutcome:
    """What an agent wrapper reports about one run."""
    tool_calls: int = 0
    final_text: str = ""
    session_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)



def _merge_intervals(intervals: list[list[float]] | list[tuple[float, float]]) -> list[tuple[float, float]]:
    cleaned = []
    for iv in intervals or ():
        if iv and len(iv) >= 2 and float(iv[1]) > float(iv[0]):
            cleaned.append((float(iv[0]), float(iv[1])))
    if not cleaned:
        return []
    cleaned.sort()
    merged = [cleaned[0]]
    for a, b in cleaned[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _capped(intervals, limit):
    """Use the earliest eligible seconds of each independently capped allowance."""
    result = []
    for start, end in _merge_intervals(intervals):
        if limit <= 0:
            break
        result.append((start, min(end, start + limit)))
        limit -= end - start
    return result


def query_oversub_owner_state(sock_path: str | None = None, owner: str | None = None) -> dict[str, Any]:
    """Read host-authoritative GPU queue-wait ledger (/v1/owner/<owner>/state) from lease_broker_v2 over UDS."""
    import http.client
    import json
    import os
    import socket
    from urllib.parse import quote

    sp = (sock_path or os.environ.get("RBB_HOST_LEASE_SOCK") or os.environ.get("GPU_LEASE_SOCK") or "").strip()
    ow = (owner or os.environ.get("GPU_CLAIM_OWNER") or "").strip()
    empty = {"credited_wait_s": 0.0, "uncredited_wait_s": 0.0, "C_intervals": [], "infra_void": False}
    if not sp or not ow or not os.path.exists(sp):
        return empty
    try:
        conn = http.client.HTTPConnection("localhost", timeout=2.5)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(2.5)
        s.connect(sp)
        conn.sock = s
        try:
            conn.request("GET", f"/v1/owner/{quote(ow, safe='')}/state")
            resp = conn.getresponse()
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                return {
                    "credited_wait_s": float(data.get("credited_wait_s") or 0.0),
                    "uncredited_wait_s": float(data.get("uncredited_wait_s") or 0.0),
                    "C_intervals": [[float(a), float(b)] for a, b in (data.get("C_intervals") or []) if float(b) > float(a)],
                    "infra_void": bool(data.get("infra_void", False)),
                }
        finally:
            conn.close()
    except Exception:
        pass
    return empty


@dataclass
class HarnessRecord:
    """The harness state of one agent run; written to <agent logs>/rba/harness.json after every turn."""
    mode: str
    task: str | None
    deadline: int | None
    timeout_sec: float | None
    timeout_source: str | None
    threshold_sec: float
    max_continuations: int
    turns: list[Turn] = field(default_factory=list)
    stop_reason: str | None = None
    no_headroom_stop: int = NO_HEADROOM_STOP
    api_pause_max_sec: float = 0.0   # 0: no API pauses (Harbor's agent timeout ends the run at the deadline)
    started_at: float | None = None
    gpu_wait_pause_max_sec: float = 14400.0  # oversub-v2 dedicated GPU queue-wait cap (4 h), decoupled from api_pause_max_sec
    api_pause_intervals: list[list[float]] = field(default_factory=list)
    gpu_wait_intervals: list[list[float]] = field(default_factory=list)
    gpu_wait_uncredited_sec: float = 0.0
    gpu_wait_infra_void: bool = False
    _pause_high_water_sec: float = 0.0
    resume: dict[str, Any] | None = None   # a resumed suspended trial: where from, its whole budget (budget_sec), ...

    @property
    def continuations(self) -> int:
        return max(0, len(self.turns) - 1)

    @property
    def api_pause_sec(self) -> float:
        """API pause of the turns so far (a running turn's live part is passed to work_deadline by the caller)."""
        return sum(t.api_pause_sec for t in self.turns)

    def refresh_gpu_wait(self) -> None:
        st = query_oversub_owner_state()
        # The same owner also queues during reference preparation. That time is
        # outside the agent budget. A scalar broker total cannot locate it.
        floor = self.started_at if self.started_at is not None else 0.0
        intervals = [(max(floor, a), b) for a, b in st["C_intervals"] if b > floor]
        self.gpu_wait_intervals = _merge_intervals(self.gpu_wait_intervals + intervals)
        self.gpu_wait_uncredited_sec = max(self.gpu_wait_uncredited_sec, st["uncredited_wait_s"])
        # The broker's owner-wide flag may include hours of preparation.
        self.gpu_wait_infra_void = (self.gpu_wait_pause_max_sec > 0 and
                                    sum(b - a for a, b in self.gpu_wait_intervals) >= self.gpu_wait_pause_max_sec)

    def counted_pause_sec(self, live: float = 0.0) -> float:
        self.refresh_gpu_wait()
        api = _capped(self.api_pause_intervals, self.api_pause_max_sec)
        gpu = _capped(self.gpu_wait_intervals, self.gpu_wait_pause_max_sec)
        val = sum(b - a for a, b in _merge_intervals(api + gpu))
        # Scalar-only callers outside drive() have no timestamps.
        if not api and not gpu:
            val = min(self.api_pause_max_sec, self.api_pause_sec + live)
        self._pause_high_water_sec = max(self._pause_high_water_sec, val)
        return self._pause_high_water_sec

    def work_deadline(self, live: float = 0.0) -> float | None:
        """The work deadline including eligible API and GPU waits."""
        return None if self.deadline is None else self.deadline + self.counted_pause_sec(live)

    def to_json(self) -> dict[str, Any]:
        return {"harness": self.mode, "task": self.task, "deadline": self.deadline, "timeout_sec": self.timeout_sec,
                "timeout_source": self.timeout_source, "continue_threshold_sec": self.threshold_sec,
                "max_continuations": self.max_continuations, "no_headroom_stop": self.no_headroom_stop,
                "turns": len(self.turns),
                "continuations": self.continuations, "tool_calls": sum(t.tool_calls for t in self.turns),
                "stop_reason": self.stop_reason, "api_pause_max_sec": self.api_pause_max_sec,
                "api_pause_sec": round(self.api_pause_sec, 1),
                "pause_counted_sec": round(self.counted_pause_sec(), 1),
                "api_pause_counted_sec": round(min(self.api_pause_max_sec, self.api_pause_sec), 1),
                "started_at": self.started_at,
                "api_pause_intervals": self.api_pause_intervals,
                "gpu_wait_intervals": self.gpu_wait_intervals,
                "gpu_wait_counted_sec": round(sum(b - a for a, b in _capped(
                    self.gpu_wait_intervals, self.gpu_wait_pause_max_sec)), 1),
                "gpu_wait_infra_void": self.gpu_wait_infra_void,
                "api_error_turns": sum(1 for t in self.turns if t.api_error),
                "api_quota_turns": sum(1 for t in self.turns if t.api_quota),
                "work_deadline": self.work_deadline(), "resume": self.resume,
                "turn_log": [t.to_json() for t in self.turns]}

    def metadata(self) -> dict[str, Any]:
        """The summary that goes into Harbor's AgentContext.metadata (and from there into result.json)."""
        data = self.to_json()
        data.pop("turn_log")
        return data


async def drive(run_turn: Callable[[str, bool], Awaitable[TurnOutcome]], *, first_prompt: str,
                record: HarnessRecord, policy: ContinuationPolicy | None, budget: str,
                is_fatal: Callable[[BaseException], bool] = lambda exc: False,
                can_resume: Callable[[], bool] = lambda: True, clock: Callable[[], float] = time.time,
                on_update: Callable[[HarnessRecord], None] = lambda record: None,
                pause_probe: Callable[[], float] | None = None,
                pause_intervals: Callable[[], list] | None = None,
                on_deadline: Callable[[], Awaitable[None]] | None = None,
                sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                poll_sec: float = API_PAUSE_POLL_SEC,
                is_quota: Callable[[BaseException], bool] = lambda exc: False,
                on_suspend: Callable[[HarnessRecord], Awaitable[None]] | None = None,
                quota_retry_sec: float = QUOTA_RETRY_SEC,
                first_resume: bool = False) -> HarnessRecord:
    """Run the first turn, then continuation turns while `policy` allows (policy None: one turn, harness=none).

    A turn that raises is recorded; a fatal error (is_fatal), or any error once the run stops, is re-raised so the
    agent's result reports it as before. Cancellation (Harbor's agent timeout) propagates at once.

    With record.api_pause_max_sec > 0 the harness enforces the work deadline itself (record.work_deadline: the
    deadline plus the API pause so far; pause_probe() gives the running turn's part, from the agent's own retry
    reports): a turn still running then is cancelled, and on_deadline() stops the agent's processes (also when the
    run ends otherwise), so that nothing of the agent outlives its time.

    Quota errors (quota_error_turn, or is_quota(exc), which also overrides is_fatal): the session is resumed with
    back-off (quota_backoff_sec) until quota_retry_sec after the first one; the turns and waits are API pause and do not
    count for the loop guard. When the API still refuses after that, the run is suspended: on_suspend(record) (the
    Harbor side: stop the agent, remove credentials, write the marker, wait for the host side), then
    ApiQuotaSuspended is raised. The time rule still wins: with less than the threshold left the run ends as usual.

    first_resume: the first turn resumes a restored session with the continuation message (a resumed suspended
    trial) instead of sending first_prompt."""
    prompt, resume, last_error = first_prompt, False, None
    if first_resume and policy is not None:
        prompt, resume = continuation_message(policy.full_budget), True
    if record.started_at is None:
        record.started_at = clock()
    pausing = (record.api_pause_max_sec > 0 or record.gpu_wait_pause_max_sec > 0) and record.deadline is not None
    probe = pause_probe or (lambda: 0.0)
    api_errors_in_a_row = 0
    quota_since, quota_in_a_row = None, 0      # the first quota error of the current run of them
    while True:
        turn = Turn(index=len(record.turns) + 1, prompt_kind="continuation" if resume else "instruction",
                    started=clock())
        record.turns.append(turn)
        on_update(record)
        deadline_hit = False
        previous = list(record.api_pause_intervals)

        def sample_pause():
            seconds = probe()
            end = turn.ended if turn.ended is not None else clock()
            spans = pause_intervals() if pause_intervals else [(end - seconds, end)]
            spans = [(max(turn.started, a), min(end, b)) for a, b in spans]
            record.api_pause_intervals = _merge_intervals(previous + spans)
            return seconds

        task = asyncio.ensure_future(run_turn(prompt, resume))
        try:
            while pausing:
                sample_pause()
                left = record.work_deadline() - clock()
                if left <= 0:
                    deadline_hit = True
                    task.cancel()
                    try:
                        await task
                    except BaseException:  # noqa: BLE001 - the turn is cut off at the work deadline
                        pass
                    break
                done, _ = await asyncio.wait({task}, timeout=min(poll_sec, left))
                if done:
                    break
            else:
                await asyncio.wait({task})
        except asyncio.CancelledError:
            task.cancel()
            raise
        if not deadline_hit:
            try:
                outcome = task.result()
                turn.tool_calls, turn.final_text, turn.session_id = (outcome.tool_calls, outcome.final_text or "",
                                                                     outcome.session_id)
                turn.extra = dict(outcome.extra or {})
                last_error = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - recorded, then re-raised or continued per policy
                partial = getattr(exc, "rba_outcome", None)  # what the wrapper could still read of the failed run
                if isinstance(partial, TurnOutcome):
                    turn.tool_calls, turn.final_text, turn.session_id = (partial.tool_calls,
                                                                         partial.final_text or "", partial.session_id)
                    turn.extra = dict(partial.extra or {})
                turn.error = f"{type(exc).__name__}: {str(exc)[:500]}"
                last_error = exc
                if is_quota(exc):
                    turn.api_quota = True
                elif is_fatal(exc):
                    turn.ended = clock()
                    record.stop_reason = f"fatal error ({type(exc).__name__})"
                    on_update(record)
                    if pausing and on_deadline is not None:
                        await on_deadline()
                    raise
        turn.ended = clock()
        if not deadline_hit:
            turn.api_quota = turn.api_quota or quota_error_turn(turn)      # a quota error is never transient
            turn.api_error = not turn.api_quota and (is_transient_api_error(turn.final_text)
                                                     or is_transient_api_error(turn.error)
                                                     # Codex reports a dropped relay
                                                     # connection ("stream disconnected before completion") here only
                                                     or is_transient_api_error((turn.extra or {}).get("api_error")))
        if pausing:
            if (turn.api_error or turn.api_quota) and turn.tool_calls == 0:
                turn.api_pause_sec = turn.duration
                record.api_pause_intervals = _merge_intervals(previous + [(turn.started, turn.ended)])
            else:
                turn.api_pause_sec = min(sample_pause(), turn.duration)
        if deadline_hit:
            record.stop_reason = "work deadline (harness; combined pause %.0f min counted)" % (
                record.counted_pause_sec() / 60)
            on_update(record)
            if on_deadline is not None:
                await on_deadline()
            return record
        if turn.api_quota:
            quota_since = turn.ended if quota_since is None else quota_since
            quota_in_a_row += 1
        elif not turn.api_error:                # a turn the API answered: the quota is back
            quota_since, quota_in_a_row = None, 0
        reason = "harness none (one run)" if policy is None else policy.stop_reason(record.turns, clock(),
                                                                                    record.work_deadline())
        if (reason is None and quota_since is not None
                and (clock() - quota_since >= quota_retry_sec or not can_resume())):
            record.stop_reason = "%s (quota errors for %.1f min, %d turn%s)" % (
                SUSPEND_STOP_REASON, (clock() - quota_since) / 60, quota_in_a_row, "" if quota_in_a_row == 1 else "s")
            on_update(record)
            if on_suspend is not None:
                await on_suspend(record)    # returns only when no host-side handler took the trial over
            raise ApiQuotaSuspended(record.stop_reason) from last_error
        if reason is None and not can_resume():
            reason = "no session to resume"
        if reason is not None:
            record.stop_reason = reason
            on_update(record)
            if pausing and on_deadline is not None:
                await on_deadline()
            if last_error is not None:
                raise last_error
            return record
        api_errors_in_a_row = api_errors_in_a_row + 1 if turn.api_error else 0
        before = None
        if turn.api_quota:
            # back off before resuming, at most until the end of the retry window (the last try is made there); with
            # API pauses on, the wait is part of the API pause (counted on this turn)
            before = clock()
            wait = min(quota_backoff_sec(quota_in_a_row), max(0.0, quota_since + quota_retry_sec - before))
            if pausing:
                wait = min(wait, max(0.0, record.work_deadline() - before))
            await sleep(wait)
            if pausing:
                turn.api_pause_sec += clock() - before
        elif pausing and turn.api_error:
            # back off before resuming; the wait is part of the API pause (counted on this turn)
            before = clock()
            await sleep(min(api_backoff_sec(api_errors_in_a_row), max(0.0, record.work_deadline() - before)))
            turn.api_pause_sec += clock() - before
        if pausing and before is not None:
            record.api_pause_intervals = _merge_intervals(record.api_pause_intervals + [(before, clock())])
        on_update(record)
        prompt, resume = continuation_message(policy.full_budget), True
