"""Harbor's claude-code with the bench's harness (agents/rba_harness.py, the same layer as for dsh).

    PYTHONPATH=. harbor run -p tasks -i llava --env-file researchboost.env \\
        -a agents.claude_code_rba:ClaudeCodeRBA -m anthropic/claude-opus-5-5 -n 1

Install, credentials, command line, logs and the trajectory are Harbor's ClaudeCode; this class adds:

- the deadline, kept by the harness for its stop rules and not shown to Claude Code, in both modes;
- `--ak harness=rba` (default): the round protocol appended to the task statement and the skill cards in
  /opt/researchboost/skills (plain files named in the prompt, not Claude Code's own skill directory), always written
  into Claude Code's persistent user memory `$CLAUDE_CONFIG_DIR/CLAUDE.md` (surviving every context auto-compaction) and
  run in Claude Code's native `/goal` mode (`--ak goal=true`, default; agents/claude_goal.py): the first prompt is
  `/goal <condition>`, and Claude Code keeps taking turns until its evaluator judges the condition met. The harness's
  continuation stays as the fallback: when the claude process returns while enough time remains, Harbor's own resume
  path runs `claude --continue --print` in the same working and configuration directories, with the fixed continuation
  message when the goal is still active (Claude Code restores it) and with `/goal <condition>` again when it was met,
  judged impossible or cleared. `--ak goal=false`: keeps `$CLAUDE_CONFIG_DIR/CLAUDE.md` installed against compaction
  while sending the task statement as the first prompt and using the harness's continuation only;
- `--ak harness=none`: Harbor's claude-code unchanged (one run);

Each turn's stream-json output is kept: earlier turns as claude-code.turn-NN.txt, the last one as claude-code.txt
(Harbor's file). Cost: Claude Code restores a session's cost state on `--continue`, so a resumed run reports the
session's cumulative `total_cost_usd` and `modelUsage` (measured with Claude Code 2.1.309), while its `usage` is its
own; the wrapper adds up each turn's increment (turn_costs). Options as Harbor's claude-code, plus harness,
continue_threshold_min, max_continuations and agent_timeout_sec.
"""
import json
import os
from pathlib import Path
import re
import shlex
from typing import Any, Literal, override

from harbor.agents.installed.base import AgentAuthenticationError, ErrorPattern, with_prompt_template
from harbor.agents.installed.claude_code import ClaudeCode, ClaudeCodeOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from pydantic import Field

from . import claude_goal, rba_harness
from .rba_agent import RBAHarnessMixin, RBAOptions

STREAM = "claude-code.txt"
_TURN_STREAM = re.compile(r"^claude-code\.turn-(\d+)\.txt$")


class ClaudeCodeRBAOptions(ClaudeCodeOptions, RBAOptions):
    goal: bool = Field(
        default=True,
        description="harness=rba: run in Claude Code's /goal mode (the task in CLAUDE.md, the goal condition as the "
                    "first prompt), with the harness's continuation as the fallback. false: the harness's continuation "
                    "only. Leave max_turns unset: it counts the goal's turns.",
    )


def is_api_retry(event: dict[str, Any]) -> bool:
    """Claude Code's stream-json report of one API retry (it waits retry_delay_ms, up to max_retries times)."""
    return event.get("type") == "system" and event.get("subtype") == "api_retry"


class StreamPauseProbe:
    """Reads the running turn's stream file as it grows; the API-retry episodes in it are the turn's API pause."""

    def __init__(self, path: Path, clock=None):
        import time as _time
        self.path, self.offset, self.rest = Path(path), 0, ""
        self.episodes = rba_harness.RetryEpisodes(is_api_retry, clock or _time.time)

    def reset(self) -> None:
        self.offset, self.rest = 0, ""
        self.episodes.reset()

    def __call__(self) -> float:
        try:
            with open(self.path, "rb") as handle:
                handle.seek(self.offset)
                chunk = handle.read()
        except OSError:
            chunk = b""
        if chunk:
            self.offset += len(chunk)
            text = self.rest + chunk.decode("utf-8", errors="replace")
            lines = text.split("\n")
            self.rest = lines.pop()                     # an incomplete last line waits for the next read
            self.episodes.feed(stream_events("\n".join(lines)))
        return self.episodes.seconds()


def turn_stream_name(index: int) -> str:
    return "claude-code.turn-%02d.txt" % index


def stream_events(text: str) -> list[dict[str, Any]]:
    events = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def summarize_stream(text: str) -> dict[str, Any]:
    """One `claude --print --output-format=stream-json` run: session id, tool calls (tool_use blocks of the main
    agent's assistant messages), the final result text and the reported cost."""
    summary: dict[str, Any] = {"session_id": None, "tool_calls": 0, "final": "", "cost_usd": None,
                               "own_tokens": None, "reported_tokens": None, "api_error": None,
                               "api_error_status": None}
    for event in stream_events(text):
        if isinstance(event.get("session_id"), str) and summary["session_id"] is None:
            summary["session_id"] = event["session_id"]
        kind = event.get("type")
        if kind == "assistant" and not event.get("parent_tool_use_id"):
            content = (event.get("message") or {}).get("content")
            if isinstance(content, list):
                summary["tool_calls"] += sum(1 for block in content
                                             if isinstance(block, dict) and block.get("type") == "tool_use")
        elif kind == "result":
            if isinstance(event.get("result"), str):
                summary["final"] = event["result"]
            # the last result decides: an API error (11-22, Step: "api_error_status": 402, "result": "API Error: 402
            # You exceeded your current quota, ...") or not
            failed = event.get("is_error") is True and (event.get("api_error_status") is not None
                                                       or str(event.get("result") or "").startswith("API Error"))
            summary["api_error"] = str(event.get("result") or "")[:1000] if failed else None
            code = event.get("api_error")
            if failed and isinstance(code, str) and code and code not in summary["api_error"]:
                # 11-26: "You've hit your 5-hour limit · resets ..." comes with api_error "usage_limit_reached"
                summary["api_error"] = ("%s [api_error: %s]" % (summary["api_error"], code))[:1000]
            status = event.get("api_error_status")
            summary["api_error_status"] = status if failed and isinstance(status, int) else None
            cost = event.get("total_cost_usd")
            if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                summary["cost_usd"] = float(cost)
            summary["own_tokens"] = _token_total(event.get("usage"), _USAGE_KEYS)
            models = event.get("modelUsage")
            if isinstance(models, dict):
                summary["reported_tokens"] = sum(_token_total(m, _MODEL_USAGE_KEYS) or 0 for m in models.values())
    return summary


_USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
_MODEL_USAGE_KEYS = ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")


def _token_total(usage: Any, keys: tuple[str, ...]) -> int | None:
    if not isinstance(usage, dict):
        return None
    return sum(usage[k] for k in keys if isinstance(usage.get(k), int) and not isinstance(usage.get(k), bool))


def turn_costs(summaries: list[dict[str, Any]]) -> list[float] | None:
    """Each turn's own cost from the turns' summarize_stream(). A resumed `claude --print` reports the session's
    cumulative cost; it is recognized by its modelUsage covering the earlier turns' tokens as well as its own usage,
    and then only the increment over the previous turn counts. None when a turn reported no cost."""
    costs, previous_cost, previous_reported = [], 0.0, 0
    for summary in summaries:
        cost = summary["cost_usd"]
        if cost is None:
            return None
        own, reported = summary["own_tokens"], summary["reported_tokens"]
        cumulative = (costs and own is not None and reported is not None and previous_reported
                      and reported >= own + 0.99 * previous_reported)
        costs.append(max(0.0, cost - previous_cost) if cumulative else cost)
        previous_cost, previous_reported = cost, reported or 0
    return costs


def turn_streams(logs_dir: Path) -> list[Path]:
    """The stream files of every turn, in order: claude-code.turn-NN.txt, then claude-code.txt (the last turn)."""
    turns = sorted((int(m.group(1)), p) for p in Path(logs_dir).glob("claude-code.turn-*.txt")
                   if (m := _TURN_STREAM.match(p.name)))
    out = [p for _, p in turns]
    last = Path(logs_dir) / STREAM
    if last.is_file():
        out.append(last)
    return out


class ClaudeCodeRBA(RBAHarnessMixin, ClaudeCode):
    options_model = ClaudeCodeRBAOptions
    options: ClaudeCodeRBAOptions
    _goal_reissued = 0
    _goal_evaluations_seen = 0

    @override
    def _resolve_auth_env(self) -> dict[str, str]:
        # Claude Code's run environment is built from this (run() and the ACP launch); preserve ANTHROPIC_AUTH_TOKEN
        # when no ANTHROPIC_API_KEY was provided so Bearer-token gateways work as documented.
        had_api_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
        auth_token = os.environ.get("ANTHROPIC_AUTH_TOKEN")
        env = super()._resolve_auth_env()
        if auth_token and not had_api_key:
            env["ANTHROPIC_AUTH_TOKEN"] = auth_token
            if env.get("ANTHROPIC_API_KEY") == auth_token:
                env.pop("ANTHROPIC_API_KEY", None)
        if os.environ.get("ANTHROPIC_BASE_URL"):
            env.setdefault("ANTHROPIC_BASE_URL", os.environ["ANTHROPIC_BASE_URL"])
        env.update(self._rba_env or {})
        return env

    @override
    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        if self._load:
            # Seeding from a trajectory is Harbor's own feature; the harness does not continue such runs.
            return await ClaudeCode.run.__wrapped__(self, instruction, environment, context)
        prompt = await self._rba_start(environment, instruction)
        self._rba_streams_done = 0
        self._rba_turns_started = 0
        self._rba_session_id: str | None = None
        self._rba_probe = StreamPauseProbe(self.logs_dir / STREAM)
        self._goal_evaluations_seen = 0
        self._goal_reissued = 0
        first = prompt
        self._goal_off = False
        if self._goal_mode():
            supported, note = claude_goal.goal_support(self.version())
            if note:
                self._rba_notes.append(note)
            self._goal_off = not supported
        if self._rba_mode() == "rba":
            # Always persist the full task + round-protocol addendum in `$CLAUDE_CONFIG_DIR/CLAUDE.md` (even when
            # `goal=false` or `/goal` is unavailable) so context auto-compaction never summarizes away protocol rules.
            await self._install_task_memory(environment, prompt)
        if self._goal_mode():
            first = claude_goal.goal_command(self.options.continue_threshold_min, self.options.no_headroom_stop == 0)

        async def run_turn(text: str, resume: bool) -> rba_harness.TurnOutcome:
            kind = "goal" if self._goal_mode() and not resume else ("continuation" if resume else "instruction")
            if resume and self._rba_turns_started:      # (the first turn of a resumed trial has no stream yet)
                await self._keep_stream(environment)
            self._rba_turns_started += 1
            if resume:
                if self._goal_mode() and self._goal_state() != "active":
                    # The goal was met, judged impossible or cleared (or its state is unknown): set it again.
                    text, kind = claude_goal.goal_command(self.options.continue_threshold_min,
                                                          self.options.no_headroom_stop == 0), "goal again"
                    self._goal_reissued += 1
            self._rba_probe.reset()                     # this turn's stream starts empty (the last one was moved)
            self._resume = resume                       # Harbor's native continuation: claude --continue
            try:
                await ClaudeCode.run.__wrapped__(self, text, environment, context)
            except Exception as exc:
                exc.rba_outcome = self._turn_outcome(kind)
                raise
            finally:
                self._resume = False
            outcome = self._turn_outcome(kind)
            return outcome

        await self._rba_drive(run_turn, first, environment)

    def _claude_config_dir(self) -> str:
        """Claude Code's configuration directory in the container (user memory, sessions)."""
        return (self.environment_logs_dir / "sessions").as_posix()

    def _goal_mode(self) -> bool:
        return self._rba_mode() == "rba" and self.options.goal and not getattr(self, "_goal_off", False)

    @override
    def _rba_policy(self):
        policy = super()._rba_policy()
        if policy is None or not self._goal_mode():
            return policy
        return claude_goal.GoalContinuationPolicy(threshold_sec=policy.threshold_sec,
                                                  max_continuations=policy.max_continuations,
                                                  no_headroom_stop=policy.no_headroom_stop)

    async def _install_task_memory(self, environment: BaseEnvironment, prompt: str) -> None:
        """The whole task as Claude Code's user memory ($CLAUDE_CONFIG_DIR/CLAUDE.md, agent-owned) and as a
        root-owned copy at claude_goal.TASK_COPY, both 0644, copied in with the environment's copy API."""
        import tempfile
        config = self._claude_config_dir()
        memory = f"{config}/{claude_goal.MEMORY_FILENAME}"
        owner = getattr(environment, "default_user", None)
        await self.exec_as_agent(environment, command=f"mkdir -p {shlex.quote(config)}")
        await self.exec_as_root(environment, command=f"mkdir -p {rba_harness.DEADLINE_DIR} && "
                                                     f"chmod 0755 {rba_harness.DEADLINE_DIR}")
        with tempfile.TemporaryDirectory(prefix="rbb-task-") as tmp:
            path = Path(tmp) / claude_goal.MEMORY_FILENAME
            path.write_text(claude_goal.memory_text(prompt))
            await environment.upload_file(path, memory)
            await environment.upload_file(path, claude_goal.TASK_COPY)
        chown = f"chown {shlex.quote(str(owner))} {shlex.quote(memory)} && " if owner is not None else ""
        await self.exec_as_root(environment, command=(
            f"{chown}chmod 0644 {shlex.quote(memory)} && chown root:root {claude_goal.TASK_COPY} && "
            f"chmod 0644 {claude_goal.TASK_COPY}"))

    def _rba_pause_probe(self) -> float:
        probe = getattr(self, "_rba_probe", None)
        return probe() if probe is not None else 0.0

    def _rba_pause_intervals(self):
        episodes = self._rba_probe.episodes
        active = [(episodes.since, episodes.clock())] if episodes.since is not None else []
        return episodes.intervals + active

    def _goal_events(self) -> list[dict[str, Any]]:
        return claude_goal.session_goal_events(self.logs_dir / "sessions")

    def _goal_state(self) -> str | None:
        return claude_goal.goal_state(self._goal_events())

    async def _keep_stream(self, environment: BaseEnvironment) -> None:
        """Before a continuation, move the previous turn's claude-code.txt aside (Harbor's command overwrites it)."""
        self._rba_streams_done += 1
        source = (self.environment_logs_dir / STREAM).as_posix()
        target = (self.environment_logs_dir / turn_stream_name(self._rba_streams_done)).as_posix()
        await self.exec_as_agent(environment, command=f"if [ -f {shlex.quote(source)} ]; then mv -f "
                                                      f"{shlex.quote(source)} {shlex.quote(target)}; fi")

    def _turn_outcome(self, kind: str = "instruction") -> rba_harness.TurnOutcome:
        try:
            text = (self.logs_dir / STREAM).read_text(errors="replace")
        except OSError:
            text = ""
        summary = summarize_stream(text)
        if summary["session_id"]:
            self._rba_session_id = summary["session_id"]
        extra: dict[str, Any] = {"prompt": kind}
        if summary["api_error"]:
            extra.update(api_error=summary["api_error"], api_error_status=summary["api_error_status"])
        if self._goal_mode():
            events = self._goal_events()
            evaluations = claude_goal.goal_evaluations(events)
            extra.update(goal_state=claude_goal.goal_state(events),
                         goal_evaluations=evaluations - self._goal_evaluations_seen)
            self._goal_evaluations_seen = evaluations
        return rba_harness.TurnOutcome(tool_calls=summary["tool_calls"], final_text=summary["final"],
                                       session_id=summary["session_id"], extra=extra)

    @override
    def _parse_total_cost_from_stream_json(self, logs_dir: Path | None = None) -> float | None:
        """The cost of all turns (turn_costs); None if a turn reported none, so that Harbor falls back to its
        estimate rather than an undercount. A turn costs its stream's last result event: in `/goal` mode one process
        prints a result for every goal turn, each with the session's cumulative cost, and Harbor's own parser stops
        at the first."""
        streams = turn_streams(logs_dir if logs_dir is not None else self.logs_dir)
        if not streams:
            return super()._parse_total_cost_from_stream_json(logs_dir)
        costs = turn_costs([summarize_stream(path.read_text(errors="replace")) for path in streams])
        return None if costs is None else sum(costs)

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        leaked = sorted(str(p) for p in self.logs_dir.rglob(".credentials.json"))
        for path in leaked:                  # never expected: the login state stays outside /logs
            self.logger.error(f"Claude Code login file in the agent logs, removed: {path}")
            Path(path).unlink(missing_ok=True)
        super().populate_context_post_run(context)
        self._rba_fill_context(context)
        record = self._rba_record
        if record is None:
            return
        summary = record.metadata()
        if leaked:
            summary["login_file_in_logs_removed"] = leaked
        if self._goal_mode():
            # Goal turns are the evaluator's verdicts (one per goal turn); the driver's continuations are
            # `continuations`; `goal_reissued` counts /goal set again after a met, impossible or cleared goal.
            events = self._goal_events()
            summary.update(goal_mode=True, goal_evaluations=claude_goal.goal_evaluations(events),
                           goal_state=claude_goal.goal_state(events), goal_reissued=self._goal_reissued)
        context.metadata = {**(context.metadata or {}), "researchboost_harness": summary}
        path = self.logs_dir / "trajectory.json"
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text())
            final = data.setdefault("final_metrics", {})
            final["extra"] = {**(final.get("extra") or {}), "researchboost_harness": summary}
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        except (OSError, ValueError) as exc:
            self.logger.debug(f"Failed to add the harness record to {path}: {exc}")
