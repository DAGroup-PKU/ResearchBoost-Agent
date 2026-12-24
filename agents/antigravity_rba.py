"""Harbor installed agent for Google's Antigravity CLI (`agy`), with the bench's RBA harness (v3 parity).

    PYTHONPATH=. harbor run -p tasks -i llava --env-file researchboost.env \
        -a agents.antigravity_rba:AntigravityRBA -m gemini/gemini-4-neon -n 1

Supports both standard API-key authentication (`GEMINI_API_KEY` / `GOOGLE_API_KEY`, optional `GOOGLE_GEMINI_BASE_URL`
staged via the harness's `0600` credentials file) and native OAuth (`--ak oauth_token_path=/path/to/antigravity-oauth-token`),
plus pinned binary installation (`--ak binary_path=/path/to/agy`).

Includes the production v3 resilience hooks used in all official Gemini leaderboard runs:
  * Parses retryable 429 capacity windows (`RESOURCE_EXHAUSTED`, `Resets in XhYmZs`) and sleeps `reset_sec + 25s`
    while reporting live elapsed pause via `_rba_pause_probe()` so `work_deadline` extends automatically without
    consuming the 10-hour working budget.
  * Recovers cleanly from transient stream/EOF network blips within a turn by resuming `--conversation <id>`.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import shlex
import time
from types import SimpleNamespace
from typing import Any, override

from harbor.agents.installed.antigravity_cli import AntigravityCli, AntigravityCliOptions
from harbor.agents.installed.base import NonZeroAgentExitCodeError, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from pydantic import Field

from . import rba_harness
from .rba_agent import RBAHarnessMixin, RBAOptions

STREAM = AntigravityCli._STREAM_LOG_FILENAME
PROMPT = "prompt.txt"
PAUSE_LOG = "agy-pause.log"

_FATAL_RE = re.compile(
    r"""PERMISSION_DENIED|\bcode\s*403\b|error_code["']?\s*:\s*403|Terms of Service|"""
    r"disabled in this account|UNAUTHENTICATED|\bcode\s*401\b",
    re.I,
)
_QUOTA_429_RE = re.compile(
    r"""RESOURCE_EXHAUSTED|\bcode\s*429\b|error_code["']?\s*:\s*429|"""
    r"Individual quota reached|exhausted your capacity|quota reached|rate.?limit|"
    r"too many requests|Resets in\s+(?:\d+h|\d+m|\d+s)",
    re.I,
)
_RESET_IN_RE = re.compile(
    r"Resets?\s+in\s+(?:(?P<h>\d+)\s*h\s*)?(?:(?P<m>\d+)\s*m\s*)?(?:(?P<s>\d+)\s*s)?",
    re.I,
)
_TRANSIENT_NET_RE = re.compile(
    r"unexpected EOF|TLS handshake timeout|connection reset by peer|ECONNRESET|ETIMEDOUT|socket hang up|stream disconnected",
    re.I,
)
_FALLBACK_BACKOFF_SEC = (120.0, 240.0, 480.0, 900.0)
_NET_BACKOFF_SEC = (15.0, 30.0, 60.0, 120.0)
_MAX_SINGLE_SLEEP_SEC = 6 * 3600.0
_MAX_QUOTA_SLEEPS_PER_TURN = 24
_MAX_TRANSIENT_SLEEPS_PER_TURN = 12
_RESET_BUFFER_SEC = 25.0


class AntigravityRBAOptions(AntigravityCliOptions, RBAOptions):
    oauth_token_path: str | None = Field(
        default=None,
        description="Optional host path to a native `antigravity-oauth-token` JSON file (staged 0600 into the "
                    "container agent user's ~/.gemini/antigravity-cli/antigravity-oauth-token and removed on exit).",
    )


def parse_quota_reset_wait(text: str, attempt_idx: int) -> float | None:
    if not text or _FATAL_RE.search(text) or not _QUOTA_429_RE.search(text):
        return None
    best = 0.0
    for m in _RESET_IN_RE.finditer(text):
        h = int(m.group("h") or 0)
        mn = int(m.group("m") or 0)
        sc = int(m.group("s") or 0)
        total = h * 3600.0 + mn * 60.0 + sc
        if total > best:
            best = total
    if best > 0:
        return min(_MAX_SINGLE_SLEEP_SEC, best + _RESET_BUFFER_SEC)
    return _FALLBACK_BACKOFF_SEC[min(attempt_idx, len(_FALLBACK_BACKOFF_SEC) - 1)]


def parse_transient_net_wait(text: str, attempt_idx: int) -> float | None:
    if not text or _FATAL_RE.search(text) or not _TRANSIENT_NET_RE.search(text):
        return None
    return _NET_BACKOFF_SEC[min(attempt_idx, len(_NET_BACKOFF_SEC) - 1)]


def parse_turn(text: str) -> dict[str, Any]:
    """Conversation id, tool calls, final text and result status of one agy run's stream-json output."""
    cid, tools, final, status = None, set(), "", None
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("event")
        payload = event.get(kind) if isinstance(event.get(kind), dict) else {}
        cid = payload.get("conversation_id") or event.get("conversation_id") or cid
        if kind == "step_update" and payload.get("step_type") == "tool" and payload.get("state") == "DONE":
            tools.add(payload.get("step_index"))
        elif kind == "result":
            status = payload.get("status")
            final = payload.get("response") or ""
            if status and status != "SUCCESS":
                extra = {k: v for k, v in payload.items() if k not in ("response", "usage", "conversation_id")}
                final = (final + "\n" + json.dumps(extra)[:2000]).strip()
    return {"session_id": cid, "tool_calls": len(tools), "final": final, "status": status}


class AntigravityRBA(RBAHarnessMixin, AntigravityCli):
    options_model = AntigravityRBAOptions
    options: AntigravityRBAOptions

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._conversation: str | None = None
        self._turn_no = 0
        self._turn_pause_sec = 0.0
        self._active_sleep_started: float | None = None
        self._sleep_intervals = []

    def _rba_pause_intervals(self):
        start = self._active_sleep_started
        return self._sleep_intervals + ([(start, time.time())] if start is not None else [])

    @override
    def _rba_pause_probe(self) -> float:
        live = (time.time() - self._active_sleep_started) if self._active_sleep_started is not None else 0.0
        return self._turn_pause_sec + max(0.0, live)

    async def _sleep_as_api_pause(self, seconds: float, reason: str) -> None:
        try:
            with (self.logs_dir / PAUSE_LOG).open("a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} sleep={seconds:.1f}s {reason}\n")
        except OSError:
            pass
        t0 = time.time()
        self._active_sleep_started = t0
        try:
            await asyncio.sleep(seconds)
        finally:
            end = time.time()
            self._sleep_intervals.append((t0, end))
            self._turn_pause_sec += max(0.0, end - t0)
            self._active_sleep_started = None

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        """Harbor's binary_path install, with root removing the uploaded /tmp copy (sticky /tmp)."""
        binary = self.options.binary_path
        if not binary:
            await super().install(environment)
            return
        path = Path(binary).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"binary_path does not point at a file: {binary}")
        await self.ensure_system_dependencies(environment, ("ca_certificates",))
        await environment.upload_file(str(path), "/tmp/agy-custom")
        await self.exec_as_root(environment, command="chmod 755 /tmp/agy-custom")
        await self.exec_as_agent(environment, command="install -D -m 755 /tmp/agy-custom $HOME/.local/bin/agy")
        await self.exec_as_root(environment, command="rm -f /tmp/agy-custom")
        await self.exec_as_agent(environment, command="$HOME/.local/bin/agy --version")

    async def _stage_oauth_token(self, environment: BaseEnvironment) -> None:
        if not self.options.oauth_token_path:
            return
        src = Path(self.options.oauth_token_path).expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"oauth_token_path not found: {src}")
        await environment.upload_file(str(src), "/tmp/.rbb-agy-oauth")
        home = (await self.exec_as_agent(environment, command='printf %s "$HOME"')).stdout.strip()
        user = getattr(environment, "default_user", None) or "agent"
        dst = f"{home}/.gemini/antigravity-cli/antigravity-oauth-token"
        await self.exec_as_root(
            environment,
            command=(
                f"install -d -m 700 -o {shlex.quote(str(user))} {shlex.quote(str(Path(dst).parent))} && "
                f"install -D -m 600 -o {shlex.quote(str(user))} /tmp/.rbb-agy-oauth {shlex.quote(dst)} && "
                "rm -f /tmp/.rbb-agy-oauth"
            ),
        )

    async def _remove_oauth_token(self, environment: BaseEnvironment) -> None:
        if not self.options.oauth_token_path:
            return
        try:
            await self.exec_as_root(
                environment,
                command="rm -f /home/*/.gemini/antigravity-cli/antigravity-oauth-token /root/.gemini/antigravity-cli/antigravity-oauth-token /tmp/.rbb-agy-oauth",
            )
        except Exception:  # noqa: BLE001
            pass

    @override
    async def _rba_before_suspend(self, environment) -> None:
        await self._remove_oauth_token(environment)

    def _run_env(self) -> dict[str, str]:
        env = {"GEMINI_CLI_TRUST_WORKSPACE": "true"}
        if not self.options.oauth_token_path:
            api_key = self._find_api_key()
            if api_key:
                env["GEMINI_API_KEY"] = api_key
        for k in ("GOOGLE_GEMINI_BASE_URL", "GEMINI_API_BASE_URL"):
            if os.environ.get(k):
                env[k] = os.environ[k]
        env.update(self._forwarded_cli_env())
        return env

    @override
    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        prompt = await self._rba_start(environment, instruction)
        if not self.model_name or "/" not in self.model_name:
            raise ValueError("Model name must be in the format provider/model_name")
        model = self.model_name.split("/")[-1]
        await self._stage_oauth_token(environment)
        env = self._run_env()
        task_env = getattr(environment, "task_env_config", None)
        cwd = getattr(task_env, "workdir", None) or None

        if not self.options.oauth_token_path:
            await self.exec_as_agent(environment, command=self._build_settings_command(model, register_model=False,
                                                                                        activate_mcp=False))
            register = True
            try:
                listing = await self.exec_as_agent(environment, command="$HOME/.local/bin/agy models </dev/null", env=env,
                                                   timeout_sec=60)
                known = self._parse_known_models(listing.stdout or "")
                if known:
                    register = not self._model_is_known(model, known)
            except Exception:  # noqa: BLE001
                self.logger.debug("agy models listing failed; registering model")
            await self.exec_as_agent(environment, command=self._build_settings_command(model, register_model=register))
        await self.exec_as_agent(environment, command=f"touch {self._RUN_MARKER}")

        stream = self.logs_dir / STREAM
        prompt_path = self.logs_dir / PROMPT
        flags = self.build_cli_flags()

        async def run_turn(text: str, resume: bool) -> rba_harness.TurnOutcome:
            self._turn_no += 1
            self._turn_pause_sec = 0.0
            self._sleep_intervals.clear()
            turn_offset = stream.stat().st_size if stream.is_file() else 0
            cur_text = text
            cur_resume = resume
            quota_sleeps = 0
            net_sleeps = 0

            while True:
                attempt_offset = stream.stat().st_size if stream.is_file() else 0
                prompt_path.write_text(cur_text)
                prompt_path.chmod(0o644)
                conv = f"--conversation {shlex.quote(self._conversation)} " if cur_resume and self._conversation else ""
                err = f"/logs/agent/agy-stderr.{self._turn_no}.txt"
                command = (
                    f"rm -f /tmp/.agy-rc; "
                    f"( $HOME/.local/bin/agy --dangerously-skip-permissions --print-timeout {self._PRINT_TIMEOUT} "
                    f"--output-format stream-json --add-dir \"$PWD\" --model {shlex.quote(model)} {conv}"
                    f"{(flags + ' ') if flags else ''}"
                    f"--prompt=\"$(cat /logs/agent/{PROMPT})\" 2>{err} </dev/null; echo $? > /tmp/.agy-rc ) "
                    f"| stdbuf -oL tee -a /logs/agent/{STREAM} >/dev/null; "
                    f"rc=$(cat /tmp/.agy-rc 2>/dev/null || echo 1); "
                    f"if [ \"$rc\" -ne 0 ]; then tail -c {self._STDERR_REPLAY_BYTES} {err} >&2; fi; exit $rc"
                )
                exec_exc: Exception | None = None
                try:
                    await self.exec_as_agent(environment, command=command, env=env, cwd=cwd)
                except Exception as exc:
                    exec_exc = exc

                attempt_out = self._turn_outcome(stream, attempt_offset)
                stderr_txt = str(exec_exc) if exec_exc is not None else ""
                combined = "\n".join(filter(None, [attempt_out.final_text, stderr_txt]))

                q_wait = parse_quota_reset_wait(combined, quota_sleeps)
                if q_wait is not None and quota_sleeps < _MAX_QUOTA_SLEEPS_PER_TURN:
                    quota_sleeps += 1
                    await self._sleep_as_api_pause(q_wait, f"quota reset #{quota_sleeps}: {combined[:200]}")
                    if self._conversation:
                        cur_resume = True
                        cur_text = "The temporary API quota reset pause has ended. Continue your work from where you left off."
                    continue

                n_wait = parse_transient_net_wait(combined, net_sleeps)
                if n_wait is not None and net_sleeps < _MAX_TRANSIENT_SLEEPS_PER_TURN:
                    net_sleeps += 1
                    await self._sleep_as_api_pause(n_wait, f"transient net #{net_sleeps}: {combined[:200]}")
                    if self._conversation:
                        cur_resume = True
                        cur_text = "A temporary network/EOF blip occurred and has cleared. Continue your work from where you left off."
                    continue

                full_out = self._turn_outcome(stream, turn_offset)
                if exec_exc is not None:
                    exec_exc.rba_outcome = full_out
                    raise exec_exc
                return full_out

        try:
            await self._rba_drive(run_turn, prompt, environment, can_resume=lambda: self._conversation is not None)
        finally:
            await self._remove_oauth_token(environment)
            try:
                await self.exec_as_agent(environment, command=self._build_collect_trajectory_command(scoped=True))
            except Exception:  # noqa: BLE001
                pass

    def _turn_outcome(self, stream: Path, offset: int) -> rba_harness.TurnOutcome:
        text = ""
        try:
            with open(stream, "rb") as handle:
                handle.seek(offset)
                text = handle.read().decode("utf-8", errors="replace")
        except OSError:
            pass
        turn = parse_turn(text)
        if turn["session_id"]:
            self._conversation = turn["session_id"]
        extra = {}
        if turn["status"]:
            extra["status"] = turn["status"]
        if self._turn_pause_sec > 0:
            extra["quota_pause_sec"] = round(self._turn_pause_sec, 1)
        return rba_harness.TurnOutcome(tool_calls=turn["tool_calls"], final_text=turn["final"],
                                       session_id=turn["session_id"], extra=extra)

    @override
    def _classify_exec_error(self, command: str, result: Any) -> NonZeroAgentExitCodeError:
        if "--output-format stream-json" not in command:
            return super()._classify_exec_error(command, result)
        evidence = SimpleNamespace(return_code=result.return_code, stdout="", stderr=result.stderr)
        return super()._classify_exec_error(command, evidence)

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        try:
            super().populate_context_post_run(context)
        except Exception as exc:  # noqa: BLE001
            self.logger.debug(f"antigravity post-run parsing failed: {exc}")
        self._rba_fill_context(context)
