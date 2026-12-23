"""Harbor installed agent for Google's Antigravity CLI (`agy`), with the bench's RBA harness.

    PYTHONPATH=. harbor run -p tasks -i llava --env-file researchboost.env \
        -a agents.antigravity_rba:AntigravityRBA -m gemini/gemini-4-neon -n 1

Install, settings.json, trajectory collection and token usage build on Harbor's AntigravityCli (optionally installing
a pinned release binary from `--ak binary_path=/path/to/agy`). This class adds the bench's RBA harness
(`agents/rba_agent.py`): the hidden deadline, the 5 read-only skill cards in `/opt/researchboost/skills`, the round
protocol addendum, and multi-turn continuation on the same conversation (`agy --conversation <id>`) while working
time remains. Standard credentials (`GEMINI_API_KEY` / `GOOGLE_API_KEY`, optional `GOOGLE_GEMINI_BASE_URL`) are staged
into the container through the harness's `0600` credentials file so they never appear on host process command lines.
"""
import json
from pathlib import Path
import shlex
from types import SimpleNamespace
from typing import Any, override

from harbor.agents.installed.antigravity_cli import AntigravityCli, AntigravityCliOptions
from harbor.agents.installed.base import NonZeroAgentExitCodeError, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from . import rba_harness
from .rba_agent import RBAHarnessMixin, RBAOptions

STREAM = AntigravityCli._STREAM_LOG_FILENAME
PROMPT = "prompt.txt"


class AntigravityRBAOptions(AntigravityCliOptions, RBAOptions):
    pass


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

    def _run_env(self) -> dict[str, str]:
        env = {"GEMINI_CLI_TRUST_WORKSPACE": "true"}
        api_key = self._find_api_key()
        if api_key:
            env["GEMINI_API_KEY"] = api_key
        env.update(self._forwarded_cli_env())
        return env

    @override
    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        prompt = await self._rba_start(environment, instruction)
        if not self.model_name or "/" not in self.model_name:
            raise ValueError("Model name must be in the format provider/model_name")
        model = self.model_name.split("/")[-1]
        env = self._run_env()
        task_env = getattr(environment, "task_env_config", None)
        cwd = getattr(task_env, "workdir", None) or None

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
            prompt_path.write_text(text)
            prompt_path.chmod(0o644)
            offset = stream.stat().st_size if stream.is_file() else 0
            conv = f"--conversation {shlex.quote(self._conversation)} " if resume and self._conversation else ""
            err = f"/logs/agent/agy-stderr.{self._turn_no}.txt"
            command = (
                f"( $HOME/.local/bin/agy --dangerously-skip-permissions --print-timeout {self._PRINT_TIMEOUT} "
                f"--output-format stream-json --add-dir \"$PWD\" --model {shlex.quote(model)} {conv}"
                f"{(flags + ' ') if flags else ''}"
                f"--prompt=\"$(cat /logs/agent/{PROMPT})\" 2>{err} </dev/null; echo $? > /tmp/.agy-rc ) "
                f"| stdbuf -oL tee -a /logs/agent/{STREAM} >/dev/null; "
                f"rc=$(cat /tmp/.agy-rc 2>/dev/null || echo 1); "
                f"if [ \"$rc\" -ne 0 ]; then tail -c {self._STDERR_REPLAY_BYTES} {err} >&2; fi; exit $rc"
            )
            try:
                await self.exec_as_agent(environment, command=command, env=env, cwd=cwd)
            except Exception as exc:
                exc.rba_outcome = self._turn_outcome(stream, offset)
                raise
            return self._turn_outcome(stream, offset)

        try:
            await self._rba_drive(run_turn, prompt, environment, can_resume=lambda: self._conversation is not None)
        finally:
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
        return rba_harness.TurnOutcome(tool_calls=turn["tool_calls"], final_text=turn["final"],
                                       session_id=turn["session_id"])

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
