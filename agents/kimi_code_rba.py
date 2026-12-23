"""Harbor installed agent for Kimi Code (the `kimi` CLI of Moonshot AI), with the bench's harness.

    PYTHONPATH=. harbor run -p tasks -i llava --env-file researchboost.env \\
        -a agents.kimi_code_rba:KimiCodeRBA -m kimi/kimi-for-coding -n 1

At setup it installs the official Kimi Code binary (checksum-verified by its installer) into the agent user's home.
It runs `kimi -p ... --output-format stream-json` on the instruction in the task's workdir (non-interactive mode
never asks for approval). KIMI_API_KEY (or MOONSHOT_API_KEY), from --secrets-env-file, reaches the container only
through the harness's credentials file (agents/rba_agent.py), as KIMI_MODEL_API_KEY; KIMI_BASE_URL overrides the
endpoint (default https://api.kimi.com/coding/v1, the Kimi Code membership API). Logs, in the trial's agent log
directory: `kimi-code.txt` (the stream-json output of every run), `kimi-code.stderr.txt`, `kimi-code/` (KIMI_CODE_HOME:
Kimi Code's own session logs with the per-call token usage, subagents included) and `prompt.txt` (the last prompt).

Options (`--ak key=value`): version (default pinned), thinking_effort (low|medium|high|xhigh|max), max_context_size,
capabilities. The harness options are those of agents/rba_agent.py (`--ak harness=rba|none`, default rba): with rba
the same session is continued (`kimi -S <session id>`) with the fixed continuation message while enough time remains.
The pure logic lives in agents/kimi_code_cli.py.
"""
from types import SimpleNamespace
from typing import Any, Literal, override

from pydantic import Field, field_validator

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import (
    AgentAuthenticationError,
    ApiRateLimitError,
    ApiUsageLimitError,
    BaseInstalledAgent,
    ContextWindowExceededError,
    ErrorPattern,
    NonZeroAgentExitCodeError,
    with_prompt_template,
)
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from . import kimi_code_cli, rba_harness
from .rba_agent import RBAHarnessMixin, RBAOptions


class KimiCodeRBAOptions(InstalledAgentOptions, RBAOptions):
    version: str | None = Field(
        default=None,
        description=f"Kimi Code version to install (default {kimi_code_cli.DEFAULT_KIMI_VERSION}).",
    )
    thinking_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = Field(
        default=None,
        description="KIMI_MODEL_THINKING_EFFORT; default: the model's own.",
    )
    max_context_size: int | None = Field(
        default=None, ge=1,
        description="KIMI_MODEL_MAX_CONTEXT_SIZE; default by model (kimi_code_cli.DEFAULT_MAX_CONTEXT, else 262144).",
    )
    capabilities: str | None = Field(
        default=None,
        description=f"KIMI_MODEL_CAPABILITIES (default {kimi_code_cli.DEFAULT_CAPABILITIES}).",
    )

    @field_validator("version")
    @classmethod
    def _check_version(cls, value: str | None) -> str | None:
        return None if value is None else kimi_code_cli.check_version(value)


class KimiCodeRBA(RBAHarnessMixin, BaseInstalledAgent):
    capabilities = AgentCapabilities()
    DEFAULT_SETUP_TIMEOUT_SEC = 900.0
    # Matched against stderr only (see _classify_exec_error): the model's text and tool output must not match.
    ERROR_PATTERNS = [
        *BaseInstalledAgent.ERROR_PATTERNS,
        ErrorPattern(r"(?i)error:.*(401|unauthori[sz]ed|invalid[ _-]?(api[ _-]?)?key|authentication)",
                     AgentAuthenticationError),
        ErrorPattern(r"(?i)error:.*(402|insufficient (balance|quota)|quota exceeded|usage limit)", ApiUsageLimitError),
        ErrorPattern(r"(?i)error:.*(429|rate limit)", ApiRateLimitError),
        ErrorPattern(r"(?i)error:.*context (window|length).*(exceed|too long)", ContextWindowExceededError),
    ]

    options_model = KimiCodeRBAOptions
    options: KimiCodeRBAOptions

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._version is None:
            self._version = kimi_code_cli.DEFAULT_KIMI_VERSION
        self._session_id: str | None = None

    @staticmethod
    @override
    def name() -> str:
        return "kimi-code"

    @override
    def get_version_command(self) -> str | None:
        return kimi_code_cli.version_command()

    @override
    def parse_version(self, stdout: str) -> str:
        return stdout.strip().splitlines()[-1].strip()

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(environment, ("curl", "tar", "coreutils"))
        result = await self.exec_as_agent(environment, command=kimi_code_cli.install_script(self._version))
        if result.stdout and result.stdout.strip():
            self._version = self.parse_version(result.stdout)

    def build_run_env(self) -> dict[str, str]:
        api_key = self._get_env("KIMI_API_KEY", "MOONSHOT_API_KEY")
        if not api_key:
            raise AgentAuthenticationError("Kimi Code needs KIMI_API_KEY (or MOONSHOT_API_KEY) in --secrets-env-file")
        return kimi_code_cli.runtime_env(
            kimi_code_cli.parse_model(self.model_name),
            api_key,
            self.environment_logs_dir / kimi_code_cli.HOME_DIRNAME,
            base_url=self._get_env("KIMI_BASE_URL"),
            max_context_size=self.options.max_context_size,
            capabilities=self.options.capabilities,
            thinking_effort=self.options.thinking_effort,
        )

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        prompt = await self._rba_start(environment, instruction)
        task_env = getattr(environment, "task_env_config", None)
        cwd = getattr(task_env, "workdir", None) or None
        env = {**self.build_run_env(), **(self._rba_env or {})}
        stream = self.logs_dir / kimi_code_cli.OUTPUT_FILENAME
        prompt_path = self.logs_dir / kimi_code_cli.PROMPT_FILENAME
        await self.exec_as_agent(environment, command=f"mkdir -p {self.environment_logs_dir / kimi_code_cli.HOME_DIRNAME}")

        async def run_turn(text: str, resume: bool) -> rba_harness.TurnOutcome:
            # The agent log directory is mounted from the host: the prompt is written there, read by the command.
            prompt_path.write_text(text)
            prompt_path.chmod(0o644)
            offset = stream.stat().st_size if stream.is_file() else 0
            result = None
            try:
                result = await self.exec_as_agent(
                    environment,
                    command=kimi_code_cli.run_command(self.environment_logs_dir,
                                                      session_id=self._session_id if resume else None),
                    env=env,
                    cwd=cwd,
                )
            except Exception as exc:
                exc.rba_outcome = self._turn_outcome(stream, offset, None)
                raise
            return self._turn_outcome(stream, offset, result)

        await self._rba_drive(run_turn, prompt, environment, can_resume=lambda: self._session_id is not None)

    def _turn_outcome(self, stream, offset: int, result: Any) -> rba_harness.TurnOutcome:
        """One run's tool calls, final text and session id, from what it appended to kimi-code.txt."""
        text = ""
        try:
            with open(stream, "rb") as handle:
                handle.seek(offset)
                text = handle.read().decode("utf-8", errors="replace")
        except OSError:
            pass
        if not text.strip() and result is not None:
            text = result.stdout or ""
        summary = kimi_code_cli.summarize_run(kimi_code_cli.parse_lines(text))
        if summary["session_id"]:
            self._session_id = summary["session_id"]
        return rba_harness.TurnOutcome(tool_calls=summary["tool_calls"], final_text=summary["final"] or "",
                                       session_id=summary["session_id"])

    @override
    def _classify_exec_error(self, command: str, result: Any) -> NonZeroAgentExitCodeError:
        """Classify a failed Kimi Code run from its stderr only."""
        if "--output-format stream-json" not in command:
            return super()._classify_exec_error(command, result)
        evidence = SimpleNamespace(return_code=result.return_code, stdout="", stderr=result.stderr)
        return super()._classify_exec_error(command, evidence)

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        self._rba_fill_context(context)
        usage = kimi_code_cli.session_usage(self.logs_dir / kimi_code_cli.HOME_DIRNAME)
        if usage["calls"]:
            context.n_input_tokens = usage["prompt"]
            context.n_output_tokens = usage["output"]
            context.n_cache_tokens = usage["cache_read"]
            context.metadata = {**(context.metadata or {}), "kimi_code_usage": usage}
