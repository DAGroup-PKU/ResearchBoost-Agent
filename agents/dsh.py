"""Harbor installed agent for DeepSeek Harness (`dsh`, npm @deepseek-ai/dsh, MIT): DeepSeek's own coding agent.

    PYTHONPATH=. harbor run -p tasks -i llava --env-file researchboost.env \\
        -a agents.dsh:DeepSeekHarness -m deepseek/deepseek-flash -n 1

At setup it installs the official Node.js build and a pinned dsh into the agent user's home (no root needed beyond
the image's curl/tar/coreutils). It runs `dsh --profile headless --json` on the instruction in the task's workdir
with no sandbox and no approval prompts. DEEPSEEK_API_KEY and, when set, DEEPSEEK_BASE_URL (an Anthropic-Messages
root, default https://api.deepseek.com/anthropic) are passed through. Logs, in the trial's agent log directory:
`dsh.txt` (the event stream and stderr), `dsh/sessions/` (dsh's own lossless session JSONL), `dsh/patch.yml` (the
configuration overlay) and `trajectory.json` (ATIF, from the event stream, whose strings dsh caps at 8 KB).

Options (`--ak key=value`): version (dsh, default pinned), node_version, reasoning_effort (off|low|high|max; also
`--effort`), max_output_tokens, compaction_threshold_ratio (compaction-basic thresholdRatio), telemetry. dsh has no turn limit, so there is no max-turns option.
The pure logic lives in agents/dsh_cli.py.

The bench's harness (agents/rba_harness.py, the same layer as for Claude Code): `--ak harness=rba` (default) appends
the round protocol to the task statement, installs the skill cards and resumes the same dsh session
(`--session-id`) with a fixed continuation message while enough time remains; `--ak harness=none` is the plain task
statement and one run. Options continue_threshold_min, max_continuations, agent_timeout_sec. Every run's events are
appended to dsh.txt; agent/rba/harness.json records the turns.
"""
import json
from types import SimpleNamespace
from typing import Any, Literal, override

from pydantic import Field, field_validator

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import (
    AgentAuthenticationError,
    ApiInternalServerError,
    ApiRateLimitError,
    ApiResponseStalledError,
    ApiUsageLimitError,
    BaseInstalledAgent,
    ContextWindowExceededError,
    ErrorPattern,
    NetworkConnectionError,
    NonZeroAgentExitCodeError,
    UnknownApiError,
    filter_jsonl_events,
    with_prompt_template,
)
from harbor.agents.model_connection import ModelConnectionSpec
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import (
    Agent,
    FinalMetrics,
    Metrics,
    Observation,
    ObservationResult,
    Step,
    ToolCall,
    Trajectory,
)
from harbor.utils.trajectory_utils import format_trajectory_json

from . import dsh_cli, rba_harness
from .rba_agent import RBAHarnessMixin, RBAOptions


class DeepSeekHarnessOptions(InstalledAgentOptions, RBAOptions):
    version: str | None = Field(
        default=None,
        description=f"@deepseek-ai/dsh version or dist-tag to install (default {dsh_cli.DEFAULT_DSH_VERSION}).",
    )
    node_version: str = Field(
        default=dsh_cli.DEFAULT_NODE_VERSION,
        description="Node.js version installed for dsh (official build, >= 22.19.0).",
    )
    reasoning_effort: Literal["off", "low", "high", "max"] | None = Field(
        default=None,
        description="dsh reasoning effort; dsh's default is high.",
    )
    max_output_tokens: int | None = Field(
        default=None,
        ge=1,
        description="Output-token cap per model response (dsh's llm-deepseek maxTokens; default 256000).",
    )
    compaction_threshold_ratio: float | None = Field(
        default=None, gt=0, lt=1,
        description="dsh compaction-basic thresholdRatio: compact at this fraction of the model's context window "
                    "(deepseek-flash 1,000,000; 0.256 = 256k); default dsh's own (0.8 of the window minus the "
                    "reserved output).",
    )
    telemetry: bool = Field(
        default=False,
        description="Keep dsh's OpenTelemetry export on (off by default: DSH_TELEMETRY_DISABLED=1).",
    )

    @field_validator("version")
    @classmethod
    def _check_version(cls, value: str | None) -> str | None:
        return None if value is None else dsh_cli.check_dsh_version(value)

    @field_validator("node_version")
    @classmethod
    def _check_node_version(cls, value: str) -> str:
        return dsh_cli.check_node_version(value)


class DeepSeekHarness(RBAHarnessMixin, BaseInstalledAgent):
    capabilities = AgentCapabilities(atif=True)
    # The provider is always DeepSeek, so a bare `-m deepseek-flash` still finds DEEPSEEK_API_KEY.
    MODEL_CONNECTION = ModelConnectionSpec(default_provider=dsh_cli.HARBOR_PROVIDER, passthrough=True)
    # npm installs about 850 MB of dsh plugins: 1-3 min measured, so Harbor's 360 s default is too tight.
    DEFAULT_SETUP_TIMEOUT_SEC = 1200.0
    # On failure dsh prints `dsh: <CODE>: <message>` to stderr (codes from @deepseek-ai/dsh-llm).
    ERROR_PATTERNS = [
        *BaseInstalledAgent.ERROR_PATTERNS,
        ErrorPattern(r"dsh: (?:AUTH|MISSING_CREDENTIAL|INVALID_CREDENTIAL):", AgentAuthenticationError),
        ErrorPattern(r"dsh: (?:QUOTA|ACCOUNT_QUOTA):", ApiUsageLimitError),
        ErrorPattern(r"dsh: RATE_LIMIT:", ApiRateLimitError),
        ErrorPattern(r"dsh: CONTEXT_WINDOW_EXCEEDED:", ContextWindowExceededError),
        ErrorPattern(r"dsh: SERVER:", ApiInternalServerError),
        ErrorPattern(r"dsh: TIMEOUT:", ApiResponseStalledError),
        ErrorPattern(r"dsh: TRANSPORT:", NetworkConnectionError),
        ErrorPattern(r"dsh: (?:INVALID_REQUEST|EMPTY_RESPONSE|HTTP_\d+):", UnknownApiError),
    ]

    options_model = DeepSeekHarnessOptions
    options: DeepSeekHarnessOptions

    _TRAJECTORY_FILENAME = "trajectory.json"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._version is None:
            self._version = dsh_cli.DEFAULT_DSH_VERSION
        self._instruction: str | None = None
        self._prompts: list[str] = []
        self._session_id: str | None = None

    @staticmethod
    @override
    def name() -> str:
        return "dsh"

    @override
    def get_version_command(self) -> str | None:
        return dsh_cli.version_command()

    @override
    def parse_version(self, stdout: str) -> str:
        return stdout.strip().splitlines()[-1].strip()

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(environment, ("curl", "tar", "coreutils"))
        result = await self.exec_as_agent(
            environment,
            command=dsh_cli.install_script(self._version, self.options.node_version),
        )
        # Record what npm resolved (matters for a dist-tag such as `latest`).
        if result.stdout and result.stdout.strip():
            self._version = self.parse_version(result.stdout)

    def build_run_command(self, session_id: str | None = None) -> str:
        """The run command; it reads the prompt from <agent log dir>/dsh-prompt.txt, which run() writes first."""
        patch = dsh_cli.build_patch(
            dsh_cli.parse_model(self.model_name),
            self.environment_logs_dir / dsh_cli.STATE_DIRNAME / "sessions",
            reasoning_effort=self.options.reasoning_effort,
            max_output_tokens=self.options.max_output_tokens,
            compaction_threshold_ratio=self.options.compaction_threshold_ratio,
        )
        return dsh_cli.run_command(patch, self.environment_logs_dir, session_id=session_id)

    def build_run_env(self) -> dict[str, str]:
        return dsh_cli.runtime_env(self.model_connection.env, telemetry=self.options.telemetry)

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        prompt = await self._rba_start(environment, instruction)
        self._instruction = prompt
        self._prompts = []
        task_env = getattr(environment, "task_env_config", None)
        cwd = getattr(task_env, "workdir", None) or None
        env = {**self.build_run_env(), **(self._rba_env or {})}
        stream = self.logs_dir / dsh_cli.OUTPUT_FILENAME
        prompt_path = self.logs_dir / dsh_cli.PROMPT_FILENAME

        async def run_turn(text: str, resume: bool) -> rba_harness.TurnOutcome:
            self._prompts.append(text)
            # The agent log directory is mounted from the host: the prompt is written there, read by the command.
            prompt_path.write_text(text)
            prompt_path.chmod(0o644)
            if resume:
                await self.exec_as_agent(environment, command=dsh_cli.stale_run_cleanup_command())
            offset = stream.stat().st_size if resume and stream.is_file() else 0
            result = None
            try:
                result = await self.exec_as_agent(
                    environment,
                    command=self.build_run_command(self._session_id if resume else None),
                    env=env,
                    cwd=cwd,
                )
            except Exception as exc:
                exc.rba_outcome = self._turn_outcome(stream, offset, None)
                raise
            return self._turn_outcome(stream, offset, result)

        await self._rba_drive(run_turn, prompt, environment, can_resume=lambda: self._session_id is not None)

    def _turn_outcome(self, stream, offset: int, result: Any) -> rba_harness.TurnOutcome:
        """One run's tool calls, final text and session id, from what it appended to dsh.txt (the logs directory is
        mounted from the host) or else from the command's output."""
        text = ""
        try:
            with open(stream, "rb") as handle:
                handle.seek(offset)
                text = handle.read().decode("utf-8", errors="replace")
        except OSError:
            pass
        if not text.strip() and result is not None:
            text = result.stdout or ""
        events = dsh_cli.parse_events(text)
        summary = dsh_cli.summarize_run(events)
        if summary["session_id"]:
            self._session_id = summary["session_id"]
        return rba_harness.TurnOutcome(tool_calls=dsh_cli.count_tool_calls(events),
                                       final_text=summary["final"] or "", session_id=summary["session_id"])

    @override
    def _classify_exec_error(self, command: str, result: Any) -> NonZeroAgentExitCodeError:
        """Classify a failed dsh run from its failure events and stderr only: text, thinking and tool output in the
        event stream must not match the error patterns."""
        if "dsh --profile headless" not in command:
            return super()._classify_exec_error(command, result)
        evidence = SimpleNamespace(
            return_code=result.return_code,
            stdout=filter_jsonl_events(result.stdout, dsh_cli.is_failure_event),
            stderr=result.stderr,
        )
        return super()._classify_exec_error(command, evidence)

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        self._rba_fill_context(context)
        output = self.logs_dir / dsh_cli.OUTPUT_FILENAME
        try:
            text = output.read_text(errors="replace")
        except OSError:
            return
        events = dsh_cli.parse_events(text)
        summary = dsh_cli.summarize_run(events)
        usage = summary["usage"]
        if summary["steps"]:
            context.n_input_tokens = usage["prompt"]
            context.n_output_tokens = usage["output"]
            context.n_cache_tokens = usage["cache_read"]
        runs = [dsh_cli.summarize_run(run) for run in dsh_cli.split_runs(events)]
        trajectory = self.build_trajectory(summary, runs if len(runs) > 1 else None)
        if trajectory is None:
            return
        path = self.logs_dir / self._TRAJECTORY_FILENAME
        try:
            path.write_text(format_trajectory_json(trajectory.to_json_dict()))
        except OSError as exc:
            self.logger.debug(f"Failed to write dsh trajectory {path}: {exc}")

    @staticmethod
    def _metrics(usage: dict[str, int] | None) -> Metrics | None:
        if not usage:
            return None
        return Metrics(
            prompt_tokens=usage.get("input", 0) + usage.get("cache_read", 0) + usage.get("cache_write", 0),
            completion_tokens=usage.get("output", 0),
            cached_tokens=usage.get("cache_read", 0),
            extra={
                "cache_write_tokens": usage.get("cache_write", 0),
                "reasoning_tokens": usage.get("reasoning", 0),
                "dsh_total_tokens": usage.get("total", 0),
            },
        )

    def build_trajectory(self, summary: dict[str, Any], runs: list[dict[str, Any]] | None = None) -> Trajectory | None:
        """ATIF trajectory from summarize_run(): the instruction, one agent step per dsh model step, and the errors.
        With several dsh runs (continuations of the session), `runs` holds summarize_run() of each, and every run
        after the first starts with its continuation message as a user step."""
        steps: list[Step] = []
        prompts = self._prompts or ([self._instruction] if self._instruction else [])
        if runs is None:
            runs = [summary]
        raw_steps: list[tuple[str | None, dict[str, Any]]] = []
        for index, run in enumerate(runs):
            prompt = prompts[index] if index < len(prompts) else None
            raw_steps.append((prompt, None))
            raw_steps += [(None, raw) for raw in run["steps"]]
        for prompt, raw in raw_steps:
            if raw is None:
                if prompt:
                    steps.append(Step(step_id=len(steps) + 1, source="user", message=prompt))
                continue
            if not (raw["thinking"] or raw["text"] or raw["tool_calls"] or raw["usage"]):
                continue  # a failed attempt with nothing to show; its error is recorded below
            calls = [
                ToolCall(
                    tool_call_id=call["id"],
                    function_name=call["name"],
                    arguments=call["input"] if isinstance(call["input"], dict) else {"input": call["input"]},
                )
                for call in raw["tool_calls"]
            ]
            call_ids = {call.tool_call_id for call in calls}
            results = [
                ObservationResult(
                    source_call_id=result["call_id"],
                    content=result["text"] if isinstance(result["text"], str) else json.dumps(result["text"]),
                    extra={"status": result["status"]},
                )
                for result in raw["results"]
                if result["call_id"] in call_ids
            ]
            steps.append(Step(
                step_id=len(steps) + 1,
                source="agent",
                model_name=self.model_name,
                message="\n".join(raw["text"]).strip(),
                reasoning_content="\n".join(raw["thinking"]).strip() or None,
                tool_calls=calls or None,
                observation=Observation(results=results) if calls else None,
                metrics=self._metrics(raw["usage"]),
                llm_call_count=1,
                extra={"dsh_turn": raw["turn"], "dsh_step": raw["step"]},
            ))
        for error in summary["errors"]:
            steps.append(Step(
                step_id=len(steps) + 1,
                source="system",
                message=f"dsh error: {error.get('code', '')} {error.get('message', '')}".strip(),
                extra={"dsh_error": error},
            ))
        if not steps:
            return None
        usage = summary["usage"]
        harness = self._rba_record.metadata() if self._rba_record is not None else None
        return Trajectory(
            schema_version="ATIF-v1.7",
            session_id=summary["session_id"] or "unknown",
            agent=Agent(name=self.name(), version=self.version() or "unknown", model_name=self.model_name),
            steps=steps,
            notes="Built from dsh's --json run events, whose strings dsh caps at 8 KB; dsh/sessions/ holds the "
                  "full session log. Token counts cover the main agent, not subagents.",
            final_metrics=FinalMetrics(
                total_prompt_tokens=usage["prompt"],
                total_completion_tokens=usage["output"],
                total_cached_tokens=usage["cache_read"],
                total_steps=len(steps),
                extra={
                    "cache_write_tokens": usage["cache_write"],
                    "reasoning_tokens": usage["reasoning"],
                    "dsh_total_tokens": usage["total"],
                    "steps_without_usage": usage["unreported_steps"],
                    **({"researchboost_harness": harness} if harness else {}),
                },
            ),
        )
