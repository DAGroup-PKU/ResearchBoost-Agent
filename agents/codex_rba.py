"""Harbor's codex agent with the bench's harness (agents/rba_harness.py, the same layer as for dsh and Claude Code).

    PYTHONPATH=. harbor run -p tasks -i llava --env-file researchboost.env \\
        -a agents.codex_rba:CodexRBA -m openai/gpt-6-astra -n 1

Install, credentials, command line, logs and the trajectory are Harbor's Codex (`codex exec --json`, the session
directory kept in the agent log directory, auth.json through CODEX_AUTH_JSON_PATH or OPENAI_API_KEY); this class adds:

- the deadline, kept by the harness for its stop rules and not shown to Codex, in both modes;
- `--ak harness=rba` (default): the round protocol appended to the task statement and the skill cards in
  /opt/researchboost/skills; when the codex process returns while enough time remains, the same session is continued
  with Harbor's own resume path (`codex exec resume --last`, the session restored from the agent log directory) and
  the fixed continuation message;
- `--ak harness=none`: Harbor's codex unchanged (one run).

Each turn's output is kept: earlier turns as codex.turn-NN.txt, the last one as codex.txt (Harbor's file). Options as
Harbor's codex (reasoning_effort, ...), plus harness, continue_threshold_min, max_continuations, agent_timeout_sec and
local_compaction.

Models behind another OpenAI-compatible endpoint (OPENAI_BASE_URL set, e.g. MiniMax): Codex's built-in `openai`
provider compacts a long context remotely, through an OpenAI-only Responses API call that such endpoints do not serve,
so the run fails once the context nears the window and every continuation fails again at once. With a base URL other
than OpenAI's, the effective config.toml therefore routes the model through a custom provider (same URL, same key,
Responses wire API), and Codex compacts the context itself. `--ak local_compaction=true|false` overrides the choice.
"""
import json
from pathlib import Path
import shlex
from typing import Any, override
from urllib.parse import urlparse

from harbor.agents.installed.base import with_prompt_template
from harbor.agents.installed.codex import Codex, CodexOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from pydantic import Field

from . import rba_harness
from .rba_agent import RBAHarnessMixin, RBAOptions

STREAM = "codex.txt"
# The custom provider for an OpenAI-compatible endpoint (local context compaction).
COMPATIBLE_PROVIDER = "openai-compatible"
OPENAI_HOSTS = frozenset({"api.openai.com"})
# A host file named by the config's model_catalog_json is copied here (12-07): the config is only read in the container.
REMOTE_MODEL_CATALOG = rba_harness.DEADLINE_DIR + "/codex-model-catalog.json"
# Item types of `codex exec --json` that are the agent acting, not talking or reasoning.
TOOL_ITEMS = frozenset({"command_execution", "file_change", "mcp_tool_call", "web_search", "collab_tool_call"})


def turn_stream_name(index: int) -> str:
    return f"codex.turn-{index:02d}.txt"


def stream_events(text: str) -> list[dict[str, Any]]:
    events = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def summarize_stream(text: str) -> dict[str, Any]:
    """Thread id, tool calls (completed tool items), the last agent message, the summed usage of one run and the error
    its last turn failed on (turn.failed, e.g. "unexpected status 402 Payment Required: ..."; None when it completed)."""
    thread_id, tool_calls, final, api_error = None, 0, "", None
    usage: dict[str, int] = {}
    for event in stream_events(text):
        kind = event.get("type")
        if kind == "thread.started" and event.get("thread_id"):
            thread_id = event["thread_id"]
        elif kind == "item.completed":
            item = event.get("item") or {}
            if item.get("type") in TOOL_ITEMS:
                tool_calls += 1
            elif item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                final = item["text"]
        elif kind == "turn.completed":
            api_error = None
            for key, value in (event.get("usage") or {}).items():
                if isinstance(value, int):
                    usage[key] = usage.get(key, 0) + value
        elif kind == "turn.failed":
            api_error = str((event.get("error") or {}).get("message") or "turn failed")[:1000]
    return {"thread_id": thread_id, "tool_calls": tool_calls, "final": final, "usage": usage, "api_error": api_error}


def is_openai_url(url: str | None) -> bool:
    return not url or (urlparse(url).hostname or "").lower() in OPENAI_HOSTS


def with_model_id(command: str, model_name: str | None, model_id: str | None) -> str:
    """`codex exec ... --model <Harbor's short name>` with the full model id instead (option model_id); unchanged
    without model_id or when the command runs no `codex exec`."""
    if not model_id or not model_name or "codex exec" not in command:
        return command
    short = "--model %s " % model_name.split("/")[-1]
    return command.replace(short, "--model %s " % shlex.quote(model_id), 1)


DEFAULT_COMPATIBLE_CONTEXT_WINDOW = 272000
DEFAULT_COMPATIBLE_AUTO_COMPACT_LIMIT = 256000


def with_local_compaction(
    config: dict[str, Any],
    base_url: str,
    context_window: int | None = None,
    auto_compact_limit: int | None = None,
) -> dict[str, Any]:
    """Route non-OpenAI endpoints through a custom provider with local compaction (272k window / 256k auto-compact by
    default, matching all official Codex leaderboard evaluations) and WebSocket transport disabled."""
    config = dict(config)
    if context_window is not None:
        config["model_context_window"] = int(context_window)
    if auto_compact_limit is not None:
        config["model_auto_compact_token_limit"] = int(auto_compact_limit)
    if "model_provider" in config:
        mp = config.get("model_provider")
        providers = dict(config.get("model_providers") or {})
        if mp in ("openai-compatible", "openai-compatible-1m") and mp in providers:
            p_entry = dict(providers[mp], base_url=base_url or "https://api.openai.com/v1")
            providers[mp] = p_entry
            config["model_providers"] = providers
        return config
    providers = dict(config.get("model_providers") or {})
    providers[COMPATIBLE_PROVIDER] = {
        "name": "OpenAI-compatible endpoint",
        "base_url": base_url,
        "wire_api": "responses",
        "requires_openai_auth": True,
        "supports_websockets": False,
    }
    config["model_providers"] = providers
    config["model_provider"] = COMPATIBLE_PROVIDER
    config.setdefault("model_context_window", DEFAULT_COMPATIBLE_CONTEXT_WINDOW)
    config.setdefault("model_auto_compact_token_limit", DEFAULT_COMPATIBLE_AUTO_COMPACT_LIMIT)
    return config


class CodexRBAOptions(CodexOptions, RBAOptions):
    context_window: int | None = Field(default=None, gt=0)
    auto_compact_token_limit: int | None = Field(default=None, gt=0)
    local_compaction: bool | None = Field(
        default=None,
        description="Route the model through a custom provider so that Codex compacts the context itself instead of "
                    "calling OpenAI's remote compaction. Default: on when OPENAI_BASE_URL points to another endpoint.",
    )
    model_id: str | None = Field(
        default=None,
        description="The model id sent to the endpoint (`codex exec --model`), when it contains '/': Harbor's codex "
                    "sends only the part of the model name after its last '/' (e.g. 'azure/openai/gpt-6-astra' on "
                    "the NVIDIA inference endpoint would become 'gpt-6-astra', which that endpoint refuses).",
    )


class CodexRBA(RBAHarnessMixin, Codex):
    options_model = CodexRBAOptions
    options: CodexRBAOptions

    @override
    async def _exec(self, environment, command: str, user=None, env=None, cwd=None, timeout_sec=None):
        # Harbor's codex builds the run's environment inside run(); harness variables (_rba_env, empty: the deadline
        # is not shown to the agent) would ride along on every codex command.
        if env is not None and "CODEX_HOME" in env and self._rba_env:
            env = {**env, **self._rba_env}
        command = with_model_id(command, self.model_name, self.options.model_id)
        return await super()._exec(environment, command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)

    @override
    def _build_effective_config(self, openai_base_url: str | None = None) -> dict[str, Any]:
        config = super()._build_effective_config(openai_base_url)
        has_compat_provider = config.get("model_provider") in ("openai-compatible", "openai-compatible-1m")
        local = self.options.local_compaction
        if local is None:
            local = not is_openai_url(openai_base_url) or has_compat_provider
        if local and (openai_base_url or has_compat_provider):
            config = with_local_compaction(
                config,
                openai_base_url or "https://api.openai.com/v1",
                self.options.context_window,
                self.options.auto_compact_token_limit,
            )
        return config

    @override
    async def _upload_effective_config(self, environment: BaseEnvironment, config: dict[str, Any],
                                       remote_path: str) -> None:
        # Codex caps model_context_window at the model's metadata, 272k for a model
        # it does not know; `model_catalog_json = "<file on the host>"` in --ak config=... gives it the metadata
        catalog = (config or {}).get("model_catalog_json")
        if catalog and catalog != REMOTE_MODEL_CATALOG:
            cat_path = Path(catalog)
            if not cat_path.is_file():
                alt = Path(__file__).resolve().parents[1] / catalog
                if alt.is_file():
                    cat_path = alt
            cat_data = json.loads(cat_path.read_text())            # missing or broken: fail before the agent starts
            slug = (self.options.model_id or (self.model_name or "").split("/")[-1]).strip()
            models_list = list(cat_data.get("models") or [])
            if slug and models_list and not any(isinstance(m, dict) and m.get("slug") == slug for m in models_list):
                entry = dict(models_list[0], slug=slug, display_name=slug)
                cw = config.get("model_context_window")
                if isinstance(cw, int) and cw > 0:
                    entry["context_window"] = cw
                    entry["max_context_window"] = max(int(entry.get("max_context_window") or cw), cw)
                models_list.append(entry)
                cat_data = {**cat_data, "models": models_list}
            staged_cat = self.logs_dir / "codex-model-catalog.json"
            staged_cat.parent.mkdir(parents=True, exist_ok=True)
            staged_cat.write_text(json.dumps(cat_data, indent=2) + "\n")
            await self.exec_as_root(environment, command=f"mkdir -p {rba_harness.DEADLINE_DIR} && chmod 0755 "
                                                         f"{rba_harness.DEADLINE_DIR}")
            await environment.upload_file(staged_cat, REMOTE_MODEL_CATALOG)
            await self.exec_as_root(environment, command=f"chown root:root {REMOTE_MODEL_CATALOG} && chmod 0644 "
                                                         f"{REMOTE_MODEL_CATALOG}")
            config = {**config, "model_catalog_json": REMOTE_MODEL_CATALOG}
        await super()._upload_effective_config(environment, config, remote_path)

    @override
    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        if self._load:
            # Seeding from a trajectory is Harbor's own feature; the harness does not continue such runs.
            return await Codex.run.__wrapped__(self, instruction, environment, context)
        prompt = await self._rba_start(environment, instruction)
        self._rba_streams_done = 0
        self._rba_turns_started = 0

        async def run_turn(text: str, resume: bool) -> rba_harness.TurnOutcome:
            if resume and self._rba_turns_started:      # (the first turn of a resumed trial has no stream yet)
                await self._keep_stream(environment)
            self._rba_turns_started += 1
            self._resume = resume                       # Harbor's native continuation: codex exec resume --last
            try:
                await Codex.run.__wrapped__(self, text, environment, context)
            except BaseException as exc:
                exc.rba_outcome = self._turn_outcome()
                raise
            finally:
                self._resume = False
            return self._turn_outcome()

        await self._rba_drive(run_turn, prompt, environment,
                              can_resume=lambda: (self.logs_dir / "sessions").is_dir())

    async def _keep_stream(self, environment: BaseEnvironment) -> None:
        """Before a continuation, move the previous turn's codex.txt aside (Harbor's command overwrites it)."""
        self._rba_streams_done += 1
        source = (self.environment_logs_dir / STREAM).as_posix()
        target = (self.environment_logs_dir / turn_stream_name(self._rba_streams_done)).as_posix()
        await self.exec_as_agent(environment, command=f"if [ -f {shlex.quote(source)} ]; then mv -f "
                                                      f"{shlex.quote(source)} {shlex.quote(target)}; fi")

    def _turn_outcome(self) -> rba_harness.TurnOutcome:
        try:
            text = (self.logs_dir / STREAM).read_text(errors="replace")
        except OSError:
            text = ""
        summary = summarize_stream(text)
        extra: dict[str, Any] = {"usage": summary["usage"]}
        if summary["api_error"]:
            extra["api_error"] = summary["api_error"]
        return rba_harness.TurnOutcome(tool_calls=summary["tool_calls"], final_text=summary["final"],
                                       session_id=summary["thread_id"], extra=extra)

    @override
    async def _rba_before_suspend(self, environment: BaseEnvironment) -> None:
        # the container is committed when the run is suspended: Codex's home and its auth.json (in /tmp, which the
        # host side copies) go; Harbor's run removes them after each turn, this is the backstop
        dirs = " ".join(shlex.quote(str(d)) for d in (Codex._REMOTE_CODEX_HOME, Codex._REMOTE_CODEX_SECRETS_DIR,
                                                       Codex._REMOTE_ACP_CODEX_HOME))
        try:
            await self.exec_as_root(environment, command=f"rm -rf {dirs}")
        except Exception as exc:  # noqa: BLE001 - the host side removes them too
            self._rba_notes.append(f"Codex home not removed before the suspension ({type(exc).__name__})")

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        super().populate_context_post_run(context)
        record = self._rba_record
        if record is not None and record.turns and (self.logs_dir / STREAM).is_file():
            last_t = record.turns[-1]
            if not last_t.tool_calls or not last_t.session_id:
                s = summarize_stream((self.logs_dir / STREAM).read_text(errors="replace"))
                if s["tool_calls"] and not last_t.tool_calls:
                    last_t.tool_calls = s["tool_calls"]
                if s["thread_id"] and not last_t.session_id:
                    last_t.session_id = s["thread_id"]
                self._rba_save()
        self._rba_fill_context(context)
        path = self.logs_dir / "trajectory.json"
        if record is None or not path.is_file():
            return
        try:
            data = json.loads(path.read_text())
            final = data.setdefault("final_metrics", {})
            final["extra"] = {**(final.get("extra") or {}), "researchboost_harness": record.metadata()}
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        except (OSError, ValueError) as exc:
            self.logger.debug(f"Failed to add the harness record to {path}: {exc}")


def turn_streams(logs_dir: Path) -> list[Path]:
    """The turns' outputs in order: codex.turn-NN.txt, then codex.txt."""
    logs_dir = Path(logs_dir)
    return sorted(logs_dir.glob("codex.turn-*.txt")) + ([logs_dir / STREAM] if (logs_dir / STREAM).is_file() else [])
