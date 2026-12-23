"""The pure parts of the DeepSeek Harness (dsh) agent: install script, command line, environment and the parsing of
dsh's `--json` run events. No Harbor imports, so the tests run without Harbor; agents/dsh.py is the Harbor adapter.

What dsh offers, as checked against the pinned release (@deepseek-ai/dsh 0.2.1-rc.2):

- `dsh --profile headless --json -` answers one task read from stdin and exits; stdout gets newline-delimited run
  events (session, status, thinking, text, tool_call, tool_result, final, error), stderr gets `dsh: <CODE>: message`
  on failure, and the exit status is non-zero when the run fails. The headless app has no other flags besides
  `--session-id`: model, effort and the rest are profile configuration, which `--patch <file>` overlays.
- The model comes from the `agent-default-model` entry (provider `deepseek-official`, default model
  `deepseek-flash`); the `deepseek-official` provider speaks the Anthropic Messages API, reads its key from
  DEEPSEEK_API_KEY and its endpoint from DEEPSEEK_BASE_URL (default https://api.deepseek.com/anthropic; `/v1/messages`
  is appended).
- DSH_PERMISSION_MODE=danger-full-access selects no file sandbox and approval policy `never` (headless mode cannot
  answer approval prompts). DSH_TELEMETRY_DISABLED=<non-empty> turns off its OpenTelemetry export.
- There is no turn or step limit; reasoning effort is `off`, `low`, `high` (dsh's default) or `max`.
"""
import json
import re
import shlex
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath
from typing import Any

DSH_PACKAGE = "@deepseek-ai/dsh"
DEFAULT_DSH_VERSION = "0.2.1-rc.2"  # npm `latest` on 2026-10-23 (published 2026-10-17)
DEFAULT_NODE_VERSION = "v24.22.1"  # Node 24 LTS; bundled dsh plugins declare node >=22.19.0
MIN_NODE_VERSION = (22, 19, 0)
NODE_DIST_URL = "https://nodejs.org/dist"
# Node and the global npm prefix live in the agent user's home, so installing needs no root.
NODE_HOME = "$HOME/.local/share/harbor-dsh/node"
NODE_PATH_EXPORT = f'export PATH="{NODE_HOME}/bin:$PATH"'

DSH_PROVIDER = "deepseek-official"
HARBOR_PROVIDER = "deepseek"
REASONING_EFFORTS = ("off", "low", "high", "max")

OUTPUT_FILENAME = "dsh.txt"  # the --json event stream (plus stderr), in the agent log directory
STATE_DIRNAME = "dsh"  # patch.yml and sessions/ (dsh's own lossless session logs), in the agent log directory
# The current run's prompt, in the agent log directory (written by the adapter on the host side of the mount). dsh
# reads it on stdin, so the prompt is never part of a command line: an agent that runs `pkill -f <word>` with a word
# from its task statement (e.g. `timing.py`) would otherwise match the shell that runs dsh and kill its own harness.
PROMPT_FILENAME = "dsh-prompt.txt"
HEADLESS = "dsh --profile headless"

_DSH_VERSION = re.compile(r"^[0-9A-Za-z][0-9A-Za-z.+_-]*$")  # an npm version or dist-tag
_NODE_VERSION = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def check_dsh_version(version: str) -> str:
    if not _DSH_VERSION.match(version):
        raise ValueError(f"invalid dsh version {version!r}: expected an npm version or dist-tag such as 0.2.1-rc.2")
    return version


def check_node_version(version: str) -> str:
    """Normalize to `vX.Y.Z` and require at least 22.19.0."""
    match = _NODE_VERSION.match(version)
    if not match:
        raise ValueError(f"invalid Node.js version {version!r}: expected X.Y.Z")
    numbers = tuple(int(part) for part in match.groups())
    if numbers < MIN_NODE_VERSION:
        raise ValueError(f"Node.js {version} is too old for dsh: need >= {'.'.join(map(str, MIN_NODE_VERSION))}")
    return "v%d.%d.%d" % numbers


def parse_model(model_name: str | None) -> str:
    """The dsh model id for Harbor's `-m`: `deepseek/deepseek-flash` or a bare `deepseek-flash` -> `deepseek-flash`."""
    if not model_name or not model_name.strip():
        raise ValueError("dsh needs a model: pass -m deepseek/<model id>, e.g. -m deepseek/deepseek-flash")
    provider, separator, model_id = model_name.strip().partition("/")
    if not separator:
        return provider
    if provider != HARBOR_PROVIDER:
        raise ValueError(f"dsh drives DeepSeek's own API only: use -m deepseek/<model id>, not {model_name!r}")
    if not model_id or "/" in model_id:
        raise ValueError(f"invalid model {model_name!r}: expected deepseek/<model id>")
    return model_id


def install_script(dsh_version: str = DEFAULT_DSH_VERSION, node_version: str = DEFAULT_NODE_VERSION) -> str:
    """Shell script, run as the agent user, that installs the official Node.js build (checksum-verified) into the
    user's home unless that exact version is already there, then the pinned dsh, and prints `dsh --version` last."""
    node = check_node_version(node_version)
    package = shlex.quote(f"{DSH_PACKAGE}@{check_dsh_version(dsh_version)}")
    return "\n".join([
        "set -euo pipefail",
        f'node_home="{NODE_HOME}"',
        f"node_version={node}",
        'case "$(uname -m)" in x86_64|amd64) arch=x64 ;; aarch64|arm64) arch=arm64 ;;'
        ' *) echo "dsh agent: unsupported CPU $(uname -m)" >&2; exit 1 ;; esac',
        "if ldd --version 2>&1 | grep -qi musl || [ -f /etc/alpine-release ]; then",
        '  echo "dsh agent: the official Node.js builds need glibc; musl images are not supported" >&2; exit 1',
        "fi",
        'if [ "$("$node_home/bin/node" --version 2>/dev/null || true)" != "$node_version" ]; then',
        '  tmp=$(mktemp -d)',
        '  tarball="node-$node_version-linux-$arch.tar.gz"',
        f'  curl -fsSL --retry 5 -o "$tmp/$tarball" "{NODE_DIST_URL}/$node_version/$tarball"',
        f'  curl -fsSL --retry 5 -o "$tmp/SHASUMS256.txt" "{NODE_DIST_URL}/$node_version/SHASUMS256.txt"',
        """  (cd "$tmp" && awk -v name="$tarball" '$2 == name' SHASUMS256.txt | sha256sum -c -)""",
        '  rm -rf "$node_home" && mkdir -p "$node_home"',
        '  tar -xzf "$tmp/$tarball" -C "$node_home" --strip-components=1',
        '  rm -rf "$tmp"',
        "fi",
        NODE_PATH_EXPORT,
        # dsh needs its install scripts (a spawn helper for subprocesses, node-pty), so no --ignore-scripts.
        f"npm install -g --no-fund --no-audit --no-update-notifier --loglevel=error {package}",
        "dsh --version",
    ])


def version_command() -> str:
    return f"{NODE_PATH_EXPORT}; dsh --version"


def build_patch(model_id: str, sessions_dir: PurePosixPath | str, *, reasoning_effort: str | None = None,
                max_output_tokens: int | None = None,
                compaction_threshold_ratio: float | None = None) -> list[dict[str, Any]]:
    """The `--patch` overlay (a Cordis patch list; a patch's `config` replaces the entry's whole config).

    It selects the model and effort, writes dsh's session log as plain JSONL into the agent log directory, and turns
    off the session-title side request (a UI-only extra model call whose tokens the run events would not count)."""
    model: dict[str, Any] = {"provider": DSH_PROVIDER, "model": model_id}
    if reasoning_effort is not None:
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(
                f"invalid reasoning effort {reasoning_effort!r}: dsh accepts {', '.join(REASONING_EFFORTS)}")
        model["reasoningEffort"] = reasoning_effort
    patch: list[dict[str, Any]] = [
        {"id": "agent-default-model", "config": model},
        {"id": "session-persistence-jsonl", "config": {"root": str(sessions_dir), "compression": "none"}},
        {"id": "session-title-llm", "disabled": True},
    ]
    if compaction_threshold_ratio is not None:
        # dsh's compaction-basic: compact once the context reaches thresholdRatio x the model's context window
        # (deepseek-flash: 1,000,000), keeping its default tail (retainRatio 0.16 of the window minus the reserved
        # output). 0.256 compacts at 256k, the window of the other agents (as in the 11-01 runs).
        if isinstance(compaction_threshold_ratio, bool) or not 0 < float(compaction_threshold_ratio) < 1:
            raise ValueError(f"invalid compaction_threshold_ratio {compaction_threshold_ratio!r}: expected 0 < r < 1")
        patch.append({"id": "compaction-basic", "config": {"thresholdRatio": float(compaction_threshold_ratio)}})
    if max_output_tokens is not None:
        if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int) or max_output_tokens < 1:
            raise ValueError(f"invalid max_output_tokens {max_output_tokens!r}: expected a positive integer")
        patch.append({"id": "llm-deepseek", "config": {"maxTokens": max_output_tokens}})
    return patch


def run_command(patch: list[dict[str, Any]], log_dir: PurePosixPath | str, *, session_id: str | None = None) -> str:
    """Write the patch, then run dsh headless on the prompt in <log_dir>/dsh-prompt.txt (written beforehand; read on
    stdin, so text starting with `-` is safe and the prompt never appears in a process's command line) and tee its
    event stream, stderr included, to <log_dir>/dsh.txt as it arrives.

    With session_id, dsh adopts that persisted session (`--session-id`: the same conversation, continued; it must
    run in the session's working directory with the same session store) and the stream is appended to dsh.txt,
    where each run starts with its own `session` event."""
    log_dir = PurePosixPath(log_dir)
    state = log_dir / STATE_DIRNAME
    patch_path = shlex.quote(str(state / "patch.yml"))
    sessions = patch_sessions_dir(patch)
    resume = f"--session-id {shlex.quote(session_id)} " if session_id is not None else ""
    append = "-a " if session_id is not None else ""
    return (
        f"{NODE_PATH_EXPORT}; "
        f"mkdir -p {shlex.quote(str(state))} {shlex.quote(sessions)} && "
        # YAML is a superset of JSON, so the overlay is written as JSON.
        f"printf '%s\\n' {shlex.quote(json.dumps(patch))} > {patch_path} && "
        f"{HEADLESS} --patch {patch_path} {resume}--json - < {shlex.quote(str(log_dir / PROMPT_FILENAME))} "
        f"2>&1 | stdbuf -oL tee {append}{shlex.quote(str(log_dir / OUTPUT_FILENAME))}"
    )


def stale_run_cleanup_command() -> str:
    """Before a run that resumes a session: end any headless dsh left by an interrupted run (killed with its shell, it
    keeps running and holds the session's write handle, so the resume fails with "already owned by an active write
    handle"), and wait until it is gone. The `[d]` keeps the pattern from matching this command's own shell."""
    pattern = shlex.quote("[d]" + HEADLESS[1:])
    return (f'pkill -KILL -u "$(id -u)" -f {pattern} 2>/dev/null; '
            f'for i in $(seq 1 40); do pgrep -u "$(id -u)" -f {pattern} >/dev/null || exit 0; sleep 0.5; done; '
            'echo "a headless dsh is still running" >&2; exit 0')


def patch_sessions_dir(patch: list[dict[str, Any]]) -> str:
    for entry in patch:
        if entry.get("id") == "session-persistence-jsonl":
            return entry["config"]["root"]
    raise ValueError("the patch does not set session-persistence-jsonl")


def runtime_env(connection_env: Mapping[str, str], *, telemetry: bool = False) -> dict[str, str]:
    """Environment for the dsh run: the model connection (DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL when configured), full
    autonomy (no sandbox, never ask for approval) and, unless asked for, no telemetry."""
    env = dict(connection_env)
    env["DSH_PERMISSION_MODE"] = "danger-full-access"
    if not telemetry:
        env["DSH_TELEMETRY_DISABLED"] = "1"
    return env


def parse_events(text: str) -> list[dict[str, Any]]:
    """The JSON objects of the event stream; other lines (stderr) are skipped."""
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


def split_runs(events: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The events of an appended dsh.txt, one list per dsh run: a run starts at its `session` event (events before
    the first one belong to the first run)."""
    runs: list[list[dict[str, Any]]] = []
    for event in events:
        if event.get("type") == "session" or not runs:
            runs.append([])
        runs[-1].append(event)
    return runs


def count_tool_calls(events: Iterable[Mapping[str, Any]]) -> int:
    return sum(1 for event in events if event.get("type") == "tool_call")


def is_failure_event(event: Mapping[str, Any]) -> bool:
    """Events that describe how a run failed (for error classification): `error` and a turn that ended in error."""
    if event.get("type") == "error":
        return True
    reason = event.get("reason")
    return (event.get("type") == "status" and event.get("phase") == "turn_end" and isinstance(reason, dict)
            and reason.get("kind") == "error")


_USAGE_FIELDS = {"inputTokens": "input", "outputTokens": "output", "cacheReadTokens": "cache_read",
                 "cacheWriteTokens": "cache_write", "reasoningTokens": "reasoning", "totalTokens": "total"}


def _usage(raw: Any) -> dict[str, int] | None:
    if not isinstance(raw, dict):
        return None
    usage = {name: raw[key] for key, name in _USAGE_FIELDS.items()
             if isinstance(raw.get(key), int) and not isinstance(raw.get(key), bool)}
    return usage or None


def summarize_run(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Group the run events into model steps.

    Each step has turn, step, thinking, text, tool_calls (id, name, input), results (call id, status, text) and
    usage (input, output, cache_read, cache_write, reasoning, total; None when dsh did not report it). Usage in the
    events is per step and covers retried attempts; it is the main agent's only (not subagents')."""
    summary: dict[str, Any] = {"session_id": None, "cwd": None, "steps": [], "final": None, "errors": []}
    steps = summary["steps"]
    current: dict[str, Any] | None = None

    def open_step(turn=None, step=None):
        nonlocal current
        current = {"turn": turn, "step": step, "thinking": [], "text": [], "tool_calls": [], "results": [],
                   "usage": None}
        steps.append(current)
        return current

    for event in events:
        kind = event.get("type")
        if kind == "session":
            summary["session_id"] = event.get("sessionId")
            summary["cwd"] = event.get("cwd")
        elif kind == "status":
            phase = event.get("phase")
            if phase == "step_start":
                open_step(event.get("turn"), event.get("step"))
            elif phase == "step_end":
                target = current if current is not None else open_step(event.get("turn"), event.get("step"))
                target["usage"] = _usage(event.get("usage"))
                current = None
            elif is_failure_event(event):
                error = event["reason"].get("error")
                summary["errors"].append(error if isinstance(error, dict) else {"message": str(error)})
        elif kind in ("thinking", "text"):
            target = current if current is not None else open_step()
            if isinstance(event.get("text"), str):
                target[kind].append(event["text"])
        elif kind == "tool_call":
            target = current if current is not None else open_step()
            target["tool_calls"].append({"id": str(event.get("callId")), "name": str(event.get("tool")),
                                         "input": event.get("input")})
        elif kind == "tool_result":
            target = current if current is not None else open_step()
            target["results"].append({"call_id": str(event.get("callId")), "status": event.get("status"),
                                      "text": event.get("result")})
        elif kind == "final":
            summary["final"] = event.get("text")
        elif kind == "error":
            summary["errors"].append({"message": event.get("message")})
    summary["usage"] = usage_totals(steps)
    return summary


def usage_totals(steps: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Summed step usage; `unreported_steps` counts steps without usage. `prompt` follows Harbor's convention of
    counting cached input: input + cache_read + cache_write (dsh's input excludes cache reads)."""
    totals = dict.fromkeys(("input", "output", "cache_read", "cache_write", "reasoning", "total"), 0)
    totals["unreported_steps"] = 0
    for step in steps:
        usage = step.get("usage")
        if not usage:
            totals["unreported_steps"] += 1
            continue
        for key in ("input", "output", "cache_read", "cache_write", "reasoning", "total"):
            totals[key] += usage.get(key, 0)
    totals["prompt"] = totals["input"] + totals["cache_read"] + totals["cache_write"]
    return totals
