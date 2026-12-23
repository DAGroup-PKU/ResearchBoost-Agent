"""The pure parts of the Kimi Code agent: install script, command line, environment, and the parsing of Kimi Code's
`--output-format stream-json` output and session logs. No Harbor imports, so the tests run without Harbor;
agents/kimi_code_rba.py is the Harbor adapter (Harbor ships its own agents.installed.kimi_code, without the harness, the token count or a key kept off the command line).

What Kimi Code offers, as checked against 2.3.1 (the official single binary from code.kimi.com):

- `kimi -p <prompt> --output-format stream-json` answers one prompt and exits; non-interactive mode always uses the
  `auto` permission mode (no approval prompts). stdout gets one JSON object per line: `{"role":"assistant",
  "content":...}` and `{"role":"assistant","tool_calls":[...]}` messages, `{"role":"tool",...}` results and `meta`
  records, the last one `{"role":"meta","type":"session.resume_hint","session_id":"session_<uuid>"}`. Thinking is
  not written there; errors go to stderr as `error: ...`.
- `kimi -S <session id> -p ...` continues that session (same KIMI_CODE_HOME and working directory).
- The model comes from KIMI_MODEL_* environment variables (KIMI_MODEL_NAME switches it on; KIMI_MODEL_API_KEY,
  KIMI_MODEL_BASE_URL, KIMI_MODEL_MAX_CONTEXT_SIZE, KIMI_MODEL_CAPABILITIES, KIMI_MODEL_THINKING_EFFORT): an in-memory
  provider, so the key is never written to config.toml. KIMI_API_KEY in the shell environment is not read.
- KIMI_CODE_HOME holds config, sessions and logs; every model call is a `usage.record` event (inputOther, output,
  inputCacheRead, inputCacheCreation) in sessions/<workdir>/<session>/agents/<agent>/wire.jsonl, subagents included.
"""
import json
import re
import shlex
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_KIMI_VERSION = "2.3.1"
INSTALL_URL = "https://code.kimi.com/kimi-code/install.sh"
# The binary lives in the agent user's home, so installing needs no root.
INSTALL_DIR = "$HOME/.local/share/harbor-kimi-code"
BIN = INSTALL_DIR + "/bin/kimi"

HARBOR_PROVIDER = "kimi"
DEFAULT_BASE_URL = "https://api.kimi.com/coding/v1"
# Context sizes as the Kimi Code endpoint lists them (GET /models, 2026-10-24).
DEFAULT_MAX_CONTEXT = {"kimi-for-coding": 1048576, "kimi-for-coding-highspeed": 262144, "k3": 1048576,
                       "k3-256k": 262144, "k3.1-pro": 1048576, "k3.1-pro-highspeed": 1048576}
DEFAULT_CAPABILITIES = "thinking,always_thinking,image_in,tool_use"
THINKING_EFFORTS = ("low", "medium", "high", "xhigh", "max")

OUTPUT_FILENAME = "kimi-code.txt"   # the stream-json output of every run, appended, in the agent log directory
STDERR_FILENAME = "kimi-code.stderr.txt"
HOME_DIRNAME = "kimi-code"          # KIMI_CODE_HOME, in the agent log directory (sessions, logs; no credentials)
PROMPT_FILENAME = "prompt.txt"      # the current run's prompt, in the agent log directory

_VERSION = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+([.+-][0-9A-Za-z.-]+)?$")
SESSION_ID = re.compile(r"session_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def check_version(version: str) -> str:
    if not _VERSION.match(version):
        raise ValueError(f"invalid Kimi Code version {version!r}: expected X.Y.Z such as {DEFAULT_KIMI_VERSION}")
    return version


def parse_model(model_name: str | None) -> str:
    """The model id for Harbor's `-m`: `kimi/kimi-for-coding` or a bare `kimi-for-coding` -> `kimi-for-coding`."""
    if not model_name or not model_name.strip():
        raise ValueError("Kimi Code needs a model: pass -m kimi/<model id>, e.g. -m kimi/kimi-for-coding")
    provider, separator, model_id = model_name.strip().partition("/")
    if not separator:
        return provider
    if provider != HARBOR_PROVIDER:
        raise ValueError(f"Kimi Code drives the Kimi API only: use -m kimi/<model id>, not {model_name!r}")
    if not model_id or "/" in model_id:
        raise ValueError(f"invalid model {model_name!r}: expected kimi/<model id>")
    return model_id


def install_script(version: str = DEFAULT_KIMI_VERSION) -> str:
    """Shell script, run as the agent user: the official installer (it verifies the binary's checksum) into the
    user's home unless that version is already there; prints `kimi --version` last."""
    version = check_version(version)
    return "\n".join([
        "set -euo pipefail",
        f'if [ "$("{BIN}" --version 2>/dev/null | tail -1 || true)" != {shlex.quote(version)} ]; then',
        f'  curl -fsSL --retry 5 {INSTALL_URL} | KIMI_VERSION={shlex.quote(version)} '
        f'KIMI_INSTALL_DIR="{INSTALL_DIR}" KIMI_NO_MODIFY_PATH=1 bash',
        "fi",
        f'"{BIN}" --version',
    ])


def version_command() -> str:
    return f'"{BIN}" --version'


def runtime_env(model_id: str, api_key: str, home: PurePosixPath | str, *, base_url: str | None = None,
                max_context_size: int | None = None, capabilities: str | None = None,
                thinking_effort: str | None = None) -> dict[str, str]:
    """Environment of a Kimi Code run: the in-memory model (KIMI_MODEL_*), its data directory, no telemetry and no
    self-update."""
    if thinking_effort is not None and thinking_effort not in THINKING_EFFORTS:
        raise ValueError(f"invalid thinking effort {thinking_effort!r}: Kimi Code accepts {', '.join(THINKING_EFFORTS)}")
    context = max_context_size or DEFAULT_MAX_CONTEXT.get(model_id, 262144)
    env = {
        "KIMI_MODEL_NAME": model_id,
        "KIMI_MODEL_API_KEY": api_key,
        "KIMI_MODEL_BASE_URL": base_url or DEFAULT_BASE_URL,
        "KIMI_MODEL_MAX_CONTEXT_SIZE": str(context),
        "KIMI_MODEL_CAPABILITIES": capabilities or DEFAULT_CAPABILITIES,
        "KIMI_CODE_HOME": str(home),
        "KIMI_DISABLE_TELEMETRY": "1",
        "KIMI_CODE_NO_AUTO_UPDATE": "true",
        "NO_COLOR": "1",
    }
    if thinking_effort is not None:
        env["KIMI_MODEL_THINKING_EFFORT"] = thinking_effort
    return env


def run_command(log_dir: PurePosixPath | str, *, session_id: str | None = None) -> str:
    """Run Kimi Code on the prompt in <log_dir>/prompt.txt (written beforehand; a file, so text starting with `-` and
    any length are safe) and append stdout to kimi-code.txt and stderr to kimi-code.stderr.txt as they arrive; stderr
    also stays on the command's stderr, for error classification. With session_id, the run continues that session."""
    log_dir = PurePosixPath(log_dir)
    if session_id is not None and not SESSION_ID.fullmatch(session_id):
        raise ValueError(f"invalid Kimi Code session id {session_id!r}")
    resume = f"-S {session_id} " if session_id is not None else ""
    out = shlex.quote(str(log_dir / OUTPUT_FILENAME))
    err = shlex.quote(str(log_dir / STDERR_FILENAME))
    prompt = shlex.quote(str(log_dir / PROMPT_FILENAME))
    # fd 3 carries stdout around the stderr tee; pipefail (Harbor sets it) keeps kimi's exit status.
    return (
        f'{{ "{BIN}" {resume}-p "$(cat {prompt})" --output-format stream-json </dev/null 2>&1 1>&3 '
        f"| tee -a {err} >&2; }} 3>&1 | stdbuf -oL tee -a {out}"
    )


def parse_lines(text: str) -> list[dict[str, Any]]:
    """The JSON objects of the stream-json output; other lines are skipped."""
    records = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def summarize_run(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """session_id, tool_calls (count), final (the last assistant text) and the messages of one run's output."""
    summary: dict[str, Any] = {"session_id": None, "tool_calls": 0, "final": None, "messages": []}
    for record in records:
        role = record.get("role")
        if role == "meta":
            if record.get("type") == "session.resume_hint" and isinstance(record.get("session_id"), str):
                summary["session_id"] = record["session_id"]
            continue
        if role not in ("assistant", "tool"):
            continue
        summary["messages"].append(record)
        if role == "assistant":
            summary["tool_calls"] += len(record.get("tool_calls") or [])
            content = record.get("content")
            if isinstance(content, str) and content.strip():
                summary["final"] = content
    return summary


def split_runs(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The records of an appended kimi-code.txt, one list per run: a run starts at its `system.version` meta record."""
    runs: list[list[dict[str, Any]]] = []
    for record in records:
        if (record.get("role") == "meta" and record.get("type") == "system.version") or not runs:
            runs.append([])
        runs[-1].append(record)
    return runs


_USAGE_FIELDS = {"inputOther": "input", "output": "output", "inputCacheRead": "cache_read",
                 "inputCacheCreation": "cache_write"}


def session_usage(home: Path) -> dict[str, int]:
    """Summed `usage.record` events of every session log under KIMI_CODE_HOME (main agent and subagents). `prompt`
    counts cached input too (Harbor's convention): input + cache_read + cache_write."""
    totals = dict.fromkeys(("input", "output", "cache_read", "cache_write", "calls"), 0)
    root = Path(home) / "sessions"
    if root.is_dir():
        for path in sorted(root.rglob("wire.jsonl")):
            try:
                with path.open(errors="replace") as handle:
                    for line in handle:
                        if '"usage.record"' not in line:
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        usage = record.get("usage") if record.get("type") == "usage.record" else None
                        if not isinstance(usage, dict):
                            continue
                        totals["calls"] += 1
                        for key, name in _USAGE_FIELDS.items():
                            value = usage.get(key)
                            if isinstance(value, int) and not isinstance(value, bool):
                                totals[name] += value
            except OSError:
                continue
    totals["prompt"] = totals["input"] + totals["cache_read"] + totals["cache_write"]
    return totals
