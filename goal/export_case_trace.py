#!/usr/bin/env python3
"""Export a sanitized, structured ResearchBoost-Agent case trace bundle.

Collects from a task workspace ($WORK/<task>):
  - ws/WORK_LOG.md
  - SUPERVISOR.md (task dir, formulation dir, or --supervisor)
  - ws/runs/clawo-final/latest/check.json (or newest final check / --check)
  - clawo/judge.sha256 & ws/FINAL.json (when present)
  - Agent session JSONL traces from:
      * home/.codex/sessions/**/*.jsonl (Codex)
      * home/.claude/projects/**/*.jsonl (Claude Code)
      * home/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript_full.jsonl (Antigravity; falls back to transcript.jsonl)
      * any extra JSONL paths passed via --extra-session

Automatically strips API keys, OAuth/JWT tokens, private IPs, and host/user paths,
writes a structured `trace.json` (schema `rba-trace@1`) and human-readable `TRACE.md`,
compresses sanitized session JSONL to `sessions/*.sanitized.jsonl.gz` (GitHub-friendly size),
and optionally builds a portable `.tar.gz` archive.

Pure Python standard library (zero third-party dependencies).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "rba-trace@1"
# Default 0 = 100% lossless (no truncation of any turn, tool input, or tool output).
# Pass --max-tool-output-bytes <N> only if opting into blob truncation manually.
DEFAULT_MAX_TOOL_OUTPUT_BYTES = 0

# Never export credential or secret files even if located near session directories.
FORBIDDEN_FILENAMES = {
    "auth.json",
    ".credentials.json",
    "credentials.json",
    "antigravity-oauth-token",
    "codex.env",
    "claude.env",
    "agy.env",
    ".netrc",
    "id_rsa",
    "id_ed25519",
}
FORBIDDEN_SUFFIXES = (".env", ".pem", ".key", ".p12", ".pfx")

# Secret / credential patterns (applied in order).
SECRET_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-|live-|test-)?[A-Za-z0-9_-]{20,}\b"), "[REDACTED_API_KEY]"),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[REDACTED_HF_TOKEN]"),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"), "[REDACTED_API_KEY]"),
    ("google_oauth", re.compile(r"\bya29\.[0-9A-Za-z._-]{20,}\b"), "[REDACTED_OAUTH_TOKEN]"),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{16,}\b"), "[REDACTED_TOKEN]"),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\b"), "[REDACTED_JWT]"),
    ("bearer_header", re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._~+/=-]{12,}"), r"\1 [REDACTED_TOKEN]"),
    ("basic_header", re.compile(r"(?i)\b(Basic)\s+[A-Za-z0-9+/=]{12,}"), r"\1 [REDACTED_TOKEN]"),
    ("url_creds", re.compile(r"(https?://)([^:@/\s\"']+):([^@/\s\"']+)@"), r"\1[REDACTED]:[REDACTED]@"),
    (
        "json_secret_field",
        re.compile(
            r'(?i)"((?:api|access|refresh|oauth|auth|secret|session|private|client)[_-]?(?:key|token|secret)|'
            r'password|passwd|authorization|cookie|x-api-key)"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"'
        ),
        r'"\1": "[REDACTED]"',
    ),
    (
        "env_secret_assign",
        re.compile(
            r"(?i)\b(OPENAI_API_KEY|ANTHROPIC_API_KEY|ANTHROPIC_AUTH_TOKEN|CLAUDE_CODE_OAUTH_TOKEN|"
            r"GEMINI_API_KEY|GOOGLE_API_KEY|HF_TOKEN|HUGGING_FACE_HUB_TOKEN|WANDB_API_KEY|"
            r"GITHUB_TOKEN|GH_TOKEN|AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN|ACCESS_TOKEN|"
            r"REFRESH_TOKEN|API_KEY|SECRET_KEY|PASSWORD)\s*(=|:)\s*(['\"]?)([^\s'\",;}{]+)\3"
        ),
        r"\1\2\3[REDACTED]\3",
    ),
    (
        "private_ip",
        re.compile(
            r"(?<![\d.])("
            r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
            r"192\.168\.\d{1,3}\.\d{1,3}|"
            r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
            r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
            r")(?![\d.])"
        ),
        "[INTERNAL_IP]",
    ),
    (
        "private_key_block",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
        "[REDACTED_PRIVATE_KEY]",
    ),
]

# Residual leak self-audit patterns (should match ZERO times after sanitization).
RESIDUAL_SECRET_PATTERNS = [
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{24,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"\bya29\.[0-9A-Za-z._-]{20,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
]

# Generic host/cluster user home prefixes for path anonymization.
GENERIC_PATH_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"/home/[A-Za-z0-9._-]+"), "<HOME>"),
    (re.compile(r"/Users/[A-Za-z0-9._-]+"), "<HOME>"),
    (re.compile(r"-home-[A-Za-z0-9._-]+"), "-home-<USER>"),
    (re.compile(r"-Users-[A-Za-z0-9._-]+"), "-Users-<USER>"),
    (re.compile(r"/cpfs\d+/(?:student-workspace/|users?/)?[A-Za-z0-9._-]+"), "<DATA_ROOT>"),
    (re.compile(r"/pfs/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+"), "<DATA_ROOT>"),
    (re.compile(r"/mnt/[A-Za-z0-9._-]+/(?:USERS?/)?[A-Za-z0-9._-]+"), "<DATA_ROOT>"),
    (re.compile(r"/var/tmp/goal/[A-Za-z0-9._-]+"), "<LOCAL_DIR>"),
]


class Sanitizer:
    def __init__(self, exact_replacements: list[tuple[str, str]], extra_terms: list[str] | None = None):
        # Longest first so $WORK/<task> matches before $WORK
        cleaned = [(k, v) for k, v in exact_replacements if k and len(k) >= 3]
        cleaned.sort(key=lambda pair: len(pair[0]), reverse=True)
        self.exact = cleaned
        self.extra_terms = [t for t in (extra_terms or []) if t]
        self.counts: Counter[str] = Counter()

    def sanitize_text(self, text: str) -> str:
        if not text:
            return text
        out = text
        for name, pat, repl in SECRET_PATTERNS:
            out, n = pat.subn(repl, out)
            if n:
                self.counts[f"secret:{name}"] += n
        for src, dst in self.exact:
            if src in out:
                n = out.count(src)
                out = out.replace(src, dst)
                self.counts["path:exact"] += n
        for pat, repl in GENERIC_PATH_PATTERNS:
            out, n = pat.subn(repl, out)
            if n:
                self.counts["path:generic"] += n
        for term in self.extra_terms:
            if term in out:
                n = out.count(term)
                out = out.replace(term, "[REDACTED_TERM]")
                self.counts["term:custom"] += n
        return out

    def sanitize_obj(self, obj: Any, max_str_bytes: int | None = None) -> Any:
        if isinstance(obj, str):
            s = self.sanitize_text(obj)
            if max_str_bytes is not None and max_str_bytes > 0:
                b = s.encode("utf-8", errors="replace")
                if len(b) > max_str_bytes:
                    digest = hashlib.sha256(b).hexdigest()[:12]
                    head_n = max_str_bytes // 2
                    tail_n = max_str_bytes // 4
                    head = b[:head_n].decode("utf-8", errors="ignore")
                    tail = b[-tail_n:].decode("utf-8", errors="ignore")
                    self.counts["truncated_blobs"] += 1
                    return f"{head}\n... [truncated {len(b)} bytes, sha256={digest}] ...\n{tail}"
            return s
        if isinstance(obj, list):
            return [self.sanitize_obj(v, max_str_bytes=max_str_bytes) for v in obj]
        if isinstance(obj, dict):
            res = {}
            for k, v in obj.items():
                kl = str(k).lower()
                if any(tok in kl for tok in ("api_key", "apikey", "access_token", "refresh_token", "oauth_token", "password", "secret_key", "authorization")):
                    if isinstance(v, str) and v:
                        self.counts["secret:json_key"] += 1
                        res[k] = "[REDACTED]"
                        continue
                res[k] = self.sanitize_obj(v, max_str_bytes=max_str_bytes)
            return res
        return obj


def _is_forbidden(path: Path) -> bool:
    name = path.name.lower()
    if name in FORBIDDEN_FILENAMES:
        return True
    return any(name.endswith(suf) for suf in FORBIDDEN_SUFFIXES)


def _discover_work_log(task_dir: Path) -> Path | None:
    for cand in (task_dir / "ws" / "WORK_LOG.md", task_dir / "WORK_LOG.md"):
        if cand.is_file():
            return cand
    return None


def _discover_supervisor(task_dir: Path, work_dir: Path, task_name: str, override: str | None) -> Path | None:
    if override:
        p = Path(override)
        return p if p.is_file() else None
    candidates = [
        task_dir / "SUPERVISOR.md",
        task_dir / "clawo" / "SUPERVISOR.md",
        work_dir / f"{task_name}_formulation" / "SUPERVISOR.md",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _discover_final_check(task_dir: Path, work_dir: Path, task_name: str, override: str | None) -> Path | None:
    if override:
        p = Path(override)
        return p if p.is_file() else None
    direct = task_dir / "ws" / "runs" / "clawo-final" / "latest" / "check.json"
    if direct.is_file():
        return direct
    # Search formulation final/*/check.json first (newest), then ws/runs/**/check.json
    search_roots = [
        work_dir / f"{task_name}_formulation" / "final",
        task_dir / "ws" / "runs" / "clawo-final",
        task_dir / "ws" / "runs",
    ]
    found: list[tuple[int, float, Path]] = []
    for root in search_roots:
        if not root.is_dir():
            continue
        for p in root.rglob("check.json"):
            if not p.is_file():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                is_final = 2 if data.get("final") is True else (1 if data.get("status") == "PASS" else 0)
            except Exception:
                is_final = 0
            found.append((is_final, p.stat().st_mtime, p))
        if found:
            break
    if not found:
        return None
    found.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return found[0][2]


def _discover_judge_manifest(task_dir: Path, work_dir: Path, task_name: str) -> Path | None:
    for cand in (
        task_dir / "clawo" / "judge.sha256",
        work_dir / f"{task_name}_formulation" / "evidence" / "judge.sha256",
        work_dir / f"{task_name}_formulation" / "judge_hashes_launch.txt",
    ):
        if cand.is_file():
            return cand
    return None


def _discover_sessions(task_dir: Path, extra_sessions: list[str]) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()

    def add(engine: str, p: Path) -> None:
        rp = p.resolve()
        if rp in seen or not p.is_file() or _is_forbidden(p):
            return
        seen.add(rp)
        found.append((engine, p))

    home = task_dir / "home"
    # 1. Codex
    for sub in (home / ".codex" / "sessions", home / ".codex" / "archived_sessions"):
        if sub.is_dir():
            for p in sorted(sub.rglob("*.jsonl")):
                add("codex", p)
    # 2. Claude Code
    claude_proj = home / ".claude" / "projects"
    if claude_proj.is_dir():
        for p in sorted(claude_proj.rglob("*.jsonl")):
            add("claude", p)
    # 3. Antigravity (agy) — prefer lossless transcript_full.jsonl over compact transcript.jsonl
    agy_brain = home / ".gemini" / "antigravity-cli" / "brain"
    if agy_brain.is_dir():
        for conv in sorted(agy_brain.iterdir()):
            logs = conv / ".system_generated" / "logs"
            if (logs / "transcript_full.jsonl").is_file():
                add("agy", logs / "transcript_full.jsonl")
            elif (logs / "transcript.jsonl").is_file():
                add("agy", logs / "transcript.jsonl")

    # 4. Explicit --extra-session files or dirs
    for raw in extra_sessions:
        p = Path(raw)
        if p.is_file() and p.suffix == ".jsonl":
            add(_detect_engine_from_jsonl(p), p)
        elif p.is_dir():
            for child in sorted(p.rglob("*.jsonl")):
                if child.name == "transcript.jsonl" and (child.parent / "transcript_full.jsonl").is_file():
                    continue
                add(_detect_engine_from_jsonl(child), child)

    return found


def _detect_engine_from_jsonl(path: Path) -> str:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for _ in range(10):
                line = fh.readline()
                if not line:
                    break
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                t = rec.get("type")
                if t in {"session_meta", "response_item", "event_msg", "turn_context"}:
                    return "codex"
                if "sessionId" in rec or (t in {"user", "assistant", "system", "progress"} and "message" in rec):
                    return "claude"
                if (
                    "stepIndex" in rec
                    or "step_index" in rec
                    or "tool_calls" in rec
                    or t in {"PLANNER_RESPONSE", "USER_INPUT", "SYSTEM_MESSAGE", "GENERIC", "CHECKPOINT"}
                    or rec.get("role") in {"model", "user", "assistant"}
                ):
                    return "agy"
    except Exception:
        pass
    return "unknown"


def _parse_iso_ts(val: Any) -> datetime | None:
    if not val or not isinstance(val, str):
        return None
    s = val.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _parse_and_sanitize_session(
    engine: str,
    src_path: Path,
    dst_gz: Path,
    sanitizer: Sanitizer,
    max_tool_bytes: int,
) -> dict[str, Any]:
    """Stream-read a JSONL session, extract uniform telemetry, and write sanitized gzipped JSONL."""
    lines_total = 0
    lines_parsed = 0
    llm_requests = 0
    input_tokens = 0
    cached_input_tokens = 0
    output_tokens = 0
    reasoning_tokens = 0
    tool_calls: Counter[str] = Counter()
    models: set[str] = set()
    timestamps: list[datetime] = []
    # Track Codex cumulative token_count so we use the final total instead of double-counting
    codex_last_total: dict[str, int] | None = None
    claude_seen_msg_ids: set[str] = set()

    dst_gz.parent.mkdir(parents=True, exist_ok=True)
    with src_path.open("r", encoding="utf-8", errors="replace") as fin, gzip.open(
        dst_gz, "wt", encoding="utf-8", compresslevel=6
    ) as fout:
        for raw_line in fin:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            lines_total += 1
            try:
                rec = json.loads(raw_line)
            except Exception:
                fout.write(sanitizer.sanitize_text(raw_line) + "\n")
                continue
            lines_parsed += 1
            if not isinstance(rec, dict):
                fout.write(json.dumps(sanitizer.sanitize_obj(rec, max_tool_bytes), ensure_ascii=False) + "\n")
                continue

            # Timestamps
            for ts_key in ("timestamp", "created_at", "time", "ts"):
                dt = _parse_iso_ts(rec.get(ts_key))
                if dt:
                    timestamps.append(dt)
                    break

            # --- Engine-specific telemetry extraction ---
            rtype = rec.get("type")
            if engine == "codex" or rtype in {"session_meta", "response_item", "event_msg", "turn_context"}:
                engine = "codex"
                payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}
                if rtype == "turn_context" and payload.get("model"):
                    models.add(str(payload["model"]))
                elif rtype == "session_meta" and payload.get("model"):
                    models.add(str(payload["model"]))
                elif rtype == "response_item":
                    ptype = payload.get("type")
                    if ptype in {"function_call", "custom_tool_call", "local_shell_call"}:
                        tname = str(payload.get("name") or ptype)
                        tool_calls[tname] += 1
                    elif ptype == "message" and payload.get("role") == "assistant":
                        llm_requests += 1
                elif rtype == "event_msg" and payload.get("type") == "token_count":
                    info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
                    tot = info.get("total_token_usage") if isinstance(info.get("total_token_usage"), dict) else None
                    if tot:
                        codex_last_total = {
                            "input": int(tot.get("input_tokens", 0) or 0),
                            "cached": int(tot.get("cached_input_tokens", 0) or 0),
                            "output": int(tot.get("output_tokens", 0) or 0),
                            "reasoning": int(tot.get("reasoning_output_tokens", 0) or 0),
                        }
                        # Also count requests if last_token_usage is present and message items weren't counted
                        if info.get("last_token_usage"):
                            pass

            elif engine == "claude" or (rtype in {"assistant", "user"} and isinstance(rec.get("message"), dict)):
                engine = "claude"
                msg = rec.get("message") if isinstance(rec.get("message"), dict) else {}
                if rtype == "assistant" or msg.get("role") == "assistant":
                    msg_id = str(msg.get("id") or f"line-{lines_total}")
                    if msg.get("model"):
                        models.add(str(msg["model"]))
                    if msg_id not in claude_seen_msg_ids:
                        claude_seen_msg_ids.add(msg_id)
                        llm_requests += 1
                        usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
                        in_tok = int(usage.get("input_tokens", 0) or 0)
                        cr_tok = int(usage.get("cache_read_input_tokens", 0) or 0)
                        cc_tok = int(usage.get("cache_creation_input_tokens", 0) or 0)
                        input_tokens += in_tok + cr_tok + cc_tok
                        cached_input_tokens += cr_tok
                        output_tokens += int(usage.get("output_tokens", 0) or 0)
                    content = msg.get("content")
                    if isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") == "tool_use":
                                tool_calls[str(block.get("name") or "tool")] += 1

            else:
                # Antigravity (agy) transcript_full.jsonl / transcript.jsonl or generic schema
                if rec.get("model"):
                    models.add(str(rec["model"]))
                role = rec.get("role") or rec.get("author")
                if rtype == "PLANNER_RESPONSE" or role in {"model", "assistant"} or rec.get("tool_calls"):
                    llm_requests += 1
                tcs = rec.get("tool_calls")
                if isinstance(tcs, list):
                    for tc in tcs:
                        if isinstance(tc, dict):
                            tname = tc.get("name") or (tc.get("function") or {}).get("name") or "tool"
                            tool_calls[str(tname)] += 1
                usage = rec.get("usage") if isinstance(rec.get("usage"), dict) else {}
                if usage:
                    input_tokens += int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                    cached_input_tokens += int(
                        usage.get("cached_input_tokens")
                        or usage.get("cache_read_tokens")
                        or usage.get("cached_tokens")
                        or 0
                    )
                    output_tokens += int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
                    reasoning_tokens += int(usage.get("reasoning_tokens") or usage.get("thinking_tokens") or 0)
                else:
                    input_tokens += int(rec.get("input_tokens") or rec.get("prompt_tokens") or 0)
                    cached_input_tokens += int(
                        rec.get("cache_read_tokens")
                        or rec.get("cached_input_tokens")
                        or rec.get("cached_tokens")
                        or 0
                    )
                    output_tokens += int(rec.get("output_tokens") or rec.get("completion_tokens") or 0)
                    reasoning_tokens += int(rec.get("reasoning_tokens") or rec.get("thinking_tokens") or 0)

            clean_rec = sanitizer.sanitize_obj(rec, max_str_bytes=max_tool_bytes)
            fout.write(json.dumps(clean_rec, ensure_ascii=False) + "\n")

    if codex_last_total is not None:
        input_tokens = codex_last_total["input"]
        cached_input_tokens = codex_last_total["cached"]
        output_tokens = codex_last_total["output"]
        reasoning_tokens = codex_last_total["reasoning"]

    first_ts = min(timestamps).isoformat() if timestamps else None
    last_ts = max(timestamps).isoformat() if timestamps else None
    elapsed_min = round((max(timestamps) - min(timestamps)).total_seconds() / 60.0, 2) if len(timestamps) >= 2 else None

    return {
        "engine": engine,
        "export_file": f"sessions/{dst_gz.name}",
        "lines_total": lines_total,
        "lines_parsed": lines_parsed,
        "raw_bytes": src_path.stat().st_size,
        "compressed_bytes": dst_gz.stat().st_size,
        "models": sorted(models),
        "llm_requests": llm_requests,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "tool_calls_total": sum(tool_calls.values()),
        "tool_calls_by_name": dict(tool_calls.most_common()),
        "first_timestamp": first_ts,
        "last_timestamp": last_ts,
        "elapsed_minutes": elapsed_min,
    }


def _parse_work_log_rounds(work_log_text: str) -> list[dict[str, Any]]:
    """Extract structured round/check timeline entries from WORK_LOG.md (including failed rounds)."""
    rounds: list[dict[str, Any]] = []
    lines = work_log_text.splitlines()
    h2_indices = [i for i, l in enumerate(lines) if l.startswith("## ")]
    for idx, start in enumerate(h2_indices):
        end = h2_indices[idx + 1] if idx + 1 < len(h2_indices) else len(lines)
        title = lines[start][3:].strip()
        body = "\n".join(lines[start + 1:end])
        title_low = title.lower()
        low = (title + "\n" + body).lower()

        if any(k in title_low for k in ("summary", "wrap-up", "handover", "infrastructure")):
            outcome = "note"
        elif any(k in title_low for k in ("baseline", "round 0", "r00")):
            outcome = "baseline"
        elif any(k in title_low for k in ("incorrect", "error", "oom", "failed", "rejected", "reverted")):
            outcome = "failed_or_reverted"
        elif "pass" in title_low:
            outcome = "pass"
        elif any(k in low for k in ("incorrect", "oom", "reverted", "rejected", "regression", "error in ")):
            outcome = "failed_or_reverted"
        elif "pass" in low:
            outcome = "pass"
        else:
            outcome = "iteration"

        # Best speedup mention in this section (e.g., 4.77x or 4.77×)
        sp_matches = [float(m) for m in re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)[x×]\b", title + " " + body)]
        best_sp = max(sp_matches) if sp_matches else None

        rounds.append({
            "index": len(rounds) + 1,
            "heading": title,
            "outcome": outcome,
            "max_mentioned_speedup": best_sp,
        })
    return rounds


def _extract_final_verdict(check_data: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(check_data, dict):
        return None
    perf = check_data.get("performance") if isinstance(check_data.get("performance"), dict) else {}
    corr = check_data.get("correctness") if isinstance(check_data.get("correctness"), dict) else {}
    mem = perf.get("memory") if isinstance(perf.get("memory"), dict) else (
        check_data.get("memory") if isinstance(check_data.get("memory"), dict) else {}
    )
    return {
        "status": check_data.get("status"),
        "final": check_data.get("final"),
        "speedup": perf.get("speedup") or check_data.get("speedup"),
        "reference_s_per_iter": perf.get("reference_s") or perf.get("ref_s") or perf.get("reference_s_per_iteration"),
        "candidate_s_per_iter": perf.get("candidate_s") or perf.get("cand_s") or perf.get("candidate_s_per_iteration"),
        "measured_tier": corr.get("measured_tier") or corr.get("tier") or check_data.get("measured_tier") or check_data.get("tier"),
        "verdict": corr.get("verdict") or check_data.get("verdict"),
        "evaluator_sha256": check_data.get("evaluator_sha256"),
        "source_digest": check_data.get("source_digest"),
        "peak_memory": mem if mem else None,
    }


def _render_trace_md(trace: dict[str, Any]) -> str:
    fv = trace.get("final_verdict") or {}
    tel = trace.get("telemetry") or {}
    rounds = trace.get("rounds") or []
    artifacts = trace.get("artifacts") or {}
    red = trace.get("redaction_report") or {}

    lines = [
        f"# `{trace['task']}` — ResearchBoost-Agent Optimization Trace",
        "",
        f"*Exported with `goal/export_case_trace.sh` (`schema: {trace['schema']}`). Host paths, private IPs, and API tokens/credentials have been automatically stripped.*",
        "",
        "## Run Summary",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| **Task** | `{trace['task']}` |",
        f"| **Agent engine(s)** | `{', '.join(trace.get('engines') or ['unknown'])}` |",
        f"| **Model(s)** | `{', '.join(trace.get('models') or ['not recorded in session'])}` |",
    ]
    if fv:
        sp = fv.get("speedup")
        sp_str = f"**{sp:.4f}×**" if isinstance(sp, (int, float)) else str(sp)
        lines.append(f"| **Final check verdict** | `{fv.get('status')}` (`final={fv.get('final')}`, tier `{fv.get('measured_tier')}`, speedup {sp_str}) |")
        if fv.get("evaluator_sha256"):
            lines.append(f"| **Frozen `evaluator_sha256`** | `{fv['evaluator_sha256']}` |")
        if fv.get("source_digest"):
            lines.append(f"| **Candidate `source_digest`** | `{fv['source_digest']}` |")
    else:
        lines.append("| **Final check verdict** | *(not found during export)* |")

    lines.extend([
        f"| **Session files exported** | `{tel.get('session_count', 0)}` (`{tel.get('compressed_kb', 0):.1f} KiB` gzipped from `{tel.get('raw_kb', 0):.1f} KiB`) |",
        f"| **LLM requests** | `{tel.get('llm_requests', 0)}` |",
        f"| **Tokens (input / cached / output)** | `{tel.get('input_tokens', 0):,}` / `{tel.get('cached_input_tokens', 0):,}` / `{tel.get('output_tokens', 0):,}` |",
        f"| **Tool calls** | `{tel.get('tool_calls_total', 0)}` |",
    ])
    if tel.get("elapsed_minutes") is not None:
        lines.append(f"| **Session wall span** | `{tel['elapsed_minutes']} min` |")

    lines.extend([
        "",
        "## Included Artifacts",
        "",
    ])
    for key, rel in artifacts.items():
        if isinstance(rel, list):
            for item in rel:
                lines.append(f"- `{key}`: [`{item}`]({item})")
        elif rel:
            lines.append(f"- `{key}`: [`{rel}`]({rel})")

    tool_map = tel.get("tool_calls_by_name") or {}
    if tool_map:
        lines.extend(["", "## Tool Call Breakdown", "", "| Tool | Calls |", "|---|---:|"])
        for tname, cnt in list(tool_map.items())[:25]:
            lines.append(f"| `{tname}` | {cnt} |")

    if rounds:
        failed_n = sum(1 for r in rounds if r["outcome"] == "failed_or_reverted")
        lines.extend([
            "",
            f"## Round Timeline (`WORK_LOG.md`: {len(rounds)} entries, {failed_n} failed/reverted)",
            "",
            "| # | Section | Outcome | Max Speedup Mentioned |",
            "|---:|---|---|---:|",
        ])
        for r in rounds:
            sp = f"{r['max_mentioned_speedup']:.2f}×" if r.get("max_mentioned_speedup") else "—"
            heading = r["heading"].replace("|", "\\|")
            lines.append(f"| {r['index']} | {heading} | `{r['outcome']}` | {sp} |")

    lines.extend([
        "",
        "## Sanitization Audit",
        "",
        f"- **Redactions applied**: `{json.dumps(red.get('counts', {}), ensure_ascii=False)}`",
        f"- **Residual secret self-check**: `{red.get('residual_secret_hits', 0)} hits` (`{'PASS' if red.get('residual_secret_hits', 0) == 0 else 'FAIL'}`)",
        "",
    ])
    return "\n".join(lines)


def _scan_residual_secrets(bundle_dir: Path) -> list[str]:
    hits: list[str] = []
    for p in sorted(bundle_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix == ".gz":
            text = gzip.open(p, "rt", encoding="utf-8", errors="replace").read()
        else:
            text = p.read_text(encoding="utf-8", errors="replace")
        for pat in RESIDUAL_SECRET_PATTERNS:
            for m in pat.finditer(text):
                hits.append(f"{p.relative_to(bundle_dir).as_posix()}: matched {pat.pattern}")
    return hits


def export_bundle(
    task_dir: Path,
    work_dir: Path,
    task_name: str,
    out_dir: Path,
    tarball_path: Path | None,
    supervisor_override: str | None = None,
    check_override: str | None = None,
    extra_sessions: list[str] | None = None,
    redact_terms: list[str] | None = None,
    max_tool_bytes: int = DEFAULT_MAX_TOOL_OUTPUT_BYTES,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    exact_repl = [
        (str(task_dir.resolve()), "<TASK_DIR>"),
        (str(task_dir), "<TASK_DIR>"),
        (str(work_dir.resolve()), "<WORK_DIR>"),
        (str(work_dir), "<WORK_DIR>"),
        (str(Path.home()), "<HOME>"),
    ]
    for env_var, token in (("ASSETS", "<ASSETS_DIR>"), ("LOCAL", "<LOCAL_DIR>")):
        val = os.environ.get(env_var)
        if val:
            exact_repl.append((val, token))
    sanitizer = Sanitizer(exact_repl, extra_terms=redact_terms)

    artifacts: dict[str, Any] = {}

    # 1. WORK_LOG.md
    work_log_src = _discover_work_log(task_dir)
    rounds: list[dict[str, Any]] = []
    if work_log_src:
        clean_wl = sanitizer.sanitize_text(work_log_src.read_text(encoding="utf-8", errors="replace"))
        (out_dir / "WORK_LOG.md").write_text(clean_wl, encoding="utf-8")
        artifacts["work_log"] = "WORK_LOG.md"
        rounds = _parse_work_log_rounds(clean_wl)

    # 2. SUPERVISOR.md
    sup_src = _discover_supervisor(task_dir, work_dir, task_name, supervisor_override)
    if sup_src:
        clean_sup = sanitizer.sanitize_text(sup_src.read_text(encoding="utf-8", errors="replace"))
        (out_dir / "SUPERVISOR.md").write_text(clean_sup, encoding="utf-8")
        artifacts["supervisor"] = "SUPERVISOR.md"

    # 3. final check.json
    check_src = _discover_final_check(task_dir, work_dir, task_name, check_override)
    check_data: dict[str, Any] | None = None
    if check_src:
        raw_check = json.loads(check_src.read_text(encoding="utf-8"))
        check_data = sanitizer.sanitize_obj(raw_check)
        (out_dir / "final_check.json").write_text(
            json.dumps(check_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        artifacts["final_check"] = "final_check.json"

    # 4. judge.sha256 & FINAL.json (optional integrity proofs)
    judge_src = _discover_judge_manifest(task_dir, work_dir, task_name)
    if judge_src:
        clean_j = sanitizer.sanitize_text(judge_src.read_text(encoding="utf-8", errors="replace"))
        (out_dir / "judge.sha256").write_text(clean_j, encoding="utf-8")
        artifacts["judge_manifest"] = "judge.sha256"

    final_json_src = task_dir / "ws" / "FINAL.json"
    if final_json_src.is_file():
        clean_fj = sanitizer.sanitize_obj(json.loads(final_json_src.read_text(encoding="utf-8")))
        (out_dir / "FINAL.json").write_text(json.dumps(clean_fj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        artifacts["final_pointer"] = "FINAL.json"

    # 5. Session JSONL files
    session_sources = _discover_sessions(task_dir, extra_sessions or [])
    sessions_meta: list[dict[str, Any]] = []
    agg_tools: Counter[str] = Counter()
    agg_models: set[str] = set()
    agg_engines: list[str] = []
    agg_first: list[datetime] = []
    agg_last: list[datetime] = []

    for idx, (engine, spath) in enumerate(session_sources, start=1):
        out_gz = out_dir / "sessions" / f"{idx:02d}-{engine}.sanitized.jsonl.gz"
        meta = _parse_and_sanitize_session(engine, spath, out_gz, sanitizer, max_tool_bytes)
        sessions_meta.append(meta)
        if meta["engine"] not in agg_engines:
            agg_engines.append(meta["engine"])
        agg_models.update(meta["models"])
        agg_tools.update(meta["tool_calls_by_name"])
        if meta["first_timestamp"]:
            dt = _parse_iso_ts(meta["first_timestamp"])
            if dt:
                agg_first.append(dt)
        if meta["last_timestamp"]:
            dt = _parse_iso_ts(meta["last_timestamp"])
            if dt:
                agg_last.append(dt)

    if sessions_meta:
        artifacts["sessions"] = [s["export_file"] for s in sessions_meta]

    elapsed_total = (
        round((max(agg_last) - min(agg_first)).total_seconds() / 60.0, 2)
        if agg_first and agg_last and max(agg_last) >= min(agg_first)
        else None
    )
    raw_bytes_total = sum(s["raw_bytes"] for s in sessions_meta)
    comp_bytes_total = sum(s["compressed_bytes"] for s in sessions_meta)

    telemetry = {
        "session_count": len(sessions_meta),
        "llm_requests": sum(s["llm_requests"] for s in sessions_meta),
        "input_tokens": sum(s["input_tokens"] for s in sessions_meta),
        "cached_input_tokens": sum(s["cached_input_tokens"] for s in sessions_meta),
        "output_tokens": sum(s["output_tokens"] for s in sessions_meta),
        "reasoning_tokens": sum(s["reasoning_tokens"] for s in sessions_meta),
        "tool_calls_total": sum(agg_tools.values()),
        "tool_calls_by_name": dict(agg_tools.most_common()),
        "first_timestamp": min(agg_first).isoformat() if agg_first else None,
        "last_timestamp": max(agg_last).isoformat() if agg_last else None,
        "elapsed_minutes": elapsed_total,
        "raw_kb": round(raw_bytes_total / 1024.0, 2),
        "compressed_kb": round(comp_bytes_total / 1024.0, 2),
    }

    trace_doc = {
        "schema": SCHEMA_VERSION,
        "task": task_name,
        "exported_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engines": agg_engines,
        "models": sorted(agg_models),
        "final_verdict": _extract_final_verdict(check_data),
        "telemetry": telemetry,
        "rounds": rounds,
        "sessions": sessions_meta,
        "artifacts": artifacts,
        "redaction_report": {
            "counts": dict(sorted(sanitizer.counts.items())),
            "residual_secret_hits": 0,
        },
    }

    # Write trace.json & TRACE.md, then run residual secret self-audit on ENTIRE bundle
    (out_dir / "trace.json").write_text(json.dumps(trace_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "TRACE.md").write_text(_render_trace_md(trace_doc), encoding="utf-8")

    residual_hits = _scan_residual_secrets(out_dir)
    if residual_hits:
        trace_doc["redaction_report"]["residual_secret_hits"] = len(residual_hits)
        trace_doc["redaction_report"]["residual_secret_details"] = residual_hits
        (out_dir / "trace.json").write_text(json.dumps(trace_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (out_dir / "TRACE.md").write_text(_render_trace_md(trace_doc), encoding="utf-8")
        raise RuntimeError(f"Sanitization self-check FAILED ({len(residual_hits)} residual secret hits): {residual_hits[:3]}")

    if tarball_path:
        tarball_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tarball_path, "w:gz") as tf:
            for item in sorted(out_dir.rglob("*")):
                if item.is_file():
                    arcname = Path(f"{task_name}-rba-trace") / item.relative_to(out_dir)
                    tf.add(item, arcname=arcname.as_posix(), recursive=False)

    return trace_doc


def main() -> int:
    ap = argparse.ArgumentParser(description="Export sanitized RBA case trace bundle")
    ap.add_argument("task", help="Task name under $WORK or full path to task directory")
    ap.add_argument("--work", default=os.environ.get("WORK"), help="Base $WORK directory (default: $WORK env)")
    ap.add_argument("--out", help="Output bundle directory (default: <task_dir>/rba-trace)")
    ap.add_argument("--tarball", help="Optional .tar.gz archive path (default: <out>.tar.gz; pass 'none' to skip)")
    ap.add_argument("--supervisor", help="Explicit path to SUPERVISOR.md")
    ap.add_argument("--check", help="Explicit path to final check.json")
    ap.add_argument("--extra-session", action="append", default=[], help="Extra session .jsonl file or directory (repeatable)")
    ap.add_argument("--redact-term", action="append", default=[], help="Extra literal string to redact (repeatable)")
    ap.add_argument("--max-tool-output-bytes", type=int, default=DEFAULT_MAX_TOOL_OUTPUT_BYTES,
                    help="Optional max bytes per string inside sanitized session JSONL (default: 0 = lossless, no truncation)")
    args = ap.parse_args()

    raw_task = Path(args.task)
    if raw_task.is_dir() and (raw_task / "ws").is_dir():
        task_dir = raw_task.resolve()
        work_dir = task_dir.parent
        task_name = task_dir.name
    else:
        if not args.work:
            ap.error("Provide a full task directory path or set WORK / --work")
        work_dir = Path(args.work).resolve()
        task_name = args.task
        task_dir = work_dir / task_name

    if not task_dir.is_dir():
        print(f"error: task directory not found: {task_dir}", file=sys.stderr)
        return 1

    out_dir = Path(args.out).resolve() if args.out else (task_dir / "rba-trace")
    if args.tarball == "none":
        tarball_path = None
    elif args.tarball:
        tarball_path = Path(args.tarball).resolve()
    else:
        tarball_path = out_dir.parent / f"{task_name}-rba-trace.tar.gz"

    trace = export_bundle(
        task_dir=task_dir,
        work_dir=work_dir,
        task_name=task_name,
        out_dir=out_dir,
        tarball_path=tarball_path,
        supervisor_override=args.supervisor,
        check_override=args.check,
        extra_sessions=args.extra_session,
        redact_terms=args.redact_term,
        max_tool_bytes=args.max_tool_output_bytes,
    )

    print(f"Exported sanitized RBA trace bundle -> {out_dir}")
    if tarball_path:
        size_kb = tarball_path.stat().st_size / 1024.0
        print(f"Tarball archive -> {tarball_path} ({size_kb:.1f} KiB)")
    print(f"  WORK_LOG.md : {'yes' if trace['artifacts'].get('work_log') else 'missing'}")
    print(f"  SUPERVISOR  : {'yes' if trace['artifacts'].get('supervisor') else 'missing'}")
    print(f"  final_check : {'yes' if trace['artifacts'].get('final_check') else 'missing'}")
    print(f"  sessions    : {trace['telemetry']['session_count']} file(s), "
          f"{trace['telemetry']['llm_requests']} LLM reqs, {trace['telemetry']['tool_calls_total']} tool calls")
    print(f"  redactions  : {trace['redaction_report']['counts']} (residual secrets: 0)")
    for s in trace.get("sessions", []):
        if s.get("compressed_bytes", 0) > 95 * 1024 * 1024:
            print(
                f"  WARNING: {s['export_file']} is {s['compressed_bytes'] / (1024 * 1024):.1f} MiB "
                "(near GitHub's 100 MiB file limit; consider uploading as a GitHub Release asset or Git LFS).",
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
