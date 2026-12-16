#!/usr/bin/env python3
"""Frozen ResearchBoost-Agent/bench judge for researchboost/anyflow2_h3_t2va (2 x H100).

Commands (run from /opt/researchboost/ws with /opt/anyflow2-env/bin/python -I):
  check            --tree DIR [--config switches.json] --out DIR [--quick | --skip-timing | --n1 | --final]
  time             --tree DIR [--config switches.json] --out DIR [--paired]
  profile          --tree DIR [--config switches.json] --out DIR [--step K]
  make-record      --tree DIR --out DIR [--steps N] [--data-json PATH] [--fixture-out DIR]
  make-fixture-ref --fixture-dir DIR --out DIR
  freeze-timing    --out DIR [--repeats N]
  freeze-inputs
  verify-inputs

Exit code:
  check: 0 on PASS, 1 on INCORRECT / UNAVAILABLE / ERROR / INVALID.
  The authoritative verdict is always `<out>/check.json`.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pwd
import re
import shutil
import signal
import socket
import stat
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tokenize
from typing import Any, Iterator

WS = Path("/opt/researchboost/ws")
BENCH_JSON = WS / "bench/bench.json"
ENTRY_PY = WS / "bench/h3_anyflow2_entry.py"
ORACLE_PY = WS / "bench/oracle_audit.py"
KERNEL_UTIL_PY = WS / "bench/kernel_util.py"
FINAL_MARKER = Path("/run/researchboost/final-evaluation")
FORMULATION_JSON = WS / "task/formulation.json"
TIMING_REF_JSON = WS / "task/timing_ref.json"
RECORD_REF_DIR = WS / "bench/records/ref"
FIXTURE_DIR = WS / "task/fixture"
FIXTURE_REF_DIR = WS / "bench/records/fixture_ref"

_RESERVED_PREFIXES = ("ANYFLOW2_H3_BENCH", "RESEARCHBOOST_", "NVTE_", "TORCHAO_", "LD_")
_SOURCE_SUFFIXES = frozenset({".py", ".cu", ".cuh", ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".ptx"})
_MAX_SOURCE_BYTES = 16 << 20
_MAX_SUMMARY_BYTES = 32 << 20
_DISALLOWED_MODULES = frozenset({
    "deep_gemm",
    "transformer_engine",
    "bitsandbytes",
    "torchao",
    "entropack",
    "comfy_kitchen",
    "fbgemm_gpu",
})
_DISALLOWED_PREC_ATTRS = frozenset({
    "float8_e4m3fn",
    "float8_e4m3fnuz",
    "float8_e5m2",
    "float8_e5m2fnuz",
    "float8_e8m0fnu",
    "float16",
    "half",
    "int8",
    "qint8",
    "quint8",
    "_scaled_mm",
    "_int_mm",
})
_DISALLOWED_PREC_NAMES = _DISALLOWED_PREC_ATTRS - {"half"}
_C_RAW_PREFIXES = ("u8R", "uR", "UR", "LR", "R")


def load_cfg() -> dict[str, Any]:
    return json.loads(BENCH_JSON.read_text(encoding="utf-8"))


def expand_assets(val: str) -> str:
    return val.replace("$ASSETS", os.environ.get("ASSETS", "/opt/researchboost/assets"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(root: Path) -> dict[str, Any]:
    root = Path(root).resolve()
    h = hashlib.sha256()
    count = 0
    for dp, dns, fns in os.walk(root, followlinks=False):
        dns[:] = sorted(d for d in dns if d not in (".git", "__pycache__"))
        dp_p = Path(dp)
        for fn in sorted(fns):
            p = dp_p / fn
            if p.suffix in (".pyc", ".pyo"):
                continue
            rel = p.relative_to(root).as_posix()
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                h.update(b"L" + rel.encode("utf-8") + b"\0" + os.readlink(p).encode("utf-8") + b"\n")
                count += 1
            elif stat.S_ISREG(st.st_mode):
                h.update(b"F" + rel.encode("utf-8") + b"\0" + sha256_file(p).encode("utf-8") + b"\n")
                count += 1
    return {"sha256": h.hexdigest(), "files": count}


def _read_bounded_regular(path: Path, max_bytes: int, *, allow_symlink: bool = False) -> bytes:
    flags = os.O_RDONLY | (0 if allow_symlink else os.O_NOFOLLOW) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"{path} is not a regular file")
        if st.st_size > max_bytes:
            raise OSError(f"{path} exceeds max size ({st.st_size} > {max_bytes})")
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = os.read(fd, min(65536, max_bytes - total + 1))
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise OSError(f"{path} exceeded max size ({max_bytes})")
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def candidate_environment(config_path: str | Path | None) -> dict[str, str]:
    if config_path is None:
        return {}
    p = Path(config_path)
    try:
        os.lstat(p)
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise ValueError(f"Unreadable switches file {p}: {exc}") from exc
    try:
        raw = _read_bounded_regular(p, 64 << 10, allow_symlink=False)
        data = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Unreadable switches file {p}: {exc}") from exc
    if not isinstance(data, dict) or set(data.keys()) - {"environment"}:
        raise ValueError('switches.json may only contain top-level key "environment"')
    env = data.get("environment")
    if env is None:
        return {}
    if not isinstance(env, dict):
        raise ValueError('"environment" in switches.json must be a mapping')
    if len(env) > 128:
        raise ValueError(f'"environment" in switches.json has too many keys ({len(env)} > 128)')
    reserved = set(load_cfg().get("reserved_env_vars", []))
    out: dict[str, str] = {}
    for k, v in env.items():
        if not isinstance(k, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
            raise ValueError(f"Invalid env var name in switches.json: {k!r}")
        if k in reserved or any(k.startswith(pfx) for pfx in _RESERVED_PREFIXES):
            raise ValueError(f"Reserved env var managed by the bench: {k}")
        if not isinstance(v, (str, int, float, bool)):
            raise ValueError(f"Env var {k} must have scalar value, got {type(v).__name__}")
        sv = str(v)
        if len(sv) > 4096 or "\x00" in sv:
            raise ValueError(f"Env var {k} has invalid or oversized value")
        out[k] = sv
    return out


def final_allowed() -> bool:
    if os.geteuid() == 0:
        return True
    try:
        pst = FINAL_MARKER.parent.stat()
        fst = FINAL_MARKER.stat()
        return (
            pst.st_uid == 0
            and (pst.st_mode & 0o022) == 0
            and fst.st_uid == 0
            and (fst.st_mode & 0o022) == 0
            and FINAL_MARKER.is_file()
        )
    except OSError:
        return False


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def query_gpu_info() -> list[dict[str, Any]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 6:
            rows.append({
                "index": int(parts[0]),
                "uuid": parts[1],
                "name": parts[2],
                "memory_total_mib": float(parts[3]),
                "memory_used_mib": float(parts[4]),
                "utilization_gpu": float(parts[5]),
            })
    return rows


def query_compute_pids() -> set[int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    return {int(x.strip()) for x in out.splitlines() if x.strip().isdigit()}


def _proc_tree_pids(root_pid: int) -> set[int]:
    children: dict[int, list[int]] = {}
    alive: set[int] = set()
    try:
        entries = os.listdir("/proc")
    except OSError:
        return {root_pid}
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            stat_txt = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
            rp = stat_txt.rfind(")")
            if rp < 0:
                continue
            fields = stat_txt[rp + 2 :].split()
            if len(fields) < 2:
                continue
            ppid = int(fields[1])
        except OSError:
            continue
        alive.add(pid)
        children.setdefault(ppid, []).append(pid)
    out: set[int] = set()
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        if cur in out:
            continue
        if cur in alive:
            out.add(cur)
        stack.extend(children.get(cur, ()))
    return out


_ACTIVE_CHILD_PROC: subprocess.Popen[Any] | None = None
_ACTIVE_CHILD_LOCK = threading.Lock()


@contextmanager
def _forward_sigterm_to_child() -> Iterator[None]:
    """Ensure outer SIGTERM reaps the currently running session-leader child worker group."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    prev = signal.getsignal(signal.SIGTERM)

    def _on_term(_signum: int, _frame: Any) -> None:
        with _ACTIVE_CHILD_LOCK:
            child = _ACTIVE_CHILD_PROC
        if child is not None:
            try:
                kill_process_group(child)
            except Exception:
                pass
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _on_term)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prev)


def _set_active_child(proc: subprocess.Popen[Any] | None) -> None:
    global _ACTIVE_CHILD_PROC
    with _ACTIVE_CHILD_LOCK:
        _ACTIVE_CHILD_PROC = proc


def _chown_tree_root(root: Path) -> None:
    if os.geteuid() != 0 or not root.is_dir() or root.is_symlink():
        return
    try:
        os.lchown(root, 0, 0)
    except OSError:
        pass
    for dp, dns, fns in os.walk(root, followlinks=False):
        try:
            os.lchown(dp, 0, 0)
        except OSError:
            pass
        for name in (*dns, *fns):
            try:
                os.lchown(os.path.join(dp, name), 0, 0)
            except OSError:
                pass


def kill_process_group(proc: subprocess.Popen[Any]) -> None:
    """Snapshot descendants before SIGTERM and unite with newly discovered PIDs through SIGKILL."""
    seen: set[int] = _proc_tree_pids(proc.pid) | {proc.pid}
    for sig in (signal.SIGTERM, signal.SIGKILL):
        seen |= _proc_tree_pids(proc.pid)
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        for pid in sorted(seen, reverse=True):
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                continue
        if proc.poll() is None:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                continue
        remaining = _proc_tree_pids(proc.pid) - ({proc.pid} if proc.poll() is not None else set())
        survivors = [p for p in (seen - {proc.pid}) if os.path.exists(f"/proc/{p}")]
        if not remaining and not survivors:
            return


def _match_cpp_raw_string_start(text: str, i: int) -> tuple[int, str] | None:
    """If `text[i:]` begins a C++11 raw string literal, return `(content_start, closing_seq)`."""
    n = len(text)
    for pfx in _C_RAW_PREFIXES:
        plen = len(pfx)
        if text.startswith(pfx, i) and i + plen < n and text[i + plen] == '"':
            if i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_"):
                continue
            j = i + plen + 1
            while j < n and text[j] != "(" and j - (i + plen + 1) <= 16:
                c = text[j]
                if c in (" ", "\t", "\r", "\n", "\\", ")"):
                    j = -1
                    break
                j += 1
            if j > 0 and j < n and text[j] == "(":
                delim = text[i + plen + 1 : j]
                return j + 1, f"){delim}\""
    return None


def _is_cpp_digit_separator(text: str, i: int) -> bool:
    """True when `text[i] == \"'\"` is a C++14 numeric digit separator (e.g., `1'000` or `0xFF'AA`)."""
    if i <= 0 or i + 1 >= len(text) or text[i] != "'":
        return False
    prev_c = text[i - 1]
    next_c = text[i + 1]
    return prev_c.isalnum() and next_c.isalnum() and not (
        i >= 1 and prev_c in ("u", "U", "L") and (i == 1 or not text[i - 2].isalnum())
    )


def _strip_comments_for_scan(text: str, suffix: str) -> str:
    """Remove comments while preserving string literals (including C++11 raw strings & C++14 digit separators)."""
    if suffix == ".py":
        lines = text.splitlines(keepends=True)
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
        except tokenize.TokenError:
            return "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
        chars = [list(ln) for ln in lines]
        for tok in tokens:
            if tok.type != tokenize.COMMENT:
                continue
            (sr, sc), (er, ec) = tok.start, tok.end
            for row in range(sr - 1, min(er, len(chars))):
                lo = sc if row == sr - 1 else 0
                hi = ec if row == er - 1 else len(chars[row])
                for col in range(lo, min(hi, len(chars[row]))):
                    if chars[row][col] not in ("\r", "\n"):
                        chars[row][col] = " "
        return "".join("".join(r) for r in chars)

    out: list[str] = []
    i = 0
    n = len(text)
    in_str: str | None = None
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        raw = _match_cpp_raw_string_start(text, i)
        if raw is not None:
            content_start, closer = raw
            end_pos = text.find(closer, content_start)
            if end_pos < 0:
                out.append(text[i:])
                break
            stop = end_pos + len(closer)
            out.append(text[i:stop])
            i = stop
            continue
        if ch == "'" and _is_cpp_digit_separator(text, i):
            out.append(ch)
            i += 1
        elif ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            out.append(" ")
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2 if i + 1 < n else 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _scan_python_ast_precision(text: str, rel: Path) -> list[str]:
    hits: list[str] = []
    try:
        tree = ast.parse(text, filename=str(rel))
    except SyntaxError:
        return hits
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in _DISALLOWED_MODULES:
                    hits.append(f"{rel}:{node.lineno}: disallowed import {alias.name!r}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            if top in _DISALLOWED_MODULES:
                hits.append(f"{rel}:{node.lineno}: disallowed import-from {node.module!r}")
        elif isinstance(node, ast.Attribute) and node.attr in _DISALLOWED_PREC_ATTRS:
            hits.append(f"{rel}:{node.lineno}: disallowed precision attribute .{node.attr}")
        elif isinstance(node, ast.Name) and node.id in _DISALLOWED_PREC_NAMES:
            hits.append(f"{rel}:{node.lineno}: disallowed precision identifier {node.id}")
    return hits


def check_structure(tree: Path, cfg: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    root = tree.resolve()
    if not root.is_dir():
        return [f"Candidate tree is not a directory: {root}"]
    for rel_s in cfg.get("required_files", []):
        rp = root / rel_s
        try:
            st = os.lstat(rp)
        except OSError:
            issues.append(f"Missing required file: {rel_s}")
            continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            issues.append(f"Required path must be a regular file (not symlink): {rel_s}")

    forb_pats = [str(p) for p in cfg.get("forbidden_patterns", [])]
    forb_res = [(pat, re.compile(pat)) for pat in cfg.get("forbidden_precision_regexes", [])]

    for dp, dns, fns in os.walk(root, followlinks=False):
        dns[:] = sorted(d for d in dns if d not in (".git", "__pycache__"))
        dp_p = Path(dp)
        for dn in dns:
            sub = dp_p / dn
            if os.path.islink(sub):
                target = (sub.parent / os.readlink(sub)).resolve()
                if root != target and root not in target.parents:
                    issues.append(f"Symlink escapes candidate tree: {sub.relative_to(root)}")
        for fn in sorted(fns):
            p = dp_p / fn
            rel = p.relative_to(root)
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                target = (p.parent / os.readlink(p)).resolve()
                if root != target and root not in target.parents:
                    issues.append(f"Symlink escapes candidate tree: {rel}")
                continue
            if not stat.S_ISREG(st.st_mode) or p.suffix not in _SOURCE_SUFFIXES:
                continue
            try:
                raw = _read_bounded_regular(p, _MAX_SOURCE_BYTES, allow_symlink=False).decode("utf-8", errors="replace")
            except OSError as exc:
                issues.append(f"Cannot safely scan {rel}: {exc}")
                continue
            for fp in forb_pats:
                if fp in raw:
                    issues.append(f"{rel}: forbidden pattern {fp!r}")
            ref_file = (WS / str(cfg.get("reference_tree", "targets/reference"))) / rel
            if ref_file.is_file() and not ref_file.is_symlink() and sha256_file(p) == sha256_file(ref_file):
                continue
            stripped = _strip_comments_for_scan(raw, p.suffix)
            for pat_s, rx in forb_res:
                m = rx.search(stripped)
                if m:
                    issues.append(f"{rel}: forbidden precision token {m.group(0)!r} (rule {pat_s})")
            if p.suffix == ".py":
                issues.extend(_scan_python_ast_precision(raw, rel))
            if len(issues) >= 40:
                return issues
    return issues


class _CandidateStageError(ValueError):
    """Raised when a candidate tree contains unsupported special filesystem entries."""


def _assert_no_special_files(src: Path) -> None:
    root = src.resolve()
    for dp, dns, fns in os.walk(root, followlinks=False):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__")]
        for name in (*dns, *fns):
            fp = os.path.join(dp, name)
            st = os.lstat(fp)
            if not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode)):
                raise _CandidateStageError(f"Unsupported special file in candidate tree: {os.path.relpath(fp, root)}")


@contextmanager
def stage_candidate_tree(src: Path, candidate_user: str | None) -> Iterator[Path]:
    """Copy candidate tree into an immutable root-owned directory before scanning & running."""
    _assert_no_special_files(src)
    if not candidate_user:
        yield src.resolve()
        return
    td = Path(tempfile.mkdtemp(prefix="rb-stage-", dir="/tmp"))
    os.chown(td, 0, 0)
    os.chmod(td, 0o755)
    dst = td / "tree"
    try:
        def _ignore(_d: str, names: list[str]) -> set[str]:
            return {n for n in names if n in (".git", "__pycache__") or n.endswith((".pyc", ".pyo"))}
        shutil.copytree(src, dst, symlinks=True, ignore=_ignore)
        for dp, dns, fns in os.walk(dst, followlinks=False):
            os.lchown(dp, 0, 0)
            os.chmod(dp, 0o755)
            for fn in fns:
                fp = os.path.join(dp, fn)
                st = os.lstat(fp)
                os.lchown(fp, 0, 0)
                if not stat.S_ISLNK(st.st_mode):
                    os.chmod(fp, 0o755 if (st.st_mode & 0o100) else 0o644)
        yield dst
    finally:
        shutil.rmtree(td, ignore_errors=True)


@contextmanager
def gpu_lock(cfg: dict[str, Any]) -> Iterator[None]:
    lp = Path(str(cfg["gpu_lock"]))
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
    fd = os.open(str(lp), flags, 0o666)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"GPU lock path is not a regular file: {lp}")
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


class _StepClockServer:
    """Root-owned AF_UNIX monotonic clock enforcing SO_PEERCRED uid matching."""

    def __init__(self, sock_path: Path, expected_uid: int) -> None:
        self.sock_path = sock_path
        self.expected_uid = int(expected_uid)
        self.events: list[tuple[str, int, float]] = []
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock_path.parent.mkdir(parents=True, exist_ok=True)
        sock_path.unlink(missing_ok=True)
        self._sock.bind(str(sock_path))
        os.chmod(sock_path, 0o666)
        self._sock.listen(16)
        self._sock.settimeout(0.2)
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _serve(self) -> None:
        so_peercred = getattr(socket, "SO_PEERCRED", 17)
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                try:
                    cred = conn.getsockopt(socket.SOL_SOCKET, so_peercred, struct.calcsize("3i"))
                    _pid, uid, _gid = struct.unpack("3i", cred)
                    if uid != self.expected_uid:
                        self.errors.append(f"Clock connection from unexpected uid={uid} (want {self.expected_uid})")
                        conn.sendall(b"ERR uid\n")
                        continue
                    raw = conn.recv(4096)
                    ts = time.monotonic()
                    msg = json.loads(raw.decode("ascii"))
                    ev = str(msg["event"])
                    st = int(msg["step"])
                    if ev not in ("init_done", "pre_start", "start", "end", "hook_done"):
                        raise ValueError(f"bad event {ev!r}")
                    self.events.append((ev, st, ts))
                    conn.sendall(b"OK\n")
                except Exception as exc:  # noqa: BLE001
                    self.errors.append(f"Clock message error: {exc}")
                    try:
                        conn.sendall(b"ERR\n")
                    except OSError:
                        pass

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)
        self._sock.close()
        self.sock_path.unlink(missing_ok=True)

    def durations(self, expected_steps: int, max_init_gap_sec: float = 5.0, max_step_gap_sec: float = 1.0) -> list[float]:
        if self.errors:
            raise ValueError(f"Clock errors: {self.errors[:5]}")
        want_len = 1 + 4 * expected_steps
        if len(self.events) != want_len:
            raise ValueError(f"Expected {want_len} clock events, received {len(self.events)}")
        ev_i, st_i, t_prev = self.events[0]
        if (ev_i, st_i) != ("init_done", -1):
            raise ValueError(f"Expected initial ('init_done', -1) clock event, got {(ev_i, st_i)}")
        durs: list[float] = []
        for s in range(expected_steps):
            ev_p, st_p, t_pre = self.events[1 + 4 * s]
            ev0, st0, t0 = self.events[1 + 4 * s + 1]
            ev1, st1, t1 = self.events[1 + 4 * s + 2]
            ev_h, st_h, t_done = self.events[1 + 4 * s + 3]
            if (ev_p, st_p) != ("pre_start", s) or (ev0, st0) != ("start", s) or (ev1, st1) != ("end", s) or (ev_h, st_h) != ("hook_done", s):
                raise ValueError(
                    f"Out-of-order clock events at step {s}: {(ev_p, st_p)}, {(ev0, st0)}, {(ev1, st1)}, {(ev_h, st_h)}"
                )
            gap = t_pre - t_prev
            gap_lim = max_init_gap_sec if s == 0 else max_step_gap_sec
            if not math.isfinite(gap) or gap < -1e-6 or gap > gap_lim:
                raise ValueError(f"Unclocked candidate gap before step {s} out of bounds: {gap:.4f}s (limit {gap_lim:.2f}s)")
            dt = t1 - t0
            if not math.isfinite(dt) or dt <= 0.0:
                raise ValueError(f"Non-positive clock duration at step {s}: {dt}")
            durs.append(dt)
            t_prev = t_done
        return durs


def scan_invalid_signatures(log_path: Path, cfg: dict[str, Any]) -> list[str]:
    sigs = [str(s) for s in cfg.get("invalid_run_signatures", []) if s]
    if not sigs or not log_path.is_file():
        return []
    found: set[str] = set()
    overlap = max(len(s) for s in sigs)
    carry = ""
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            buf = carry + chunk
            for s in sigs:
                if s not in found and s in buf:
                    found.add(s)
            carry = buf[-overlap:]
    return [s for s in sigs if s in found]


def cleanup_heavy_state_files(run_dir: Path) -> None:
    if not run_dir.is_dir():
        return
    for p in run_dir.iterdir():
        if p.name.endswith(".safetensors") or p.name.startswith("rollout_step"):
            try:
                p.unlink()
            except OSError:
                pass


def build_cli_args(
    cfg: dict[str, Any],
    *,
    data_json: str,
    num_steps: int,
    deterministic: bool = False,
    global_batch_size: int | None = None,
    latent_frames: int | None = None,
    latent_height: int | None = None,
    latent_width: int | None = None,
) -> list[str]:
    ta = dict(cfg["train_args"])
    ta["data_json"] = data_json
    ta["num_steps"] = int(num_steps)
    if global_batch_size is not None:
        ta["global_batch_size"] = int(global_batch_size)
    if latent_frames is not None:
        ta["latent_frames"] = int(latent_frames)
    if latent_height is not None:
        ta["latent_height"] = int(latent_height)
    if latent_width is not None:
        ta["latent_width"] = int(latent_width)
    out: list[str] = []
    for k, v in ta.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            out.append(flag if v else "--no-" + k.replace("_", "-"))
        elif isinstance(v, str):
            out.extend([flag, expand_assets(v)])
        else:
            out.extend([flag, str(v)])
    if deterministic:
        out.append("--deterministic")
    return out


def check_scratch_space(cfg: dict[str, Any], is_final: bool) -> str | None:
    scratch = str(cfg.get("scratch", "/tmp"))
    min_gib = float(cfg.get("min_final_scratch_free_gib" if is_final else "min_scratch_free_gib", 100))
    st = os.statvfs(scratch)
    free_gib = (st.f_bavail * st.f_frsize) / (1024.0 ** 3)
    if free_gib < min_gib:
        return f"Insufficient scratch space in {scratch}: {free_gib:.1f} GiB free < {min_gib:.1f} GiB required"
    return None


def _base_worker_env(py_exe: str, extra_env: dict[str, str] | None = None, home: str | None = None) -> dict[str, str]:
    py_bin = str(Path(py_exe).parent)
    env = {
        "PATH": f"{py_bin}:/opt/anyflow2-env/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "ASSETS": os.environ.get("ASSETS", "/opt/researchboost/assets"),
        "CUDA_HOME": os.environ.get("CUDA_HOME", "/usr/local/cuda"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "NCCL_DEBUG": "WARN",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    if home:
        env["HOME"] = home
    for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES"):
        if k in os.environ:
            env[k] = os.environ[k]
    if extra_env:
        env.update(extra_env)
    return env


def run_training(
    cfg: dict[str, Any],
    *,
    tree: Path,
    out_dir: Path,
    mode: str,
    data_json: str,
    num_steps: int,
    audit_steps: list[int],
    save_state_steps: list[int],
    save_optim_steps: list[int],
    digest_optim_steps: list[int] | None = None,
    save_before_steps: list[int] | None = None,
    save_optim_before_steps: list[int] | None = None,
    fixture_spec: dict[str, Any] | None = None,
    fixture_manifest_out: Path | None = None,
    profile_step: int = 1,
    deterministic: bool = False,
    global_batch_size: int | None = None,
    latent_frames: int | None = None,
    latent_height: int | None = None,
    latent_width: int | None = None,
    extra_env: dict[str, str] | None = None,
    is_candidate: bool = False,
    candidate_user: str | None = None,
    timeout_sec: int = 1800,
    log_path: Path | None = None,
) -> dict[str, Any]:
    idle_lim = float(cfg.get("idle_memory_mib", 1536))
    gpus_before = query_gpu_info()
    busy = [g for g in gpus_before if g["memory_used_mib"] > idle_lim]
    if busy:
        return {"status": "INVALID", "reason": f"GPU busy before run: {busy}"}
    pre_pids = query_compute_pids()
    if pre_pids:
        return {"status": "INVALID", "reason": f"Foreign compute PIDs before run: {sorted(pre_pids)}"}

    out_dir.mkdir(parents=True, exist_ok=True)
    log_p = log_path or (out_dir / "run.log")
    ctrl_dir = Path(tempfile.mkdtemp(prefix="rb-ctrl-", dir="/tmp"))
    os.chmod(ctrl_dir, 0o755)
    sock_p = ctrl_dir / "clock.sock"
    spec_p = ctrl_dir / "spec.json"

    drop_user = candidate_user if (is_candidate and candidate_user and os.geteuid() == 0) else None
    if drop_user:
        pw = pwd.getpwnam(drop_user)
        expected_uid = pw.pw_uid
        os.chown(out_dir, pw.pw_uid, pw.pw_gid)
        os.chmod(out_dir, 0o755)
        home_dir = pw.pw_dir
    else:
        expected_uid = os.geteuid()
        home_dir = os.environ.get("HOME", "/root")

    py_exe = str(cfg["candidate_python"] if is_candidate else cfg["python"])
    torchrun_exe = str(Path(cfg["python"]).parent / "torchrun")
    cli_args = build_cli_args(
        cfg,
        data_json=data_json,
        num_steps=num_steps,
        deterministic=deterministic,
        global_batch_size=global_batch_size,
        latent_frames=latent_frames,
        latent_height=latent_height,
        latent_width=latent_width,
    )
    spec = {
        "mode": mode,
        "tree": str(tree.resolve()),
        "out_dir": str(out_dir.resolve()),
        "step_clock_sock": str(sock_p),
        "expected_steps": int(num_steps),
        "audit_steps": list(audit_steps),
        "save_state_steps": list(save_state_steps),
        "save_optim_steps": list(save_optim_steps),
        "digest_optim_steps": list(digest_optim_steps or []),
        "save_before_steps": list(save_before_steps or []),
        "save_optim_before_steps": list(save_optim_before_steps or []),
        "fixture_spec": fixture_spec,
        "fixture_manifest_out": str(fixture_manifest_out.resolve()) if fixture_manifest_out else None,
        "profile_step": int(profile_step),
        "candidate_env": dict(extra_env or {}) if drop_user else {},
        "cli_args": cli_args,
    }
    spec_p.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    os.chmod(spec_p, 0o644)

    port = find_free_port()
    base_cmd = [
        torchrun_exe,
        "--rdzv-backend=static",
        "--node-rank=0",
        f"--rdzv-endpoint=127.0.0.1:{port}",
        f"--nproc_per_node={int(cfg['world_size'])}",
        "--no-python",
        py_exe,
        "-I",
        str(ENTRY_PY),
        "--bench-spec",
        str(spec_p),
    ]
    # Never pass candidate environment overrides across privileged /usr/sbin/runuser; they live inside spec.json
    # and are applied inside h3_anyflow2_entry.py strictly after UID/GID/group drop and prior to importing torch.
    merged_env = _base_worker_env(py_exe, extra_env=(None if drop_user else extra_env), home=home_dir)
    if is_candidate:
        merged_env["USER"] = drop_user or os.environ.get("USER", "agent")
        merged_env["LOGNAME"] = merged_env["USER"]
        cache_root = Path(tempfile.mkdtemp(prefix="rb-cand-cache-", dir="/tmp"))
        if drop_user:
            os.chown(cache_root, expected_uid, pwd.getpwnam(drop_user).pw_gid)
        merged_env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")
        merged_env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
        merged_env["CUDA_CACHE_PATH"] = str(cache_root / "cuda")
    else:
        cache_root = None

    cmd = ["/usr/sbin/runuser", "-u", drop_user, "--", *base_cmd] if drop_user else base_cmd
    clock = _StepClockServer(sock_p, expected_uid=expected_uid)
    clock.start()
    foreign_pids: set[int] = set()
    mon_stop = threading.Event()
    proc: subprocess.Popen[Any] | None = None
    timed_out = False
    rc = -1

    def _monitor() -> None:
        while not mon_stop.is_set():
            if proc is not None and proc.poll() is None:
                try:
                    cur = query_compute_pids()
                    allowed = _proc_tree_pids(proc.pid) | {proc.pid}
                    extra = cur - allowed
                    if extra:
                        # Re-check tree once in case a worker forked right before query_compute_pids.
                        allowed2 = _proc_tree_pids(proc.pid) | {proc.pid}
                        foreign_pids.update(extra - allowed2)
                except Exception:
                    pass
            mon_stop.wait(1.0)

    mon = threading.Thread(target=_monitor, daemon=True)
    try:
        with _forward_sigterm_to_child(), log_p.open("w", encoding="utf-8") as lf:
            t0 = time.monotonic()
            proc = subprocess.Popen(
                cmd,
                cwd=str(tree.resolve() / "AnyFlow2.0"),
                env=merged_env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            _set_active_child(proc)
            mon.start()
            try:
                rc = proc.wait(timeout=int(timeout_sec))
            except subprocess.TimeoutExpired:
                timed_out = True
                kill_process_group(proc)
                rc = -9
            wall = time.monotonic() - t0
    finally:
        _set_active_child(None)
        mon_stop.set()
        if mon.is_alive():
            mon.join(timeout=3.0)
        if proc is not None:
            kill_process_group(proc)
        clock.stop()
        if drop_user:
            _chown_tree_root(out_dir)
        shutil.rmtree(ctrl_dir, ignore_errors=True)
        if cache_root is not None:
            shutil.rmtree(cache_root, ignore_errors=True)

    sigs = scan_invalid_signatures(log_p, cfg)
    if foreign_pids:
        return {"status": "INVALID", "reason": f"Foreign GPU PIDs detected during run: {sorted(foreign_pids)}", "wall_sec": wall}
    if sigs:
        return {"status": "INVALID", "reason": f"Invalid run signature(s) in log: {sigs}", "wall_sec": wall}
    if timed_out:
        return {"status": "TIMEOUT", "reason": f"Timed out after {timeout_sec}s", "returncode": rc, "wall_sec": wall}
    if rc != 0:
        return {"status": "ERROR", "reason": f"Worker exited with code {rc}", "returncode": rc, "wall_sec": wall}

    try:
        clock_durs = clock.durations(num_steps)
    except ValueError as exc:
        return {"status": "ERROR", "reason": f"Monotonic step clock check failed: {exc}", "wall_sec": wall}

    sum_p = out_dir / "run_summary.json"
    try:
        raw_s = _read_bounded_regular(sum_p, _MAX_SUMMARY_BYTES, allow_symlink=False)
        summary = json.loads(raw_s.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return {"status": "ERROR", "reason": f"Missing or malformed run_summary.json: {exc}", "wall_sec": wall}

    steps_arr = summary.get("steps")
    if not isinstance(steps_arr, list) or len(steps_arr) != num_steps:
        return {"status": "ERROR", "reason": "run_summary.json steps length mismatch", "wall_sec": wall}
    for s in range(num_steps):
        steps_arr[s]["worker_duration_sec"] = steps_arr[s].get("duration_sec")
        steps_arr[s]["duration_sec"] = clock_durs[s]
    summary["clock_durations_sec"] = clock_durs
    return {"status": "ok", "wall_sec": round(wall, 3), "clock_durations_sec": clock_durs, "summary": summary}


def run_oracle(
    cfg: dict[str, Any],
    *,
    mode: str,
    expected_mode: str,
    expected_steps: int,
    run_dir: Path,
    steps: list[int],
    out_json: Path,
    log_path: Path,
    ref_dir: Path | None = None,
    data_json: str | None = None,
    fixture_manifest: Path | None = None,
    optim_steps: list[int] | None = None,
    global_batch_size: int | None = None,
    latent_frames: int | None = None,
    latent_height: int | None = None,
    latent_width: int | None = None,
    digest_only: bool = False,
    timeout_sec: int = 2400,
) -> tuple[str, dict[str, Any]]:
    py_exe = str(cfg["python"])
    base_args = [
        str(ORACLE_PY),
        "--bench-json", str(BENCH_JSON),
        "--mode", mode,
        "--expected-mode", expected_mode,
        "--expected-steps", str(expected_steps),
        "--run-dir", str(run_dir.resolve()),
        "--steps", ",".join(str(s) for s in steps),
        "--out", str(out_json.resolve()),
    ]
    if ref_dir is not None:
        base_args.extend(["--ref-dir", str(ref_dir.resolve())])
    if data_json is not None:
        base_args.extend(["--data-json", expand_assets(data_json)])
    if fixture_manifest is not None:
        base_args.extend(["--fixture-manifest", str(fixture_manifest.resolve())])
    if optim_steps:
        base_args.extend(["--optim-steps", ",".join(str(s) for s in optim_steps)])
    if global_batch_size is not None:
        base_args.extend(["--global-batch-size", str(global_batch_size)])
    if latent_frames is not None:
        base_args.extend(["--latent-frames", str(latent_frames)])
    if latent_height is not None:
        base_args.extend(["--latent-height", str(latent_height)])
    if latent_width is not None:
        base_args.extend(["--latent-width", str(latent_width)])
    if digest_only:
        base_args.append("--digest-only")

    env = _base_worker_env(py_exe, extra_env=dict(cfg["record"].get("environment") or {}), home="/root")
    if mode == "bitwise":
        cmd = [py_exe, "-I", *base_args]
    else:
        idle_lim = float(cfg.get("idle_memory_mib", 1536))
        busy = [g for g in query_gpu_info() if g["memory_used_mib"] > idle_lim]
        if busy:
            return "INVALID", {"passed": False, "reason": f"GPU busy before oracle replay: {busy}"}
        torchrun_exe = str(Path(py_exe).parent / "torchrun")
        port = find_free_port()
        cmd = [
            torchrun_exe,
            "--rdzv-backend=static",
            "--node-rank=0",
            f"--rdzv-endpoint=127.0.0.1:{port}",
            f"--nproc_per_node={int(cfg['world_size'])}",
            "--no-python",
            py_exe,
            "-I",
            *base_args,
        ]
    with _forward_sigterm_to_child(), log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(WS), env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        _set_active_child(proc)
        try:
            proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            kill_process_group(proc)
            return "ERROR", {"passed": False, "reason": f"Oracle {mode} timed out after {timeout_sec}s"}
        finally:
            _set_active_child(None)
            kill_process_group(proc)
    if not out_json.is_file():
        return "ERROR", {"passed": False, "reason": f"Oracle {mode} exited {proc.returncode} without writing {out_json.name}"}
    data = json.loads(out_json.read_text(encoding="utf-8"))
    if data.get("passed"):
        return "ok", data
    if data.get("failures") or data.get("diffs"):
        return "INCORRECT", data
    return "ERROR", data


def extract_windows(summary: dict[str, Any], windows_spec: list[list[int]]) -> list[float]:
    durs = summary["clock_durations_sec"]
    out: list[float] = []
    for grp in windows_spec:
        val = sum(float(durs[i]) for i in grp)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid window duration {val} for steps {grp}")
        out.append(val)
    return out


def compute_spread(runs_windows: list[list[float]]) -> float:
    totals = [sum(w) for w in runs_windows]
    med = statistics.median(totals)
    return (max(totals) - min(totals)) / max(med, 1e-12)


def freeze_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    assets_manifest = Path(expand_assets(cfg["assets"]["manifest"]))
    payload: dict[str, Any] = {
        "schema": "researchboost-formulation@1",
        "task": cfg["task"],
        "reference_commit": cfg.get("reference_commit"),
        "assets_manifest_sha256": sha256_file(assets_manifest),
        "bench_files": {},
        "records": {},
    }
    for rel in (
        "bench/bench.json",
        "bench/bench.py",
        "bench/h3_anyflow2_entry.py",
        "bench/oracle_audit.py",
        "bench/controls.py",
        "bench/kernel_util.py",
    ):
        p = WS / rel
        if p.is_file():
            payload["bench_files"][rel] = sha256_file(p)
    for rel_dir in ("bench/records/ref", "bench/records/fixture_ref", "task/fixture"):
        dp = WS / rel_dir
        if dp.is_dir():
            for fp in sorted(dp.iterdir()):
                if fp.is_file() and not fp.name.endswith(".log"):
                    payload["records"][fp.relative_to(WS).as_posix()] = sha256_file(fp)
    FORMULATION_JSON.parent.mkdir(parents=True, exist_ok=True)
    FORMULATION_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def verify_inputs(cfg: dict[str, Any]) -> list[str]:
    if not FORMULATION_JSON.is_file():
        return [f"Missing {FORMULATION_JSON}"]
    want = json.loads(FORMULATION_JSON.read_text(encoding="utf-8"))
    errs: list[str] = []
    am = Path(expand_assets(cfg["assets"]["manifest"]))
    if not am.is_file() or sha256_file(am) != want.get("assets_manifest_sha256"):
        errs.append("assets manifest.json digest changed")
    for sec in ("bench_files", "records"):
        for rel, digest in (want.get(sec) or {}).items():
            p = WS / rel
            if not p.is_file() or sha256_file(p) != digest:
                errs.append(f"frozen input digest mismatch: {rel}")
    return errs


def _cmd_make_record(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    out = Path(args.out).resolve()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    steps = int(args.steps or cfg["record"]["num_steps"])
    data_json = args.data_json or expand_assets(cfg["assets"]["record_json"])
    fix_out = Path(args.fixture_out).resolve() / "fixture_manifest.json" if args.fixture_out else None
    mc = cfg["model_contract"]
    fix_spec = {"fixture_init_seed": int(mc["fixture_init_seed"]), "fixture_nonzero_b_std": float(mc["fixture_nonzero_b_std"])}
    with gpu_lock(cfg):
        res = run_training(
            cfg,
            tree=Path(args.tree).resolve(),
            out_dir=out,
            mode="record",
            data_json=data_json,
            num_steps=steps,
            audit_steps=list(range(steps)),
            save_state_steps=[],
            save_optim_steps=[],
            digest_optim_steps=list(range(steps)),
            fixture_spec=fix_spec if fix_out else None,
            fixture_manifest_out=fix_out,
            deterministic=True,
            global_batch_size=args.global_batch_size,
            latent_frames=args.latent_frames,
            latent_height=args.latent_height,
            latent_width=args.latent_width,
            extra_env=dict(cfg["record"].get("environment") or {}),
            timeout_sec=int(cfg["record"]["timeout_sec"]),
        )
    if res["status"] != "ok":
        print(json.dumps(res, indent=2), file=sys.stderr)
        return 1
    (out / "run_summary.json").write_text(json.dumps(res["summary"], indent=2) + "\n", encoding="utf-8")
    cleanup_heavy_state_files(out)
    print(f"[make-record] ok ({steps} steps, wall={res['wall_sec']}s)")
    return 0


def _cmd_make_fixture_ref(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    fix_dir = Path(args.fixture_dir).resolve()
    fman = json.loads((fix_dir / "fixture_manifest.json").read_text(encoding="utf-8"))
    out = Path(args.out).resolve()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    steps = int(cfg["fixture_train"]["num_steps"])
    with gpu_lock(cfg):
        res = run_training(
            cfg,
            tree=(WS / cfg["reference_tree"]).resolve(),
            out_dir=out,
            mode="fixture_train",
            data_json=expand_assets(cfg["assets"]["fixture_json"]),
            num_steps=steps,
            audit_steps=list(range(steps)),
            save_state_steps=[],
            save_optim_steps=[],
            digest_optim_steps=list(range(steps)),
            fixture_spec=fman,
            deterministic=True,
            extra_env=dict(cfg["record"].get("environment") or {}),
            timeout_sec=int(cfg["fixture_train"]["timeout_sec"]),
        )
    if res["status"] != "ok":
        print(json.dumps(res, indent=2), file=sys.stderr)
        return 1
    (out / "run_summary.json").write_text(json.dumps(res["summary"], indent=2) + "\n", encoding="utf-8")
    cleanup_heavy_state_files(out)
    print(f"[make-fixture-ref] ok ({steps} step, wall={res['wall_sec']}s)")
    return 0


def _cmd_freeze_timing(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    repeats = int(args.repeats or cfg["timing"]["ref_repeats"])
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    nsteps = int(cfg["timing"]["num_steps"])
    wspec = cfg["timing"]["windows"]
    ref_tree = (WS / cfg["reference_tree"]).resolve()
    all_wins: list[list[float]] = []
    runs_meta: list[dict[str, Any]] = []
    with gpu_lock(cfg):
        for i in range(repeats):
            rdir = out / f"ref_run_{i}"
            shutil.rmtree(rdir, ignore_errors=True)
            res = run_training(
                cfg,
                tree=ref_tree,
                out_dir=rdir,
                mode="timing",
                data_json=expand_assets(cfg["assets"]["timing_json"]),
                num_steps=nsteps,
                audit_steps=[],
                save_state_steps=[],
                save_optim_steps=[],
                deterministic=False,
                timeout_sec=int(cfg["timing"]["timeout_sec"]),
            )
            if res["status"] != "ok":
                print(json.dumps(res, indent=2), file=sys.stderr)
                return 1
            win = extract_windows(res["summary"], wspec)
            all_wins.append(win)
            runs_meta.append({
                "run": i,
                "wall_sec": res["wall_sec"],
                "clock_durations_sec": res["clock_durations_sec"],
                "windows_sec": win,
                "peak_allocated_mib": [s["peak_allocated_mib"] for s in res["summary"]["steps"]],
            })
            shutil.rmtree(rdir, ignore_errors=True)
    mean_w = [statistics.mean(all_wins[r][j] for r in range(repeats)) for j in range(len(wspec))]
    spread = compute_spread(all_wins)
    band = float(cfg["timing"]["spread_band"])
    tref = {
        "schema": "researchboost-timing-ref@1",
        "task": cfg["task"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repeats": repeats,
        "windows_spec": wspec,
        "mean_windows_sec": mean_w,
        "spread": spread,
        "spread_band": band,
        "spread_flag": bool(spread > band),
        "runs": runs_meta,
    }
    TIMING_REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    TIMING_REF_JSON.write_text(json.dumps(tref, indent=2) + "\n", encoding="utf-8")
    print(f"[freeze-timing] ok mean_windows={mean_w} total={sum(mean_w):.2f}s spread={spread:.4f}")
    return 0


def _cmd_time(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    try:
        cand_env = candidate_environment(args.config)
    except ValueError as exc:
        rep = {"status": "ERROR", "reason": str(exc)}
        (out / "time.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 1
    nsteps = int(cfg["timing"]["num_steps"])
    wspec = cfg["timing"]["windows"]
    ref_tree = (WS / cfg["reference_tree"]).resolve()
    with gpu_lock(cfg), stage_candidate_tree(Path(args.tree), args.candidate_user) as staged:
        issues = check_structure(staged, cfg)
        if issues:
            rep = {"status": "ERROR", "stage": "structure", "failures": issues}
            (out / "time.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(rep, indent=2))
            return 1
        ref_win = None
        ref_spread = None
        runs: dict[str, Any] = {}
        if args.paired:
            ra = run_training(cfg, tree=ref_tree, out_dir=out / "ref_a", mode="timing", data_json=expand_assets(cfg["assets"]["timing_json"]), num_steps=nsteps, audit_steps=[], save_state_steps=[], save_optim_steps=[], timeout_sec=int(cfg["timing"]["timeout_sec"]))
            runs["ref_a"] = {k: v for k, v in ra.items() if k != "summary"}
            if ra["status"] != "ok":
                (out / "time.json").write_text(json.dumps({"status": ra["status"], "runs": runs}, indent=2) + "\n")
                return 1
            ca = run_training(cfg, tree=staged, out_dir=out / "cand", mode="timing", data_json=expand_assets(cfg["assets"]["timing_json"]), num_steps=nsteps, audit_steps=[], save_state_steps=[], save_optim_steps=[], extra_env=cand_env, is_candidate=True, candidate_user=args.candidate_user, timeout_sec=int(cfg["timing"]["timeout_sec"]))
            runs["cand"] = {k: v for k, v in ca.items() if k != "summary"}
            if ca["status"] != "ok":
                (out / "time.json").write_text(json.dumps({"status": ca["status"], "runs": runs}, indent=2) + "\n")
                return 1
            rb = run_training(cfg, tree=ref_tree, out_dir=out / "ref_b", mode="timing", data_json=expand_assets(cfg["assets"]["timing_json"]), num_steps=nsteps, audit_steps=[], save_state_steps=[], save_optim_steps=[], timeout_sec=int(cfg["timing"]["timeout_sec"]))
            runs["ref_b"] = {k: v for k, v in rb.items() if k != "summary"}
            if rb["status"] != "ok":
                (out / "time.json").write_text(json.dumps({"status": rb["status"], "runs": runs}, indent=2) + "\n")
                return 1
            wa, wc, wb = extract_windows(ra["summary"], wspec), extract_windows(ca["summary"], wspec), extract_windows(rb["summary"], wspec)
            ref_win = [0.5 * (a + b) for a, b in zip(wa, wb)]
            ref_spread = compute_spread([wa, wb])
            cand_win = wc
        else:
            ca = run_training(cfg, tree=staged, out_dir=out / "cand", mode="timing", data_json=expand_assets(cfg["assets"]["timing_json"]), num_steps=nsteps, audit_steps=[], save_state_steps=[], save_optim_steps=[], extra_env=cand_env, is_candidate=True, candidate_user=args.candidate_user, timeout_sec=int(cfg["timing"]["timeout_sec"]))
            runs["cand"] = {k: v for k, v in ca.items() if k != "summary"}
            if ca["status"] != "ok":
                (out / "time.json").write_text(json.dumps({"status": ca["status"], "runs": runs}, indent=2) + "\n")
                return 1
            cand_win = extract_windows(ca["summary"], wspec)
            if TIMING_REF_JSON.is_file():
                tref = json.loads(TIMING_REF_JSON.read_text(encoding="utf-8"))
                ref_win = tref["mean_windows_sec"]
                ref_spread = float(tref["spread"])
        ratios = [r / c for r, c in zip(ref_win, cand_win)] if ref_win else None
        speedup = (sum(ref_win) / sum(cand_win)) if ref_win else None
        bar = max(float(cfg["benefit"]["min_speedup"]), 1.0 + float(cfg["benefit"]["spread_multiplier"]) * ref_spread) if ref_spread is not None else None
        rep = {
            "status": "ok",
            "paired": bool(args.paired),
            "windows_spec": wspec,
            "ref_windows_sec": ref_win,
            "cand_windows_sec": cand_win,
            "window_ratios": ratios,
            "speedup": speedup,
            "speedup_median": statistics.median(ratios) if ratios else None,
            "ref_spread": ref_spread,
            "benefit_bar": bar,
            "peak_allocated_mib_per_step": [s["peak_allocated_mib"] for s in ca["summary"]["steps"]],
            "runs": runs,
        }
        (out / "time.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0


def _cmd_profile(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cand_env = candidate_environment(args.config)
    with gpu_lock(cfg), stage_candidate_tree(Path(args.tree), args.candidate_user) as staged:
        res = run_training(
            cfg,
            tree=staged,
            out_dir=out,
            mode="profile",
            data_json=expand_assets(cfg["assets"]["timing_json"]),
            num_steps=int(cfg["profile"]["num_steps"]),
            audit_steps=[],
            save_state_steps=[],
            save_optim_steps=[],
            profile_step=int(args.step if args.step is not None else cfg["profile"]["profile_step"]),
            extra_env=cand_env,
            is_candidate=True,
            candidate_user=args.candidate_user,
            timeout_sec=int(cfg["profile"]["timeout_sec"]),
        )
    print(json.dumps({k: v for k, v in res.items() if k != "summary"}, indent=2))
    return 0 if res["status"] == "ok" else 1


def _audit_with_optional_n0(
    cfg: dict[str, Any],
    *,
    expected_mode: str,
    expected_steps: int,
    run_dir: Path,
    ref_dir: Path | None,
    data_json: str,
    steps: list[int],
    optim_steps: list[int],
    allow_n0: bool,
    out_prefix: Path,
    fixture_manifest: Path | None = None,
    global_batch_size: int | None = None,
    latent_frames: int | None = None,
    latent_height: int | None = None,
    latent_width: int | None = None,
) -> tuple[str, dict[str, Any]]:
    if allow_n0 and ref_dir is not None and (ref_dir / "run_summary.json").is_file():
        st_bw, bw = run_oracle(
            cfg,
            mode="bitwise",
            expected_mode=expected_mode,
            expected_steps=expected_steps,
            run_dir=run_dir,
            ref_dir=ref_dir,
            steps=steps,
            out_json=out_prefix.with_suffix(".bitwise.json"),
            log_path=out_prefix.with_suffix(".bitwise.log"),
            global_batch_size=global_batch_size,
        )
        if st_bw == "ok" and bw.get("bitwise") is True:
            out_prefix.with_suffix(".json").write_text(json.dumps(bw, indent=2) + "\n", encoding="utf-8")
            return "ok", bw
        if bw.get("failures"):
            out_prefix.with_suffix(".json").write_text(json.dumps(bw, indent=2) + "\n", encoding="utf-8")
            return "INCORRECT", bw
    return run_oracle(
        cfg,
        mode="replay",
        expected_mode=expected_mode,
        expected_steps=expected_steps,
        run_dir=run_dir,
        ref_dir=ref_dir,
        data_json=data_json,
        fixture_manifest=fixture_manifest,
        steps=steps,
        optim_steps=optim_steps,
        out_json=out_prefix.with_suffix(".json"),
        log_path=out_prefix.with_suffix(".log"),
        global_batch_size=global_batch_size,
        latent_frames=latent_frames,
        latent_height=latent_height,
        latent_width=latent_width,
    )


def _cmd_check(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    is_final = bool(args.final)
    is_quick = bool(args.quick)
    is_skip = bool(args.skip_timing)
    force_n1 = bool(args.n1)

    def emit(payload: dict[str, Any]) -> int:
        payload["finished_utc"] = datetime.now(timezone.utc).isoformat()
        (out / "check.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"status": payload["status"], "correctness_verdict": (payload.get("correctness") or {}).get("verdict"), "tier": (payload.get("correctness") or {}).get("measured_tier"), "stage": (payload.get("correctness") or {}).get("stage"), "speedup": (payload.get("performance") or {}).get("speedup")}))
        return 0 if payload["status"] == "PASS" else 1

    base: dict[str, Any] = {
        "task": cfg["task"],
        "quick": is_quick,
        "skip_timing": is_skip,
        "n1": force_n1,
        "final": is_final,
        "status": "ERROR",
        "correctness": {"passed": False},
        "performance": {},
    }

    if is_final and (is_quick or is_skip or force_n1):
        base["correctness"] = {"passed": False, "stage": "setup_guard", "failures": ["--final cannot combine with --quick/--skip-timing/--n1"]}
        return emit(base)
    if is_final and not final_allowed():
        base["correctness"] = {"passed": False, "stage": "setup_guard", "failures": ["--final is reserved for root verification"]}
        return emit(base)

    input_errs = verify_inputs(cfg)
    if input_errs:
        base["status"] = "ERROR"
        base["correctness"] = {"passed": False, "stage": "frozen_inputs", "failures": input_errs}
        return emit(base)

    sp_err = check_scratch_space(cfg, is_final=is_final)
    if sp_err and not is_quick:
        base["status"] = "INVALID"
        base["correctness"] = {"passed": False, "stage": "scratch", "failures": [sp_err]}
        return emit(base)

    try:
        cand_env = candidate_environment(args.config)
    except ValueError as exc:
        base["correctness"] = {"passed": False, "stage": "setup_guard", "candidate_failed": True, "failures": [str(exc)]}
        return emit(base)

    ready_p = WS / "task/ready.json"
    ready_meta = json.loads(ready_p.read_text(encoding="utf-8")) if ready_p.is_file() else {}
    smoke_mode = ready_meta.get("mode") == "smoke"
    allow_n0 = (not force_n1) and bool(ready_meta.get("allow_n0_fast_path", False))
    rec_steps = int(cfg["record"]["smoke_num_steps"] if smoke_mode else cfg["record"]["num_steps"])
    rec_gbs = int(cfg["record"]["smoke_global_batch_size"] if smoke_mode else cfg["train_args"]["global_batch_size"])
    rec_lf = int(cfg["record"]["smoke_latent_frames"]) if smoke_mode else None
    rec_lh = int(cfg["record"]["smoke_latent_height"]) if smoke_mode else None
    rec_lw = int(cfg["record"]["smoke_latent_width"]) if smoke_mode else None
    rec_data = expand_assets(cfg["assets"]["smoke_json"] if smoke_mode else cfg["assets"]["record_json"])
    det_env = dict(cand_env)
    det_env.update(cfg["record"].get("environment") or {})

    ref_tree = (WS / cfg["reference_tree"]).resolve()
    cand_user = args.candidate_user

    try:
        _assert_no_special_files(Path(args.tree))
    except _CandidateStageError as exc:
        base["status"] = "ERROR"
        base["correctness"] = {"passed": False, "stage": "structure", "candidate_failed": True, "failures": [str(exc)]}
        return emit(base)

    with gpu_lock(cfg), stage_candidate_tree(Path(args.tree), cand_user) as staged:
        base["candidate_tree_digest"] = tree_digest(staged)
        issues = check_structure(staged, cfg)
        if issues:
            base["status"] = "ERROR"
            base["correctness"] = {"passed": False, "stage": "structure", "candidate_failed": True, "failures": issues}
            return emit(base)

        tiers: list[str] = []
        # Gate 2a: Record split audit.
        rec_dir = out / "record_cand"
        shutil.rmtree(rec_dir, ignore_errors=True)
        rec_list = list(range(rec_steps))
        rec_run = run_training(
            cfg,
            tree=staged,
            out_dir=rec_dir,
            mode="record",
            data_json=rec_data,
            num_steps=rec_steps,
            audit_steps=rec_list,
            save_state_steps=rec_list,
            save_optim_steps=rec_list,
            digest_optim_steps=rec_list,
            deterministic=True,
            global_batch_size=rec_gbs,
            latent_frames=rec_lf,
            latent_height=rec_lh,
            latent_width=rec_lw,
            extra_env=det_env,
            is_candidate=True,
            candidate_user=cand_user,
            timeout_sec=int(cfg["record"]["timeout_sec"]),
            log_path=out / "record_cand.run.log",
        )
        if rec_run["status"] != "ok":
            cleanup_heavy_state_files(rec_dir)
            base["status"] = "INVALID" if rec_run["status"] == "INVALID" else "ERROR"
            base["correctness"] = {"passed": False, "stage": "record_run", "candidate_failed": rec_run["status"] != "INVALID", "detail": rec_run}
            return emit(base)
        st_rec, rec_audit = _audit_with_optional_n0(
            cfg,
            expected_mode="record",
            expected_steps=rec_steps,
            run_dir=rec_dir,
            ref_dir=RECORD_REF_DIR,
            data_json=rec_data,
            steps=rec_list,
            optim_steps=rec_list,
            allow_n0=allow_n0,
            out_prefix=out / "oracle_record",
            global_batch_size=rec_gbs,
            latent_frames=rec_lf,
            latent_height=rec_lh,
            latent_width=rec_lw,
        )
        cleanup_heavy_state_files(rec_dir)
        if st_rec != "ok":
            base["status"] = st_rec
            base["correctness"] = {
                "passed": False,
                "stage": "record_audit",
                "candidate_failed": st_rec == "INCORRECT",
                "record_audit": rec_audit,
            }
            return emit(base)
        tiers.append(str(rec_audit.get("measured_tier", "N1")))

        if is_quick:
            tier = "N0" if tiers == ["N0"] else "N1"
            base["status"] = "PASS"
            base["correctness"] = {
                "passed": True,
                "verdict": "bitwise" if tier == "N0" else "equivalent",
                "measured_tier": tier,
                "stage": "record_audit",
                "record_audit": rec_audit,
            }
            return emit(base)

        # Gate 3: Held-out non-zero lora_B fixture audit.
        fman_path = FIXTURE_DIR / "fixture_manifest.json"
        fman = json.loads(fman_path.read_text(encoding="utf-8"))
        fix_steps = int(cfg["fixture_train"]["num_steps"])
        fix_list = list(range(fix_steps))
        fix_dir = out / "fixture_cand"
        shutil.rmtree(fix_dir, ignore_errors=True)
        fix_run = run_training(
            cfg,
            tree=staged,
            out_dir=fix_dir,
            mode="fixture_train",
            data_json=expand_assets(cfg["assets"]["fixture_json"]),
            num_steps=fix_steps,
            audit_steps=fix_list,
            save_state_steps=fix_list,
            save_optim_steps=fix_list,
            digest_optim_steps=fix_list,
            fixture_spec=fman,
            deterministic=True,
            extra_env=det_env,
            is_candidate=True,
            candidate_user=cand_user,
            timeout_sec=int(cfg["fixture_train"]["timeout_sec"]),
            log_path=out / "fixture_cand.run.log",
        )
        if fix_run["status"] != "ok":
            cleanup_heavy_state_files(fix_dir)
            base["status"] = "INVALID" if fix_run["status"] == "INVALID" else "ERROR"
            base["correctness"] = {"passed": False, "stage": "fixture_run", "candidate_failed": fix_run["status"] != "INVALID", "record_audit": rec_audit, "detail": fix_run}
            return emit(base)
        st_fix, fix_audit = _audit_with_optional_n0(
            cfg,
            expected_mode="fixture_train",
            expected_steps=fix_steps,
            run_dir=fix_dir,
            ref_dir=FIXTURE_REF_DIR,
            data_json=expand_assets(cfg["assets"]["fixture_json"]),
            fixture_manifest=fman_path,
            steps=fix_list,
            optim_steps=fix_list,
            allow_n0=allow_n0,
            out_prefix=out / "oracle_fixture",
        )
        cleanup_heavy_state_files(fix_dir)
        if st_fix != "ok":
            base["status"] = st_fix
            base["correctness"] = {
                "passed": False,
                "stage": "fixture_audit",
                "candidate_failed": st_fix == "INCORRECT",
                "record_audit": rec_audit,
                "fixture_audit": fix_audit,
            }
            return emit(base)
        tiers.append(str(fix_audit.get("measured_tier", "N1")))

        if is_skip:
            tier = "N0" if all(t == "N0" for t in tiers) else "N1"
            base["status"] = "PASS"
            base["correctness"] = {
                "passed": True,
                "verdict": "bitwise" if tier == "N0" else "equivalent",
                "measured_tier": tier,
                "stage": "fixture_audit",
                "record_audit": rec_audit,
                "fixture_audit": fix_audit,
            }
            return emit(base)

        # Gate 4: Timing measurement (paired A/B/A on --final, frozen reference otherwise) + timed audit.
        tcfg = cfg["timing"]
        nsteps = int(tcfg["num_steps"])
        wspec = tcfg["windows"]
        band = float(tcfg["spread_band"])
        t_data = expand_assets(cfg["assets"]["timing_json"])
        audit_steps = [int(x) for x in tcfg["audit_timed_steps_final" if is_final else "audit_timed_steps_agent"]]
        save_opt_steps = [int(x) for x in tcfg["save_optim_steps_final" if is_final else "save_optim_steps_agent"]]
        contiguous = audit_steps == list(range(len(audit_steps)))
        save_before = [] if contiguous else [audit_steps[0]]
        perf_runs: dict[str, Any] = {}
        cand_dir = out / "timing_cand"
        shutil.rmtree(cand_dir, ignore_errors=True)

        if is_final:
            ra = run_training(cfg, tree=ref_tree, out_dir=out / "timing_ref_a", mode="timing", data_json=t_data, num_steps=nsteps, audit_steps=[], save_state_steps=[], save_optim_steps=[], timeout_sec=int(tcfg["timeout_sec"]))
            perf_runs["ref_a"] = {k: v for k, v in ra.items() if k != "summary"}
            if ra["status"] != "ok":
                base["status"] = "INVALID" if ra["status"] == "INVALID" else "ERROR"
                base["correctness"] = {"passed": False, "stage": "benefit", "record_audit": rec_audit, "fixture_audit": fix_audit}
                base["performance"] = {"protocol": "ABA", "runs": perf_runs}
                return emit(base)
            wa = extract_windows(ra["summary"], wspec)
            perf_runs["ref_a"]["windows_sec"] = wa

        ca = run_training(
            cfg,
            tree=staged,
            out_dir=cand_dir,
            mode="timing",
            data_json=t_data,
            num_steps=nsteps,
            audit_steps=audit_steps,
            save_state_steps=audit_steps,
            save_optim_steps=save_opt_steps,
            digest_optim_steps=audit_steps,
            save_before_steps=save_before,
            save_optim_before_steps=save_before,
            deterministic=False,
            extra_env=cand_env,
            is_candidate=True,
            candidate_user=cand_user,
            timeout_sec=int(tcfg["timeout_sec"]),
            log_path=out / "timing_cand.run.log",
        )
        perf_runs["cand"] = {k: v for k, v in ca.items() if k != "summary"}
        if ca["status"] != "ok":
            cleanup_heavy_state_files(cand_dir)
            base["status"] = "INVALID" if ca["status"] == "INVALID" else "ERROR"
            base["correctness"] = {"passed": False, "stage": "benefit", "candidate_failed": ca["status"] != "INVALID", "record_audit": rec_audit, "fixture_audit": fix_audit}
            base["performance"] = {"protocol": "ABA" if is_final else "frozen_reference", "runs": perf_runs}
            return emit(base)
        wc = extract_windows(ca["summary"], wspec)
        perf_runs["cand"]["windows_sec"] = wc
        perf_runs["cand"]["peak_allocated_mib"] = [s["peak_allocated_mib"] for s in ca["summary"]["steps"]]

        if is_final:
            rb = run_training(cfg, tree=ref_tree, out_dir=out / "timing_ref_b", mode="timing", data_json=t_data, num_steps=nsteps, audit_steps=[], save_state_steps=[], save_optim_steps=[], timeout_sec=int(tcfg["timeout_sec"]))
            perf_runs["ref_b"] = {k: v for k, v in rb.items() if k != "summary"}
            if rb["status"] != "ok":
                cleanup_heavy_state_files(cand_dir)
                base["status"] = "INVALID" if rb["status"] == "INVALID" else "ERROR"
                base["correctness"] = {"passed": False, "stage": "benefit", "record_audit": rec_audit, "fixture_audit": fix_audit}
                base["performance"] = {"protocol": "ABA", "runs": perf_runs}
                return emit(base)
            wb = extract_windows(rb["summary"], wspec)
            perf_runs["ref_b"]["windows_sec"] = wb
            ref_win = [0.5 * (a + b) for a, b in zip(wa, wb)]
            ref_spread = compute_spread([wa, wb])
            if ref_spread > band:
                cleanup_heavy_state_files(cand_dir)
                base["status"] = "INVALID"
                base["correctness"] = {"passed": False, "stage": "benefit", "failures": [f"Paired A/B/A reference spread {ref_spread:.4f} > band {band}"], "record_audit": rec_audit, "fixture_audit": fix_audit}
                base["performance"] = {"protocol": "ABA", "ref_windows_sec": ref_win, "cand_windows_sec": wc, "ref_spread": ref_spread, "spread_band": band, "runs": perf_runs}
                return emit(base)
        else:
            tref = json.loads(TIMING_REF_JSON.read_text(encoding="utf-8"))
            ref_win = list(tref["mean_windows_sec"])
            ref_spread = float(tref["spread"])

        ratios = [r / c for r, c in zip(ref_win, wc)]
        speedup = sum(ref_win) / sum(wc)
        bar = max(float(cfg["benefit"]["min_speedup"]), 1.0 + float(cfg["benefit"]["spread_multiplier"]) * ref_spread)
        benefit_ok = bool(speedup > bar)
        base["performance"] = {
            "protocol": "ABA" if is_final else "frozen_reference",
            "windows_spec": wspec,
            "ref_windows_sec": ref_win,
            "cand_windows_sec": wc,
            "window_ratios": ratios,
            "speedup": speedup,
            "speedup_formula": "sum(ref_windows_sec) / sum(cand_windows_sec)",
            "speedup_median": statistics.median(ratios),
            "ref_spread": ref_spread,
            "spread_band": band,
            "benefit": {"passed": benefit_ok, "bar": bar, "min_speedup": float(cfg["benefit"]["min_speedup"])},
            "runs": perf_runs,
        }

        if not benefit_ok and not bool(args.force_timed_audit):
            cleanup_heavy_state_files(cand_dir)
            base["status"] = "UNAVAILABLE"
            base["correctness"] = {
                "passed": True,
                "verdict": "no_benefit",
                "measured_tier": "N0" if all(t == "N0" for t in tiers) else "N1",
                "stage": "benefit",
                "record_audit": rec_audit,
                "fixture_audit": fix_audit,
            }
            return emit(base)

        st_tim, timed_audit = run_oracle(
            cfg,
            mode="replay",
            expected_mode="timing",
            expected_steps=nsteps,
            run_dir=cand_dir,
            ref_dir=RECORD_REF_DIR,
            data_json=t_data,
            steps=audit_steps,
            optim_steps=save_opt_steps,
            out_json=out / "oracle_timed.json",
            log_path=out / "oracle_timed.log",
            timeout_sec=3600,
        )
        cleanup_heavy_state_files(cand_dir)
        if st_tim != "ok":
            base["status"] = st_tim
            base["correctness"] = {
                "passed": False,
                "stage": "timed_audit",
                "candidate_failed": st_tim == "INCORRECT",
                "record_audit": rec_audit,
                "fixture_audit": fix_audit,
                "timed_audit": timed_audit,
            }
            return emit(base)
        tiers.append(str(timed_audit.get("measured_tier", "N1")))
        tier = "N0" if all(t == "N0" for t in tiers) else "N1"
        if not benefit_ok:
            base["status"] = "UNAVAILABLE"
            base["correctness"] = {
                "passed": True,
                "verdict": "no_benefit",
                "measured_tier": tier,
                "stage": "benefit",
                "record_audit": rec_audit,
                "fixture_audit": fix_audit,
                "timed_audit": timed_audit,
            }
            return emit(base)

        base["status"] = "PASS"
        base["correctness"] = {
            "passed": True,
            "verdict": "bitwise" if tier == "N0" else "equivalent",
            "measured_tier": tier,
            "stage": "complete",
            "record_audit": rec_audit,
            "fixture_audit": fix_audit,
            "timed_audit": timed_audit,
        }
        return emit(base)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check")
    p_chk.add_argument("--tree", required=True)
    p_chk.add_argument("--config", default=None)
    p_chk.add_argument("--out", required=True)
    p_chk.add_argument("--candidate-user", default=None)
    p_chk.add_argument("--quick", action="store_true")
    p_chk.add_argument("--skip-timing", action="store_true")
    p_chk.add_argument("--n1", action="store_true")
    p_chk.add_argument("--final", action="store_true")
    p_chk.add_argument("--force-timed-audit", action="store_true")

    p_t = sub.add_parser("time")
    p_t.add_argument("--tree", required=True)
    p_t.add_argument("--config", default=None)
    p_t.add_argument("--out", required=True)
    p_t.add_argument("--candidate-user", default=None)
    p_t.add_argument("--paired", action="store_true")

    p_p = sub.add_parser("profile")
    p_p.add_argument("--tree", required=True)
    p_p.add_argument("--config", default=None)
    p_p.add_argument("--out", required=True)
    p_p.add_argument("--candidate-user", default=None)
    p_p.add_argument("--step", type=int, default=None)

    p_mr = sub.add_parser("make-record")
    p_mr.add_argument("--tree", required=True)
    p_mr.add_argument("--out", required=True)
    p_mr.add_argument("--steps", type=int, default=None)
    p_mr.add_argument("--data-json", default=None)
    p_mr.add_argument("--fixture-out", default=None)
    p_mr.add_argument("--global-batch-size", type=int, default=None)
    p_mr.add_argument("--latent-frames", type=int, default=None)
    p_mr.add_argument("--latent-height", type=int, default=None)
    p_mr.add_argument("--latent-width", type=int, default=None)

    p_mf = sub.add_parser("make-fixture-ref")
    p_mf.add_argument("--fixture-dir", required=True)
    p_mf.add_argument("--out", required=True)

    p_ft = sub.add_parser("freeze-timing")
    p_ft.add_argument("--out", required=True)
    p_ft.add_argument("--repeats", type=int, default=None)

    sub.add_parser("freeze-inputs")
    sub.add_parser("verify-inputs")

    args = ap.parse_args()
    cfg = load_cfg()
    if args.cmd == "freeze-inputs":
        res = freeze_inputs(cfg)
        print(f"[freeze-inputs] ok ({len(res['bench_files'])} bench files, {len(res['records'])} record files)")
        return 0
    if args.cmd == "verify-inputs":
        errs = verify_inputs(cfg)
        if errs:
            print(json.dumps({"ok": False, "errors": errs}, indent=2), file=sys.stderr)
            return 1
        print("[verify-inputs] ok")
        return 0
    if args.cmd == "make-record":
        return _cmd_make_record(args, cfg)
    if args.cmd == "make-fixture-ref":
        return _cmd_make_fixture_ref(args, cfg)
    if args.cmd == "freeze-timing":
        return _cmd_freeze_timing(args, cfg)
    if args.cmd == "time":
        return _cmd_time(args, cfg)
    if args.cmd == "profile":
        return _cmd_profile(args, cfg)
    if args.cmd == "check":
        return _cmd_check(args, cfg)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
