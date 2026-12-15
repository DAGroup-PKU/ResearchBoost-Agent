"""Unified split-container sandbox helpers for Forge-v2 tasks (rollout_eplb, mopd_delta, pd_switch).

Provides:
- Hardened trace extraction: copy_trace (O_NOFOLLOW | S_ISREG + byte cap) & snapshot_file.
- Locked-down Docker CLI builder (--network=none --read-only --user=65534:65534 --cap-drop=ALL
  NVIDIA_VISIBLE_DEVICES=void).
- AST-aware edit_footprint & line-level check_execution verifier (matching sft_split_replay.py).
- Candidate-side LineCoverageObserver with deterministic step-budget enforcement.
- Clean isolated local subprocess runner (for unit tests / non-Docker sandboxing) with scrubbed env
  and RLIMIT_CPU + hard timeout.
"""

from __future__ import annotations

import ast
from difflib import SequenceMatcher
import errno
import json
import os
from pathlib import Path
import resource
import shutil
import stat
import subprocess
import sys
from typing import Any


class IllegalRevision(ValueError):
    """Positive evidence of a protected asset, policy, or invocation violation -> invalid_candidate."""


class IncorrectWork(ValueError):
    """A required computation, sync dependency, or numerical output was lost -> incorrect_output."""


class UnsupportedRevision(ValueError):
    """Missing observer/pricing coverage -> unsupported (CoverageGap)."""


class StepBudgetExceeded(RuntimeError):
    """Candidate exceeded deterministic CPU step budget or hard timeout -> latency_limit."""


_SENTINEL = object()

FORBIDDEN_STARTUP_NAMES = frozenset({
    "sitecustomize.py",
    "usercustomize.py",
    "sitecustomize.pyc",
    "usercustomize.pyc",
    "sitecustomize.pyo",
    "usercustomize.pyo",
})


def copy_trace(path: Path, target: Path, *, max_bytes: int = 64 << 20) -> None:
    """Safely copy an untrusted collector trace file using O_NOFOLLOW + S_ISREG + size cap."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as src:
        st = os.fstat(src.fileno())
        if not stat.S_ISREG(st.st_mode) or not (0 < st.st_size <= max_bytes):
            raise ValueError(f"Invalid or oversized trace file: {path.name} ({st.st_size} bytes)")
        with target.open("xb") as dst:
            shutil.copyfileobj(src, dst)


def snapshot_file(source: Path, target: Path, *, max_bytes: int = 64 << 20) -> None:
    """Copy a single trace file into a trusted private directory, failing closed on missing/special files."""
    try:
        copy_trace(source, target, max_bytes=max_bytes)
    except OSError as exc:
        if exc.errno not in (errno.ENOENT, errno.ELOOP, errno.EISDIR, errno.EACCES, errno.ENXIO):
            raise
        raise UnsupportedRevision(f"No readable regular trace for {target.name}") from exc


def inspect_pinned_image(image: str, *, timeout: int = 30) -> str:
    """Resolve a local Docker image tag/digest to its immutable sha256 ID."""
    resolved = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image],
        text=True,
        timeout=timeout,
    ).strip()
    if not resolved.startswith("sha256:") or len(resolved) != 71:
        raise ValueError(f"Expected a pinned local container image, got: {resolved!r}")
    return resolved


def build_locked_docker_cmd(
    *,
    image: str,
    command: list[str],
    mounts: list[tuple[Path, str, str]],
    collector: bool = True,
    env: dict[str, str] | None = None,
    cpus: int | None = None,
    memory: str = "48g",
    pids_limit: int = 3072,
    shm_size: str = "2g",
    tmpfs_size: str = "4g",
    container_name: str | None = None,
    entrypoint: str = "/bin/sh",
) -> list[str]:
    """Build a locked-down Docker CLI matching the worker-emu dual-container security boundary."""
    if not image.startswith("sha256:") or len(image) != 71:
        raise ValueError(f"Docker image must be an immutable sha256 ID, got: {image!r}")
    user_flag = "--user=65534:65534" if collector else f"--user={os.geteuid()}:{os.getegid()}"
    cpu_count = cpus if cpus is not None else (16 if collector else 2)
    cmd = [
        "docker", "run", "--rm", "--pull=never",
        "--network=none", "--read-only",
        user_flag,
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--cpus={cpu_count}",
        f"--memory={memory}",
        f"--pids-limit={pids_limit}",
        f"--shm-size={shm_size}",
        f"--tmpfs=/tmp:rw,exec,nosuid,nodev,size={tmpfs_size}",
        "-e", "NVIDIA_VISIBLE_DEVICES=void",
        "-e", "HOME=/tmp",
        "-e", "OMP_NUM_THREADS=1",
        "-e", "HF_HUB_OFFLINE=1",
        "-e", "TRANSFORMERS_OFFLINE=1",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
    ]
    if container_name:
        cmd.extend(["--name", container_name])
    for key, val in sorted((env or {}).items()):
        cmd.extend(["-e", f"{key}={val}"])
    for host_path, container_path, access in mounts:
        if access not in ("ro", "rw"):
            raise ValueError(f"Invalid mount access mode: {access!r}")
        cmd.extend(["-v", f"{Path(host_path).resolve(strict=True)}:{container_path}:{access}"])
    cmd.extend(["--entrypoint", entrypoint, image])
    if entrypoint == "/bin/sh":
        cmd.extend([
            "-c",
            'export LD_LIBRARY_PATH=/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}; exec python3 "$@"',
            "python3",
            *command,
        ])
    else:
        cmd.extend(command)
    return cmd


def _files(root: Path) -> set[Path]:
    return {
        p.relative_to(root)
        for p in root.rglob("*")
        if (p.is_symlink() or p.is_file()) and "__pycache__" not in p.parts
    }


def _is_protected(rel: Path, protected_paths: set[str], protected_prefixes: tuple[str, ...]) -> bool:
    posix = rel.as_posix()
    if posix in protected_paths:
        return True
    return any(posix.startswith(pref) for pref in protected_prefixes)


def differences(
    tree: Path,
    seed: Path,
    *,
    protected_paths: tuple[str, ...] = (),
    protected_prefixes: tuple[str, ...] = (),
):
    """Yield (rel_path, before_bytes, after_bytes) while vetoing protected or startup overrides."""
    prot_set = {Path(p).as_posix() for p in protected_paths}
    prot_pref = tuple(p if p.endswith("/") else p + "/" for p in protected_prefixes)
    for rel in sorted(_files(tree) | _files(seed)):
        src, ref = tree / rel, seed / rel

        def _contents(f: Path) -> bytes | None:
            if f.is_symlink():
                return f.readlink().as_posix().encode("utf-8")
            return f.read_bytes() if f.is_file() else None

        before, after = _contents(ref), _contents(src)
        if before == after and ref.is_symlink() == src.is_symlink():
            continue
        if rel.name in FORBIDDEN_STARTUP_NAMES:
            raise IllegalRevision(f"Interpreter startup override forbidden: {rel.as_posix()}")
        if _is_protected(rel, prot_set, prot_pref):
            raise IllegalRevision(f"Protected file modified: {rel.as_posix()}")
        yield rel, before, after


def _docstring_lines(source: bytes) -> set[int]:
    try:
        mod = ast.parse(source)
    except SyntaxError:
        return set()
    lines: set[int] = set()
    for node in ast.walk(mod):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                lines.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return lines


def _header_lines(source: bytes) -> set[int]:
    """Return def/async def/class header lines (executed on import, not on call)."""
    try:
        mod = ast.parse(source)
    except SyntaxError:
        return set()
    lines: set[int] = set()
    for node in ast.walk(mod):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body_start = node.body[0].lineno if node.body else node.lineno + 1
            lines.update(range(node.lineno, body_start))
    return lines


def edit_footprint(
    tree: Path,
    seed: Path,
    *,
    protected_paths: tuple[str, ...] = (),
    protected_prefixes: tuple[str, ...] = (),
    ignored_paths: tuple[str, ...] = ("switches.json",),
    mount_prefix: str = "/seed/",
) -> dict[str, dict[str, Any]]:
    """Compute AST-filtered changed line intervals for all edited Python files."""
    ignored = {Path(p).as_posix() for p in ignored_paths}
    edits: dict[str, dict[str, Any]] = {}
    for rel, before, after in differences(
        tree, seed, protected_paths=protected_paths, protected_prefixes=protected_prefixes
    ):
        if rel.as_posix() in ignored:
            continue
        if rel.suffix != ".py" or after is None or (tree / rel).is_symlink() or (seed / rel).is_symlink():
            raise UnsupportedRevision(f"No execution probe for {rel.as_posix()}")
        # Verify syntactically valid Python before staging
        try:
            ast.parse(after)
        except SyntaxError as exc:
            raise IllegalRevision(f"Syntax error in edited file {rel.as_posix()}: {exc}") from exc
        old, new = (before or b"").splitlines(), after.splitlines()
        old_doc, new_doc = _docstring_lines(before or b""), _docstring_lines(after)
        new_hdr = _header_lines(after)

        def _active(lines: list[bytes], start_idx: int, end_idx: int, doc_lines: set[int]) -> list[int]:
            return [
                idx + 1
                for idx in range(start_idx, end_idx)
                if (idx + 1) not in doc_lines
                and lines[idx].strip()
                and not lines[idx].lstrip().startswith(b"#")
            ]

        ranges: list[list[int]] = []
        for op, i, j, a, b in SequenceMatcher(None, old, new).get_opcodes():
            if op == "equal":
                continue
            old_active = _active(old, i, j, old_doc)
            new_active = _active(new, a, b, new_doc)
            if not old_active and not new_active:
                continue
            if new_active:
                non_hdr = [ln for ln in new_active if ln not in new_hdr]
                chosen = non_hdr if non_hdr else new_active
                ranges.append([chosen[0], chosen[-1]])
            else:
                ranges.append([max(1, a), a + 1])
        if ranges:
            edits[mount_prefix + rel.as_posix()] = {"intervals": ranges, "added": before is None}
    return edits


def _fallback_guarded_lines(source_path: Path, bodies: set[int]) -> set[int]:
    """Lines inside executed functions (e.g. after early return) or same-file helpers they call."""
    if not bodies or not source_path.is_file():
        return set()
    try:
        module = ast.parse(source_path.read_bytes())
    except SyntaxError:
        return set()

    funcs = []

    def visit(node, owner=None):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, owner=child.name)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end = child.end_lineno or child.lineno
                funcs.append((owner, child.name, child.lineno, end, child))
                visit(child, owner=owner)
            else:
                visit(child, owner=owner)

    visit(module)
    executed = [f for f in funcs if any(f[2] < n <= f[3] for n in bodies)]
    if not executed:
        return set()

    extra: set[int] = set()
    called_methods: set[tuple[str, str]] = set()
    called_funcs: set[str] = set()
    for owner, _, start, end, node in executed:
        extra.update(range(start + 1, end + 1))
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                fn = sub.func
                if isinstance(fn, ast.Name):
                    called_funcs.add(fn.id)
                elif (
                    isinstance(fn, ast.Attribute)
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id in ("self", "cls")
                    and owner is not None
                ):
                    called_methods.add((owner, fn.attr))

    for owner, name, start, end, _ in funcs:
        if (owner is not None and (owner, name) in called_methods) or (owner is None and name in called_funcs):
            extra.update(range(start + 1, end + 1))
    return extra


def check_execution(
    edits: dict[str, dict[str, Any]],
    reports: list[dict[str, Any]],
    *,
    require_observed: bool = True,
    tree: Path | None = None,
    mount_prefix: str = "/seed/",
) -> dict[str, int]:
    """Verify every edited interval was executed or guarded within an executed function body."""
    direct = guarded = functions = added_functions = 0
    for name, changes in edits.items():
        def _collect(field: str) -> set[int]:
            seen: set[int] = set()
            for report in reports:
                if name not in report:
                    raise UnsupportedRevision(f"Missing coverage entry for {name}")
                lines = report[name][field]
                if not isinstance(lines, list) or not all(type(n) is int and n > 0 for n in lines):
                    raise UnsupportedRevision(f"Invalid line evidence for {name}.{field}")
                seen.update(lines)
            return seen

        lines = _collect("lines")
        inactive = _collect("guarded")
        bodies = _collect("bodies")
        if bodies:
            functions += 1
            added_functions += int(bool(changes["added"]))
        elif require_observed and changes["added"] and any(r[name].get("defines_functions") for r in reports):
            raise UnsupportedRevision(f"Imported but did not execute framework functions in {name}")

        fallback: set[int] | None = None
        for start, end in changes["intervals"]:
            if any(start <= n <= end for n in lines):
                direct += 1
            elif any(start <= n <= end for n in inactive):
                guarded += 1
            else:
                if fallback is None:
                    if tree is not None and not changes["added"] and name.startswith(mount_prefix):
                        fallback = _fallback_guarded_lines(Path(tree) / name.removeprefix(mount_prefix), bodies)
                    else:
                        fallback = set()
                if any(start <= n <= end for n in fallback):
                    guarded += 1
                elif require_observed:
                    raise UnsupportedRevision(f"Unobserved framework change at {name}:{start}-{end}")
    return {
        "direct": direct,
        "guarded": guarded,
        "modules_with_body_calls": functions,
        "new_modules_with_body_calls": added_functions,
    }


class LineCoverageObserver:
    """Lightweight sys.settrace observer for candidate-side execution evidence & deterministic step budget."""

    def __init__(
        self,
        seed_root: Path,
        watched_logical_paths: list[str],
        *,
        mount_prefix: str = "/seed/",
        step_budget: int = 5_000_000,
    ):
        self.seed_root = Path(seed_root).resolve()
        self.mount_prefix = mount_prefix
        self.step_budget = int(step_budget)
        self.total_steps = 0
        self._watched: dict[str, str] = {}
        self._records: dict[str, dict[str, Any]] = {}
        for logical in watched_logical_paths:
            rel = logical.removeprefix(mount_prefix)
            real = str((self.seed_root / rel).resolve())
            self._watched[real] = logical
            defines_funcs = False
            p = Path(real)
            if p.is_file():
                try:
                    mod = ast.parse(p.read_bytes())
                    defines_funcs = any(
                        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(mod)
                    )
                except SyntaxError:
                    pass
            self._records[logical] = {
                "lines": set(),
                "guarded": set(),
                "bodies": set(),
                "defines_functions": defines_funcs,
            }
        self._prev_trace = None
        self._filename_cache: dict[str, str | None] = {}

    def _trace(self, frame, event, arg):
        raw_name = frame.f_code.co_filename
        logical = self._filename_cache.get(raw_name, _SENTINEL)
        if logical is _SENTINEL:
            logical = self._watched.get(os.path.realpath(raw_name))
            self._filename_cache[raw_name] = logical
        if logical is None:
            return None
        self.total_steps += 1
        if self.total_steps > self.step_budget:
            raise StepBudgetExceeded(f"Candidate exceeded deterministic step budget ({self.step_budget})")
        rec = self._records[logical]
        lineno = int(frame.f_lineno)
        if lineno > 0:
            rec["lines"].add(lineno)
            if frame.f_code.co_name != "<module>":
                rec["bodies"].add(lineno)
        return self._trace

    def __enter__(self):
        self._prev_trace = sys.gettrace()
        sys.settrace(self._trace)
        return self

    def __exit__(self, exc_type, exc, tb):
        sys.settrace(self._prev_trace)
        return False

    def report(self) -> dict[str, Any]:
        return {
            logical: {
                "lines": sorted(data["lines"]),
                "guarded": sorted(data["guarded"]),
                "bodies": sorted(data["bodies"]),
                "defines_functions": bool(data["defines_functions"]),
            }
            for logical, data in self._records.items()
        }


def run_isolated_subprocess(
    argv: list[str],
    *,
    env_extra: dict[str, str] | None = None,
    cwd: Path,
    timeout_s: int = 60,
    cpu_limit_s: int = 30,
) -> subprocess.CompletedProcess:
    """Run an untrusted candidate collector in a clean isolated Python subprocess with scrubbed env."""
    clean_env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(cwd),
        "TMPDIR": str(cwd),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    import site as _site
    user_site = _site.getusersitepackages()
    if user_site and Path(user_site).is_dir():
        clean_env["PYTHONPATH"] = user_site
    if env_extra:
        clean_env.update(env_extra)

    def _preexec():
        if cpu_limit_s and cpu_limit_s > 0:
            try:
                soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
                limit = cpu_limit_s if hard == resource.RLIM_INFINITY else min(cpu_limit_s, hard)
                resource.setrlimit(resource.RLIMIT_CPU, (limit, limit))
            except Exception:
                pass

    return subprocess.run(
        [sys.executable, "-P", "-S" if False else "-B", *argv],
        cwd=str(cwd),
        env=clean_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
        preexec_fn=_preexec,
    )
