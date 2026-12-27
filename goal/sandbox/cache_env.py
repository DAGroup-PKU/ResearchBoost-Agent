"""Persistent NVMe JIT/Compile Cache & Multi-Round Reference Baseline Timing Cache.

Zero-dependency (Python 3.10+ stdlib) module managing:
  1. Shared local NVMe compile caches (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`,
     `CUDA_CACHE_PATH`, `CCACHE_DIR`, `TORCH_EXTENSIONS_DIR`) across turns/workers.
  2. Stampede-safe (`fcntl.flock`) reference baseline timing cache for `G=8` RLVR
     rollout groups and inner-loop multi-round A/B probes (strictly disabled in
     `--final` / `--cold` official evaluations).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shlex
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

COMPILE_CACHE_SUBDIRS: dict[str, str] = {
    "TRITON_CACHE_DIR": "triton",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "TORCH_EXTENSIONS_DIR": "torch_ext",
    "CCACHE_DIR": "ccache",
    "CUDA_CACHE_PATH": "nv_compute",
}


def _is_writable_or_creatable(path: str) -> bool:
    p = Path(path)
    try:
        p.mkdir(parents=True, exist_ok=True)
        return os.access(str(p), os.W_OK | os.X_OK)
    except OSError:
        return False


def resolve_default_compile_cache_dir(preferred: str | Path | None = None) -> str:
    """Resolve a writable local disk directory for persistent Triton/Inductor/CUDA/ccache artifacts."""
    candidates: list[str] = []
    if preferred:
        candidates.append(str(preferred))
    for env_key in ("RBA_COMPILE_CACHE_DIR", "RBA_JIT_CACHE_DIR"):
        val = os.environ.get(env_key, "").strip()
        if val:
            candidates.append(val)
    uid = os.getuid() if hasattr(os, "getuid") else 0
    candidates.extend([
        f"/var/tmp/rba-compile-cache-{uid}",
        os.path.join(tempfile.gettempdir(), f"rba-compile-cache-{uid}"),
    ])
    for cand in candidates:
        if _is_writable_or_creatable(cand):
            return os.path.abspath(cand)
    fallback = tempfile.mkdtemp(prefix="rba-compile-cache-")
    return os.path.abspath(fallback)


def configure_compile_cache_env(
    cache_root: str | Path | None = None,
    *,
    override: bool = False,
    update_environ: bool = True,
) -> dict[str, str]:
    """Create persistent compile cache subdirectories and return (and optionally export) env vars.

    Note: If `RBA_FINAL_COLD=1` is active and `update_environ=True` without explicit `override=True`,
    this function refuses to mutate `os.environ` so official cold checks remain untouched.
    """
    root = resolve_default_compile_cache_dir(cache_root)
    env_out: dict[str, str] = {"RBA_COMPILE_CACHE_DIR": root}

    for env_key, sub in COMPILE_CACHE_SUBDIRS.items():
        sub_path = os.path.join(root, sub)
        os.makedirs(sub_path, exist_ok=True)
        if not override and env_key in os.environ and os.environ[env_key].strip():
            env_out[env_key] = os.environ[env_key]
        else:
            env_out[env_key] = sub_path

    ccache_tmp = os.path.join(root, "ccache_tmp")
    os.makedirs(ccache_tmp, exist_ok=True)
    if not override and os.environ.get("CCACHE_TEMPDIR", "").strip():
        env_out["CCACHE_TEMPDIR"] = os.environ["CCACHE_TEMPDIR"]
    else:
        env_out["CCACHE_TEMPDIR"] = ccache_tmp

    env_out["PYTHONDONTWRITEBYTECODE"] = "1"
    env_out["PYTHONUNBUFFERED"] = "1"
    env_out["TOKENIZERS_PARALLELISM"] = os.environ.get("TOKENIZERS_PARALLELISM", "false") or "false"

    if update_environ and not (os.environ.get("RBA_FINAL_COLD") == "1" and not override):
        for k, v in env_out.items():
            if override:
                os.environ[k] = v
            else:
                os.environ.setdefault(k, v)
        # Ensure PYTHONDONTWRITEBYTECODE and PYTHONUNBUFFERED are always enforced
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        os.environ["PYTHONUNBUFFERED"] = "1"

    return env_out


class NVMeCompileCache:
    """Unified manager for persistent NVMe JIT compile caches and `G=8` reference timing caches."""

    def __init__(self, cache_root: str | Path | None = None, *, apply_to_env: bool = True, override: bool = False):
        self.cache_root = resolve_default_compile_cache_dir(cache_root)
        self.ref_cache_dir = os.path.join(self.cache_root, "ref_baselines")
        os.makedirs(self.ref_cache_dir, exist_ok=True)
        self._env = configure_compile_cache_env(
            self.cache_root,
            override=override,
            update_environ=apply_to_env,
        )

    @property
    def env(self) -> dict[str, str]:
        return dict(self._env)

    def apply(self, *, override: bool = False) -> dict[str, str]:
        self._env = configure_compile_cache_env(self.cache_root, override=override, update_environ=True)
        return dict(self._env)

    def shell_exports(self) -> str:
        lines = [f"export {k}={shlex.quote(v)}" for k, v in sorted(self._env.items())]
        return "\n".join(lines) + "\n"

    @staticmethod
    def make_ref_key(
        *,
        task_id: str,
        base_sha: str,
        evaluator_sha256: str = "",
        hardware_id: str = "",
        config_hash: str = "",
    ) -> str:
        """Build a deterministic key for a frozen reference baseline timing entry."""
        raw = json.dumps(
            {
                "task_id": task_id,
                "base_sha": base_sha,
                "evaluator_sha256": evaluator_sha256,
                "hardware_id": hardware_id,
                "config_hash": config_hash,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{task_id}_{base_sha[:12]}")[:64]
        return f"{prefix}__{digest}"

    def _ref_paths(self, key: str) -> tuple[str, str]:
        safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)[:160]
        return (
            os.path.join(self.ref_cache_dir, f"{safe_key}.json"),
            os.path.join(self.ref_cache_dir, f".{safe_key}.lock"),
        )

    def get_ref_timing(self, key: str, *, max_age_s: float | None = None) -> dict[str, Any] | None:
        """Read a cached reference baseline timing payload if present and unexpired."""
        if os.environ.get("RBA_FINAL_COLD") == "1":
            return None
        data_path, _ = self._ref_paths(key)
        if not os.path.isfile(data_path):
            return None
        try:
            with open(data_path, "r", encoding="utf-8") as f:
                wrapped = json.load(f)
            if not isinstance(wrapped, dict) or "payload" not in wrapped:
                return None
            if max_age_s is not None:
                age = time.time() - float(wrapped.get("created_at", 0.0))
                if age > max_age_s:
                    return None
            return dict(wrapped["payload"])
        except (OSError, ValueError, TypeError):
            return None

    def put_ref_timing(self, key: str, payload: dict[str, Any]) -> str:
        """Atomically persist a reference baseline timing payload on NVMe."""
        data_path, _ = self._ref_paths(key)
        os.makedirs(self.ref_cache_dir, exist_ok=True)
        tmp_path = f"{data_path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}"
        wrapped = {
            "key": key,
            "created_at": time.time(),
            "pid": os.getpid(),
            "payload": payload,
        }
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(wrapped, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, data_path)
        return data_path

    def invalidate_ref_timing(self, key: str) -> bool:
        data_path, _ = self._ref_paths(key)
        try:
            os.unlink(data_path)
            return True
        except OSError:
            return False

    def get_or_compute_ref_timing(
        self,
        key: str,
        compute_fn: Callable[[], dict[str, Any]],
        *,
        max_age_s: float | None = None,
        allow_cache: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        """Stampede-safe `G=8` reference timing helper.

        Returns `(payload, cache_hit)`. When 8 rollout workers in a GRPO group request
        the same `(task_id, base_sha)` baseline concurrently, 1 worker computes while
        the other 7 wait on `flock` and receive the cached baseline immediately.
        Always bypasses cache if `allow_cache=False` or `RBA_FINAL_COLD=1`.
        """
        if not allow_cache or os.environ.get("RBA_FINAL_COLD") == "1":
            return compute_fn(), False

        hit = self.get_ref_timing(key, max_age_s=max_age_s)
        if hit is not None:
            return hit, True

        _, lock_path = self._ref_paths(key)
        os.makedirs(self.ref_cache_dir, exist_ok=True)
        with open(lock_path, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            hit = self.get_ref_timing(key, max_age_s=max_age_s)
            if hit is not None:
                return hit, True
            payload = compute_fn()
            if isinstance(payload, dict) and payload.get("ok", True):
                self.put_ref_timing(key, payload)
            return payload, False
