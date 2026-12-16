#!/usr/bin/env python3
"""patch_bench.py — Generate a runtime dynamic-lease copy of any RSI-Infra Bench task's bench.py.

Leaves tasks/* untouched. The generated copy is bind-mounted over /opt/researchboost/ws/bench/bench.py
at container runtime when running in oversubscribed dynamic-lease mode.
"""
import re
import sys
from pathlib import Path

GPULOCK_RE = re.compile(r"^class GpuLock:\n(?:    .*\n|\n)+?(?=\S)", re.MULTILINE)

LEASE_HELPER = '''
# ---- oversub dynamic GPU lease hook (injected at runtime; tasks/* untouched) ----
import sys as _oversub_sys
if "/opt/oversub" not in _oversub_sys.path:
    _oversub_sys.path.insert(0, "/opt/oversub")
_OVERSUB_ACTIVE_DEVS = None
_OVERSUB_ORIG_POPEN = subprocess.Popen


def _oversub_popen(*args, **kwargs):
    if _OVERSUB_ACTIVE_DEVS is not None:
        env = kwargs.get("env")
        if env is not None:
            kwargs["env"] = dict(env, CUDA_VISIBLE_DEVICES=_OVERSUB_ACTIVE_DEVS)
    return _OVERSUB_ORIG_POPEN(*args, **kwargs)


subprocess.Popen = _oversub_popen


class GpuLock:
    def __init__(self, what, timeout=12 * 3600):
        self.what, self.timeout = what, timeout
        self._lease = None
        self._prev_cvd = None
        self._reentrant = False

    def __enter__(self):
        global _OVERSUB_ACTIVE_DEVS
        self.acquired = time.time()
        self.t0 = self.acquired
        if os.environ.get("GPU_LEASE_ID"):
            self._reentrant = True
            _OVERSUB_ACTIVE_DEVS = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            return self
        from gpu_claim import ManagedLease
        ngpus = int(CFG.get("world_size", 1))
        w = str(self.what or "").lower()
        is_final = (
            "--final" in _oversub_sys.argv
            or "final" in w
            or Path("/run/researchboost/final-evaluation").exists()
        )
        if is_final:
            kind, scope = "final", "all"
        elif "profile" in w:
            kind, scope = "profile", "gpu"
        elif "time" in w or "timing" in w:
            kind, scope = "time", "gpu"
        else:
            kind, scope = "check", "gpu"
        owner = os.environ.get("GPU_CLAIM_OWNER", socket.gethostname())
        task_name = os.environ.get("GPU_CLAIM_TASK", CFG.get("task", "rbb"))
        log(f"requesting dynamic GPU lease ({ngpus} GPUs, kind={kind}, scope={scope}) for {self.what}...")
        self._lease = ManagedLease(
            what=str(self.what or kind), gpus=ngpus, kind=kind,
            owner=owner, task=task_name, max_s=float(self.timeout), quiet_scope=scope,
        )
        self._lease.__enter__()
        self._prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        _OVERSUB_ACTIVE_DEVS = self._lease.cuda_devs
        os.environ["CUDA_VISIBLE_DEVICES"] = _OVERSUB_ACTIVE_DEVS
        self.acquired = time.time()
        self.t0 = self.acquired
        log(f"GPU lease granted: {self._lease.lease_id} devs={_OVERSUB_ACTIVE_DEVS} wait={self._lease.wait_s:.2f}s ({self.what})")
        return self

    def __exit__(self, *exc):
        global _OVERSUB_ACTIVE_DEVS
        COST["gpu_seconds"] += (time.time() - self.t0) * int(CFG.get("world_size", 1))
        COST["gpu_runs"] += 1
        if self._reentrant:
            return
        try:
            if self._lease is not None:
                self._lease.__exit__(*exc)
        finally:
            _OVERSUB_ACTIVE_DEVS = None
            if self._prev_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = self._prev_cvd


'''

GPU_STATE_FILTER = '''

# ---- oversub gpu_state filter: only inspect leased GPU indices ----
_OVERSUB_ORIG_GPU_STATE = gpu_state


def gpu_state(*args, **kwargs):
    rows = _OVERSUB_ORIG_GPU_STATE(*args, **kwargs)
    devs = _OVERSUB_ACTIVE_DEVS or os.environ.get("CUDA_VISIBLE_DEVICES")
    if rows and devs:
        want = {int(x) for x in devs.split(",") if x.strip().isdigit()}
        if want:
            return [g for g in rows if g.get("index") in want]
    return rows
'''


def patch_file(src: Path, dst: Path) -> None:
    text = src.read_text(encoding="utf-8")
    m = GPULOCK_RE.search(text)
    if not m:
        raise ValueError(f"Could not find `class GpuLock:` in {src}")
    patched = text[:m.start()] + LEASE_HELPER + text[m.end():]
    if "def gpu_state(" in patched:
        patched = patched.rstrip() + "\n" + GPU_STATE_FILTER
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(patched, encoding="utf-8")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} <src_bench.py> <dst_bench.py>")
    patch_file(Path(sys.argv[1]), Path(sys.argv[2]))


if __name__ == "__main__":
    main()
