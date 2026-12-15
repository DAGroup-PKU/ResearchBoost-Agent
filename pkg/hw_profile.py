"""Hardware profile: pkg/cost.json + pkg/io.json, overlaid by a fitted profile (gpu_unit/fit.py output).

EMU_PROFILE=<path>  use that profile;  EMU_PROFILE=old  use the original tables only;  unset: pkg/hw/default.json if present.
"""
import json
import os
from pathlib import Path

H = Path(__file__).resolve().parent


def _merge(dst, src):
    for k, v in src.items():
        if k == "comm" and isinstance(dst.get(k), dict):
            dst[k].update(v)   # per op: ops the profile did not measure (all_to_all, p2p_ring) keep the original table
        elif isinstance(v, dict) and isinstance(dst.get(k), dict):
            _merge(dst[k], v)
        else:
            dst[k] = v


def load():
    C = json.load(open(H / "cost.json")); IO = json.load(open(H / "io.json"))
    p = os.environ.get("EMU_PROFILE", "")
    path = None if p == "old" else Path(p).resolve() if p else (H / "hw" / "default.json")
    prof = json.load(open(path)) if path and path.exists() else None
    if prof:
        _merge(C, prof.get("cost", {})); _merge(IO, prof.get("io", {}))
    return C, IO, (str(path) if prof else "old")


C, IO, NAME = load()
