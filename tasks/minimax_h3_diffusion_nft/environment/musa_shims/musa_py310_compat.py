"""Python 3.10 -> 3.11+ stdlib compatibility shim and Ray MUSA device bridge for MTT S5000.

Loaded automatically via `zz_musa_py310_compat.pth` in the training virtualenv's site-packages
(avoiding Debian/Ubuntu's `/usr/lib/python3.10/sitecustomize.py` shadowing).
"""
import datetime as _dt
import enum as _enum
import os as _os
import sys as _sys
import typing as _typing

# 0. Bridge Ray's CUDA_VISIBLE_DEVICES to MUSA_VISIBLE_DEVICES before torch_musa initializes.
if not _os.environ.get("MUSA_VISIBLE_DEVICES") and _os.environ.get("CUDA_VISIBLE_DEVICES"):
    _os.environ["MUSA_VISIBLE_DEVICES"] = _os.environ["CUDA_VISIBLE_DEVICES"]

# During early venv .pth execution, /usr/local/lib/python3.10/dist-packages (which holds
# system-site-packages like typing_extensions and tomli) has not been appended to sys.path yet.
_sys_dist = "/usr/local/lib/python3.10/dist-packages"
_added_dist = False
if _sys_dist not in _sys.path and _os.path.isdir(_sys_dist):
    _sys.path.append(_sys_dist)
    _added_dist = True

# 1. typing backports from typing_extensions (Python 3.10 compatibility for verl-omni / vllm-omni / peft).
try:
    import typing_extensions as _te

    for _name in (
        "Self",
        "Never",
        "LiteralString",
        "NotRequired",
        "Required",
        "Unpack",
        "assert_never",
        "assert_type",
        "dataclass_transform",
        "overload",
        "override",
        "reveal_type",
        "TypeVarTuple",
    ):
        if not hasattr(_typing, _name) and hasattr(_te, _name):
            setattr(_typing, _name, getattr(_te, _name))
except Exception:
    pass

# 2. enum.StrEnum backport.
if not hasattr(_enum, "StrEnum"):
    class StrEnum(str, _enum.Enum):
        def __str__(self) -> str:
            return str(self.value)

        def _generate_next_value_(name, start, count, last_values):
            return name.lower()

    _enum.StrEnum = StrEnum

# 3. tomllib -> tomli backport.
if "tomllib" not in _sys.modules:
    try:
        import tomli as _tomli

        _sys.modules["tomllib"] = _tomli
    except Exception:
        pass

# 4. datetime.UTC backport.
if not hasattr(_dt, "UTC"):
    _dt.UTC = _dt.timezone.utc

# Restore original sys.path so site.py appends system dist-packages in its standard order.
if _added_dist and _sys_dist in _sys.path:
    _sys.path.remove(_sys_dist)
