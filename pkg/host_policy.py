"""Compile and run trusted scalar C++ controls from the archived GPU code."""
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


@lru_cache(maxsize=4)
def _build(program):
    directory = TemporaryDirectory()
    path = Path(directory.name)
    (path / "policy.cpp").write_text(program)
    subprocess.run(["c++", "-std=c++17", "-O2", str(path / "policy.cpp"), "-o", str(path / "policy")],
                   check=True, capture_output=True, timeout=60)
    return directory


def run_trusted(program, inputs):
    binary = Path(_build(program).name) / "policy"
    return subprocess.run([str(binary)], input=inputs, text=True, capture_output=True,
                          check=True, timeout=5).stdout
