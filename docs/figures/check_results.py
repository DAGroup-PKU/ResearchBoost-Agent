#!/usr/bin/env python3
"""Verify that cases/*.yaml is valid and every generated results file matches it.

Kept at docs/figures/check_results.py for backwards compatibility with existing scripts and docs.
Delegates to scripts/build_results.py --check.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    cmd = [sys.executable, str(ROOT / "scripts/build_results.py"), "--check", *sys.argv[1:]]
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
