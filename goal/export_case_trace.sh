#!/bin/bash
# One-command exporter for ResearchBoost-Agent case submission artifacts.
#
# Usage:
#   WORK=/path/to/work goal/export_case_trace.sh <task> [--out <dir>] [--tarball <file.tar.gz|none>]
#   goal/export_case_trace.sh /path/to/work/<task> [options...]
#
# Collects ws/WORK_LOG.md, SUPERVISOR.md, clawo-final/latest/check.json, judge.sha256,
# and session JSONL traces from home/.{codex,claude,gemini}, strips all tokens/credentials
# and host paths, generates structured trace.json (rba-trace@1) + TRACE.md, compresses
# sanitized session JSONLs for GitHub upload, and creates a .tar.gz archive.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
exec python3 "$HERE/export_case_trace.py" "$@"
