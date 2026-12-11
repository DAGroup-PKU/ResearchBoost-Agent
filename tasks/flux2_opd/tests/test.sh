#!/bin/bash
set -euo pipefail
# Reset PATH so root verification never resolves commands through agent-writable directories.
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
unset PYTHONPATH PYTHONSTARTUP PYTHONHOME LD_PRELOAD LD_LIBRARY_PATH || true
# Harbor uploads this directory into the task container after the agent finishes.
exec /usr/bin/python3 -I /tests/verify.py
