#!/bin/bash
set -euo pipefail
mkdir -p /var/log/researchboost
# /tmp is the trial's scratch directory: start empty so nothing from an earlier trial persists.
find /tmp -mindepth 1 -delete
chmod 1777 /tmp
# The agent has internet access; ensure the container holds no credentials.
/usr/bin/python3 -I /opt/researchboost/no_credentials.py
# Root-only preparation completes before Harbor's readiness check enables the agent.
if ! /opt/minimax-h3-env/bin/python /opt/researchboost/bootstrap.py > /var/log/researchboost/prepare.log 2>&1; then
    chmod 644 /var/log/researchboost/prepare.log
    echo "minimax_h3_diffusion_nft preparation failed; last lines of /var/log/researchboost/prepare.log:" >&2
    tail -n 200 /var/log/researchboost/prepare.log >&2
    exit 1
fi
chmod -R a+rX /opt/researchboost/ws
chmod 644 /var/log/researchboost/prepare.log
touch /run/researchboost-ready
exec "$@"
