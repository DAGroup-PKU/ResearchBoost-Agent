#!/bin/bash
set -euo pipefail
mkdir -p /var/log/researchboost /run/researchboost
rm -f /run/researchboost-ready /run/.researchboost-ready.tmp
# /tmp is the trial's scratch directory (<scratch root>/<subdir> on the host).
# Start empty so nothing from an earlier trial leaks into this one.
find /tmp -mindepth 1 -delete
chown root:root /tmp
chmod 1777 /tmp

# The agent has internet access; the container must start with zero credentials.
/usr/bin/python3 -I /opt/researchboost/no_credentials.py

# Root-only preparation runs before Harbor's healthcheck declares the container ready.
if ! /opt/lingbot-env/bin/python /opt/researchboost/bootstrap.py > /var/log/researchboost/prepare.log 2>&1; then
    chmod 644 /var/log/researchboost/prepare.log
    echo "lingbot_video_moe preparation failed; last lines of /var/log/researchboost/prepare.log:" >&2
    tail -n 200 /var/log/researchboost/prepare.log >&2
    exit 1
fi

# Harden Harbor's pre-mounted /logs/verifier against agent tampering before handing off to agent.
if [ -L /logs/verifier ]; then
    echo "Refusing symlink /logs/verifier" >&2
    exit 1
fi
if [ -d /logs/verifier ]; then
    chown root:root /logs/verifier
    chmod 0755 /logs/verifier
    test "$(stat -c '%u' /logs/verifier)" = "0"
fi
chmod -R go-w,a+rX /opt/researchboost/ws
chmod 644 /var/log/researchboost/prepare.log
touch /run/.researchboost-ready.tmp
mv -f /run/.researchboost-ready.tmp /run/researchboost-ready
exec "$@"
