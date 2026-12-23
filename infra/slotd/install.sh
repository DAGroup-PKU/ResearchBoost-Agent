#!/bin/bash
# install.sh [config.json]: install slotd into /opt/slotd as a systemd service and link slotctl into /usr/local/bin.
# Re-running upgrades in place without killing running jobs (KillMode=process).
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
cfg=${1:-"$src/config.example.json"}
[ "$(id -u)" = 0 ] || { echo "run as root (e.g. sudo bash $0 $cfg)" >&2; exit 1; }

PY=""
for cand in /usr/bin/python3.12 /usr/bin/python3.11 /usr/bin/python3.10 "$(command -v python3 || true)"; do
  if [ -n "$cand" ] && [ -x "$cand" ] && "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$cand"
    break
  fi
done
[ -n "$PY" ] || { echo "Python >= 3.10 is required" >&2; exit 1; }

mkdir -p /opt/slotd
install -m 755 "$src/slotd.py" "$src/runner.py" "$src/slotctl" /opt/slotd/
sed -i "1s|^#!.*|#!$PY|" /opt/slotd/slotctl
install -m 644 "$cfg" /opt/slotd/config.json
"$PY" - "$PY" <<'PY'
import json, sys
p = "/opt/slotd/config.json"
d = json.load(open(p))
d.setdefault("python", sys.argv[1])
json.dump(d, open(p, "w"), indent=2)
PY

# Auto-switch to cgroup_mode=none on cgroup v2 hosts (where /sys/fs/cgroup/cpuset does not exist)
if [ ! -d /sys/fs/cgroup/cpuset ]; then
  "$PY" - <<'PY'
import json
p = "/opt/slotd/config.json"
d = json.load(open(p))
if d.get("cgroup_mode", "v1") == "v1":
    d["cgroup_mode"] = "none"
    d["confine_host"] = False
    d["confine_cgroups"] = []
    json.dump(d, open(p, "w"), indent=2)
    print("Detected cgroup v2: set cgroup_mode=none in /opt/slotd/config.json")
PY
fi

ln -sf /opt/slotd/slotctl /usr/local/bin/slotctl
sed "s|__PYTHON__|$PY|g" "$src/slotd.service" > /etc/systemd/system/slotd.service
chmod 644 /etc/systemd/system/slotd.service
systemctl daemon-reload
systemctl enable slotd.service >/dev/null 2>&1
systemctl restart slotd.service
sleep 2
systemctl --no-pager --lines 0 status slotd.service | head -5
/opt/slotd/slotctl slots
