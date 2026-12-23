#!/bin/bash
set -euo pipefail
if [ -n "${GPU_LEASE_SOCK:-}" ]; then
  test -S "$GPU_LEASE_SOCK" || { echo "Missing GPU broker socket" >&2; exit 1; }
  test -s "$OVERSUB_GPU_PROFILE" || { echo "Missing GPU profile" >&2; exit 1; }
  /opt/oversub-v2/shim/install_container_shims.sh
  if [ -x /sbin/ldconfig ] && [ ! -e /usr/local/sbin/ldconfig ]; then
    mkdir -p /usr/local/sbin
    cat > /usr/local/sbin/ldconfig <<'EOF'
#!/bin/bash
set -e
LC_ALL=C /sbin/ldconfig "$@"
SHIM_DIR="${OVERSUB_SHIM_DIR:-/opt/oversub-v2/shim/build}"
if [ -f "$SHIM_DIR/libcuda.so.1" ]; then
  for cdir in /usr/local/cuda*/compat; do
    [ -d "$cdir" ] || continue
    if [ -e "$cdir/libcuda.so.1" ]; then
      ln -sf "$SHIM_DIR/libcuda.so.1" "$cdir/libcuda.so.1"
      ln -sf "$SHIM_DIR/libcuda.so.1" "$cdir/libcuda.so"
    fi
  done
fi
EOF
    chmod 755 /usr/local/sbin/ldconfig
  fi
fi
exec /opt/researchboost/entrypoint.sh "$@"
