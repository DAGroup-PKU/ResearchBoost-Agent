#!/bin/bash
# Install Bench-Service v2 transparent interception stack inside an oversub container.
# Run as root during container startup (entry.sh) AFTER nvidia-container-toolkit mounts drivers
# and AFTER any 000-cuda-compat.conf setup!
set -euo pipefail

SHIM_DIR="${OVERSUB_SHIM_DIR:-/opt/oversub-v2/shim/build}"
SDK_DIR="${OVERSUB_SDK_DIR:-/opt/oversub-v2/sdk}"
PROFILE_JSON="${OVERSUB_GPU_PROFILE:-/run/gpu-lease/gpu_profile.json}"

if [ ! -f "$SHIM_DIR/libcuda.so.1" ] || [ ! -f "$SHIM_DIR/libnvidia-ml.so.1" ] || [ ! -f "$SHIM_DIR/liboversub_flock.so" ]; then
  echo "install_container_shims: missing compiled shim libraries in $SHIM_DIR" >&2
  exit 1
fi

# 1. Pick the NEWEST real versioned libcuda.so.<ver> across host driver & CUDA forward-compat dirs
#    (matches entry.sh's newer_compat rule: CUDA 13 uses 580.x compat; CUDA 12 uses host 570.148,
#     NEVER an older 570.124 compat library that causes CUDA error 803!)
REAL_CUDA=""
BEST_VER=""
for p in /usr/lib/x86_64-linux-gnu/libcuda.so.[0-9]*.* /lib64/libcuda.so.[0-9]*.* /usr/local/cuda*/compat/libcuda.so.[0-9]*.*; do
  [ -f "$p" ] && [ ! -L "$p" ] || continue
  ver="${p##*libcuda.so.}"
  if [ -z "$BEST_VER" ] || [ "$(printf '%s\n%s\n' "$BEST_VER" "$ver" | sort -V | tail -n 1)" = "$ver" ]; then
    BEST_VER="$ver"
    REAL_CUDA="$p"
  fi
done

REAL_NVML=""
for p in /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.[0-9]*.* /lib64/libnvidia-ml.so.[0-9]*.*; do
  [ -f "$p" ] && [ ! -L "$p" ] || continue
  REAL_NVML="$p"
  break
done

CUDA_DRV_VER=""
if [ -f "$PROFILE_JSON" ]; then
  PY_PROBE="$(command -v python3 || command -v python || true)"
  if [ -n "$PY_PROBE" ]; then
    CUDA_DRV_VER=$("$PY_PROBE" -c 'import json,sys; d=json.load(open(sys.argv[1])); v=int(d.get("cuda_driver_version") or 0); print(v if v>0 else "")' "$PROFILE_JSON" 2>/dev/null || true)
  fi
fi
if [ -z "$CUDA_DRV_VER" ]; then
  CUDA_DRV_VER=12080
  case "$BEST_VER" in
    580.*|585.*|590.*) CUDA_DRV_VER=13000 ;;
  esac
fi

# Persist resolved private versioned driver paths for oversub_client.c (survives env -i!)
{
  [ -n "$REAL_CUDA" ] && echo "real_libcuda=$REAL_CUDA"
  [ -n "$REAL_NVML" ] && echo "real_libnvml=$REAL_NVML"
  echo "cuda_driver_version=$CUDA_DRV_VER"
} > /etc/oversub-real-libs.conf
chmod 644 /etc/oversub-real-libs.conf

# Also update /run/gpu-lease/gpu_profile.json if writable (keeping real versioned paths)
if [ -f "$PROFILE_JSON" ] && [ -w "$PROFILE_JSON" ]; then
  PY="$(command -v python3 || command -v python || true)"
  if [ -n "$PY" ]; then
    "$PY" - "$PROFILE_JSON" "$REAL_CUDA" "$REAL_NVML" "$CUDA_DRV_VER" <<'PY'
import json, sys
p, rc, rn, cdv = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
d = json.loads(open(p).read())
if rc: d["real_libcuda_path"] = rc
if rn: d["real_libnvml_path"] = rn
d["cuda_driver_version"] = cdv
open(p, "w").write(json.dumps(d, indent=2) + "\n")
PY
  fi
fi

# 2. Install /etc/ld.so.conf.d/00-oversub.conf ahead of 000-cuda-compat.conf (LC_ALL=C ensures '-' < '0')
#    Run ldconfig BEFORE redirecting compat libcuda.so.1 symlinks so ldconfig does not rewrite them back!
echo "$SHIM_DIR" > /etc/ld.so.conf.d/00-oversub.conf
case "$REAL_CUDA" in
  /usr/local/cuda*/compat/*)
    compat_dir="$(dirname "$REAL_CUDA")"
    echo "$compat_dir" > /etc/ld.so.conf.d/001-cuda-compat.conf
    ;;
esac
LC_ALL=C ldconfig

# 3. Intercept LD_LIBRARY_PATH=/usr/local/cuda*/compat directories by redirecting compat
#    libcuda.so.1 symlinks to our wrapper (preserving the real versioned libcuda.so.<ver> file!)
for cdir in /usr/local/cuda*/compat; do
  [ -d "$cdir" ] || continue
  if [ -e "$cdir/libcuda.so.1" ]; then
    ln -sf "$SHIM_DIR/libcuda.so.1" "$cdir/libcuda.so.1"
    ln -sf "$SHIM_DIR/libcuda.so.1" "$cdir/libcuda.so"
  fi
done

# 4. Install tiny flock()-only bridge via /etc/ld.so.preload (idempotent)
touch /etc/ld.so.preload
if ! grep -qxF "$SHIM_DIR/liboversub_flock.so" /etc/ld.so.preload; then
  echo "$SHIM_DIR/liboversub_flock.so" >> /etc/ld.so.preload
fi

# 5. Install thin nsys / ncu profiler wrappers into /usr/local/bin AND wrap /usr/local/cuda/bin/{ncu,nsys}
for prof in nsys ncu; do
  if [ -x "$SDK_DIR/wrappers/$prof" ]; then
    ln -sf "$SDK_DIR/wrappers/$prof" "/usr/local/bin/$prof"
    if [ -x "/usr/local/cuda/bin/$prof" ] && [ ! -L "/usr/local/cuda/bin/$prof" ] && [ ! -e "/usr/local/cuda/bin/${prof}.real" ]; then
      mv "/usr/local/cuda/bin/$prof" "/usr/local/cuda/bin/${prof}.real"
      ln -sf "$SDK_DIR/wrappers/$prof" "/usr/local/cuda/bin/$prof"
    fi
  fi
done

# 6. Verify ldconfig ordering places 00-oversub.conf FIRST for libcuda.so.1 and libnvidia-ml.so.1
#    (Consume full ldconfig -p stream in awk so set -o pipefail never triggers SIGPIPE 141)
first_cuda=$(ldconfig -p | awk '!f && /libcuda\.so\.1 \(libc6,x86-64\)/{f=$NF} END{print f}')
first_nvml=$(ldconfig -p | awk '!f && /libnvidia-ml\.so\.1 \(libc6,x86-64\)/{f=$NF} END{print f}')
if [ "$first_cuda" != "$SHIM_DIR/libcuda.so.1" ] || [ "$first_nvml" != "$SHIM_DIR/libnvidia-ml.so.1" ]; then
  echo "install_container_shims: ldconfig ordering verification FAILED (cuda=$first_cuda nvml=$first_nvml)" >&2
  exit 1
fi
echo "install_container_shims: OK (cuda=$first_cuda real_cuda=$REAL_CUDA drv=$CUDA_DRV_VER nvml=$first_nvml)"
