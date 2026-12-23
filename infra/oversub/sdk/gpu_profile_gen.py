#!/usr/bin/env python3
"""Generate boot-time `/run/gpu-lease/gpu_profile.json` from host GPU telemetry for zero-lease discovery."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path


def detect_real_lib(candidates: list[str]) -> str:
    for p in candidates:
        if os.path.isfile(p):
            return p
    return candidates[-1]


_CUDA_ATTR_PROBE = r"""
import ctypes, json, sys
pci_bus_id = sys.argv[1]
driver = ctypes.CDLL("libcuda.so.1")
def check(fn, *args):
    rc = getattr(driver, fn)(*args)
    if rc:
        raise RuntimeError(f"{fn} failed for {pci_bus_id} (CUDA error {rc})")
check("cuInit", 0)
device = ctypes.c_int()
domain, bus, slot = pci_bus_id.split(":")
address = f"{int(domain, 16):04x}:{bus}:{slot}"
check("cuDeviceGetByPCIBusId", ctypes.byref(device), address.encode("ascii"))
version = ctypes.c_int()
check("cuDriverGetVersion", ctypes.byref(version))
attrs = {"cuda_driver_version": version.value}
for key, attr in (("compute_major", 75), ("compute_minor", 76),
                  ("multi_processor_count", 16), ("bus_width_bits", 37), ("l2_cache_bytes", 38)):
    val = ctypes.c_int()
    check("cuDeviceGetAttribute", ctypes.byref(val), attr, device)
    attrs[key] = val.value
print(json.dumps(attrs))
"""


def cuda_attributes(pci_bus_id: str) -> dict[str, int]:
    """Read CUDA's own device attributes in a clean short-lived subprocess without CUDA_VISIBLE_DEVICES filtering."""
    clean_env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "LD_PRELOAD")}
    r = subprocess.run(
        [sys.executable, "-I", "-c", _CUDA_ATTR_PROBE, pci_bus_id],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"cuda_attributes probe failed for {pci_bus_id}: {(r.stderr or r.stdout).strip()[-400:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def query_profile(logical_gpus: int, host_gpu: int = 0, *, dry_run: bool = False) -> dict:
    cmd = [
        "nvidia-smi", "-i", str(host_gpu),
        "--query-gpu=name,driver_version,memory.total,pci.bus_id,clocks.max.sm,clocks.max.mem,power.limit",
        "--format=csv,noheader,nounits",
    ]
    if dry_run:
        name, driver_ver, mem_mib = "NVIDIA H200", "570.148.08", 143771
        sm_mhz, mem_mhz, power_w = 2520, 1800, 350.0
        attributes = dict(cuda_driver_version=12080, compute_major=9, compute_minor=0, multi_processor_count=132,
                          bus_width_bits=6144, l2_cache_bytes=60 * 1024 * 1024)
    else:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        parts = [p.strip() for p in r.stdout.partition("\n")[0].split(",")]
        if r.returncode != 0 or len(parts) < 7:
            raise RuntimeError(f"Missing nvidia-smi profile for GPU {host_gpu}")
        name, driver_ver = parts[:2]
        mem_mib = int(float(parts[2]))
        attributes = cuda_attributes(parts[3])
        sm_mhz = int(float(parts[4])) if parts[4] not in ("N/A", "[N/A]", "") else 2520
        mem_mhz = int(float(parts[5])) if parts[5] not in ("N/A", "[N/A]", "") else 1800
        power_w = float(parts[6]) if parts[6] not in ("N/A", "[N/A]", "") else 350.0

    real_libcuda = detect_real_lib([
        "/usr/local/cuda-13.0/compat/libcuda.so.1",
        "/usr/local/cuda/compat/libcuda.so.1",
        f"/usr/lib/x86_64-linux-gnu/libcuda.so.{driver_ver}",
        f"/lib64/libcuda.so.{driver_ver}",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/lib64/libcuda.so.1",
    ])
    real_libnvml = detect_real_lib([
        f"/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.{driver_ver}",
        f"/lib64/libnvidia-ml.so.{driver_ver}",
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
        "/lib64/libnvidia-ml.so.1",
    ])

    return {
        "logical_gpu_count": int(logical_gpus),
        "name": name,
        "driver_version": driver_ver,
        "total_mem_bytes": int(mem_mib) * 1024 * 1024,
        **attributes,
        "clock_rate_khz": sm_mhz * 1000,
        "mem_clock_rate_khz": mem_mhz * 1000,
        "power_limit_mw": int(power_w * 1000),
        "real_libcuda_path": real_libcuda,
        "real_libnvml_path": real_libnvml,
        "virtual_pci_bus_ids": [f"00000000:{0x10 + i:02X}:00.0" for i in range(int(logical_gpus))],
        "virtual_uuids": [f"GPU-00000000-0000-0000-0000-0000000000{i:02d}" for i in range(int(logical_gpus))],
    }


def check_pool(profile, other_gpus):
    """A zero-lease profile must describe every possible physical grant."""
    fields = ("name", "compute_major", "compute_minor", "total_mem_bytes")
    for index in other_gpus:
        other = query_profile(1, index)
        if any(profile[k] != other[k] for k in fields):
            raise ValueError(f"GPU {index} does not match the pool's model, capability or memory")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, required=True, help="Logical GPU count W in {1,2,4}")
    ap.add_argument("--host-gpu", type=int, default=0)
    ap.add_argument("--check-gpu", action="append", type=int, default=[],
                    help="additional host GPU to validate against the sample (repeatable)")
    ap.add_argument("--real-libcuda", default=None)
    ap.add_argument("--real-libnvml", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="allow a synthetic profile for offline tests")
    a = ap.parse_args()

    prof = query_profile(a.gpus, a.host_gpu, dry_run=a.dry_run)
    if not a.dry_run:
        check_pool(prof, a.check_gpu)
    if a.real_libcuda:
        prof["real_libcuda_path"] = a.real_libcuda
    if a.real_libnvml:
        prof["real_libnvml_path"] = a.real_libnvml

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prof, indent=2) + "\n")
    os.chmod(out, 0o644)


if __name__ == "__main__":
    main()
