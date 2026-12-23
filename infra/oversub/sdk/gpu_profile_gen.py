#!/usr/bin/env python3
"""Generate boot-time `/run/gpu-lease/gpu_profile.json` from host GPU telemetry for zero-lease discovery."""
import argparse
import json
import os
import subprocess
from pathlib import Path


def detect_real_lib(candidates: list[str]) -> str:
    for p in candidates:
        if os.path.isfile(p):
            return p
    return candidates[-1]


def query_profile(logical_gpus: int, host_gpu: int = 0, *, dry_run: bool = False) -> dict:
    cmd = [
        "nvidia-smi", "-i", str(host_gpu),
        "--query-gpu=name,driver_version,memory.total,compute_cap,pci.bus_id,clocks.max.sm,clocks.max.mem,power.limit",
        "--format=csv,noheader,nounits",
    ]
    name = "NVIDIA H200"
    driver_ver = "570.148.08"
    mem_mib = 143771
    cc_maj, cc_min = 9, 0
    sm_mhz, mem_mhz = 2520, 1800
    power_w = 350.0
    if not dry_run:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if r.returncode != 0 or len(r.stdout.partition("\n")[0].split(",")) < 8:
            raise RuntimeError(f"Missing nvidia-smi profile for GPU {host_gpu}")
        if r.returncode == 0 and r.stdout.strip():
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 8:
                name = parts[0]
                driver_ver = parts[1]
                mem_mib = int(float(parts[2]))
                cc_s = parts[3].split(".")
                cc_maj, cc_min = int(cc_s[0]), int(cc_s[1]) if len(cc_s) > 1 else 0
                sm_mhz = int(float(parts[5])) if parts[5] not in ("N/A", "[N/A]", "") else 2520
                mem_mhz = int(float(parts[6])) if parts[6] not in ("N/A", "[N/A]", "") else 1800
                power_w = float(parts[7]) if parts[7] not in ("N/A", "[N/A]", "") else 350.0

    # Query CUDA driver version if possible
    cuda_driver_version = 12080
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
        "cuda_driver_version": cuda_driver_version,
        "total_mem_bytes": int(mem_mib) * 1024 * 1024,
        "compute_major": cc_maj,
        "compute_minor": cc_min,
        "multi_processor_count": 142,
        "clock_rate_khz": sm_mhz * 1000,
        "mem_clock_rate_khz": mem_mhz * 1000,
        "bus_width_bits": 384,
        "l2_cache_bytes": 96 * 1024 * 1024,
        "power_limit_mw": int(power_w * 1000),
        "real_libcuda_path": real_libcuda,
        "real_libnvml_path": real_libnvml,
        "virtual_pci_bus_ids": [f"00000000:{0x10 + i:02X}:00.0" for i in range(int(logical_gpus))],
        "virtual_uuids": [f"GPU-00000000-0000-0000-0000-0000000000{i:02d}" for i in range(int(logical_gpus))],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, required=True, help="Logical GPU count W in {1,2,4}")
    ap.add_argument("--host-gpu", type=int, default=0)
    ap.add_argument("--real-libcuda", default=None)
    ap.add_argument("--real-libnvml", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="allow a synthetic profile for offline tests")
    a = ap.parse_args()

    prof = query_profile(a.gpus, a.host_gpu, dry_run=a.dry_run)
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
