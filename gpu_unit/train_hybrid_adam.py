"""Measure the transfers and AdamW calls used by archived hybrid optimizer steps."""
import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch


def latency(call, cuda, prepare=None):
    times = []
    host_times = []
    for i in range(9):
        if prepare is not None:
            prepare()
        if cuda:
            torch.cuda.synchronize()
        begin = perf_counter()
        call()
        submitted = perf_counter()
        if cuda:
            torch.cuda.synchronize()
        if i >= 3:
            host_times.append((submitted - begin) * 1e6)
            times.append((perf_counter() - begin) * 1e6)
    return median(times), median(host_times)


def primitives(n):
    host = torch.ones(n, dtype=torch.float32, pin_memory=True)
    acc = torch.ones(n, dtype=torch.float32, device="cuda")
    weight = torch.ones(n, dtype=torch.bfloat16, device="cuda")
    master = torch.ones(n, dtype=torch.bfloat16, pin_memory=True).detach().clone().float()
    values = {}
    host_us = {}
    for name, dst, src in (("d2h", host, weight), ("d2h_fp32", host, acc), ("h2d", weight, master), ("cast", weight, acc)):
        values[name], host_us[name] = latency(lambda: dst.copy_(src, non_blocking=True), True)
    values["grad_cast"], host_us["grad_cast"] = latency(lambda: weight.float(), True)
    for device in ("cpu", "cuda"):
        p = torch.nn.Parameter(host if device == "cpu" else acc)
        p.grad = torch.ones_like(p)
        opt = torch.optim.AdamW([p], fused=True)
        values[device], host_us[device] = latency(opt.step, device == "cuda")
    return dict(elements=n, us=values, host_us=host_us, master_pinned=master.is_pinned())


def cold_host_primitives(sizes):
    cpu = min(os.sched_getaffinity(0))
    cache = Path(f"/sys/devices/system/cpu/cpu{cpu}/cache")
    l3, = (index for index in cache.glob("index*") if (index / "level").read_text().strip() == "3")
    size = (l3 / "size").read_text().strip()
    cache_bytes = int(size[:-1]) * {"K": 1024, "M": 1024**2}[size[-1]]
    eviction = torch.zeros(2 * cache_bytes // 4)
    def evict():
        eviction.add_(1)
    rows = []
    for n in sizes:
        p = torch.nn.Parameter(torch.ones(n))
        p.grad = torch.ones(n, pin_memory=True)
        opt = torch.optim.AdamW([p], fused=True)
        gpu = torch.empty(n, device="cuda", dtype=torch.bfloat16)
        cpu, cpu_host = latency(opt.step, False, evict)
        def update_after_eviction():
            evict()
            opt.step()
        h2d, h2d_host = latency(lambda: gpu.copy_(p.detach(), non_blocking=True), True, update_after_eviction)
        rows.append(dict(elements=n, us=dict(cpu=cpu, h2d=h2d), host_us=dict(cpu=cpu_host, h2d=h2d_host)))
    return dict(cache_bytes=cache_bytes, primitives=rows)


def copy_peaks():
    records = []
    for src_device, dst_device in (("cpu", "cuda"), ("cuda", "cpu")):
        for src_dtype, dst_dtype in ((torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32),
                                     (torch.float32, torch.float32)):
            for count in (524288, 4194304):
                src = torch.ones(count, device=src_device, dtype=src_dtype, pin_memory=src_device == "cpu")
                dst = torch.empty(count, device=dst_device, dtype=dst_dtype, pin_memory=dst_device == "cpu")
                for nonblocking in (False, True):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    before = torch.cuda.memory_allocated()
                    dst.copy_(src, non_blocking=nonblocking)
                    torch.cuda.synchronize()
                    extra = torch.cuda.max_memory_allocated() - before
                    assert dst[0].item() == 1
                    records.append(dict(source=src_device, target=dst_device, src_dtype=str(src_dtype),
                                        dst_dtype=str(dst_dtype), elements=count,
                                        nonblocking=nonblocking, extra_peak_bytes=extra))
    return records


def native(cls, sizes, fraction, overlap, gradient_dtype):
    params = [torch.nn.Parameter(torch.ones(n, device="cuda", dtype=torch.bfloat16)) for n in sizes]
    opt = cls(params, offload_fraction=fraction, param_update_in_fp32=True,
              overlap_cpu_optimizer_d2h_h2d=overlap, cpu_optimizer_cls=torch.optim.AdamW,
              gpu_optimizer_cls=torch.optim.AdamW, lr=.01, fused=True)
    for p in params:
        p.decoupled_grad = torch.ones_like(p, dtype=gradient_dtype)
    us, host_us = latency(opt.step, True)
    if not all(.85 < float(p[0].detach()) < 1 for p in params):
        raise ValueError("Optimizer did not update each shard")
    gc.collect()
    torch.cuda.synchronize()
    peaks, changes = [], []
    for _ in range(3):
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        opt.step()
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - before)
        changes.append(torch.cuda.memory_allocated() - before)
    if min(peaks) < 0 or any(changes):
        raise ValueError(f"Optimizer steady storage changed: peaks={peaks}, deltas={changes}")
    peak, change = median(peaks), median(changes)
    return dict(sizes=sizes, gradient_dtype=str(gradient_dtype), offload_fraction=fraction, overlap=overlap,
                extra_peak_bytes=peak, live_change_bytes=change, peak_samples=peaks, us=us, host_us=host_us,
                master_pinned=[p.is_pinned() for p in opt.cpu_copys_map_gpu_param])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--extra-sizes", type=int, nargs="+", help="Measure only these primitive sizes")
    parser.add_argument("--cold-host", action="store_true")
    parser.add_argument("--controls-only", action="store_true")
    parser.add_argument("--copy-peaks", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.copy_peaks:
        print(json.dumps(copy_peaks()))
        raise SystemExit(0)
    spec = importlib.util.spec_from_file_location("original", args.source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sizes = args.extra_sizes or (1, 1024, 32768, 262144, 1048576, 3145728, 6291456, 16777216, 33554432)
    if args.cold_host:
        print(json.dumps(cold_host_primitives(sizes)), flush=True)
        raise SystemExit(0)
    measured = [] if args.controls_only else [primitives(n) for n in sizes]
    controls = [] if args.extra_sizes else [native(module.HybridDeviceOptimizer, [4194304,2097152,3145728,524288], f, overlap, dtype)
                for dtype in (torch.bfloat16, torch.float32) for f in (0,.5,1) for overlap in (False,True)]
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), threads=1,
                          primitives=measured, controls=controls)), flush=True)
