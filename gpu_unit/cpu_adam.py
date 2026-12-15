"""Measure fused FP32 AdamW throughput under concurrent CPU workers.

Run on the target host with the training job's CPU affinity and OMP thread count.
Uses synthetic tensors only. Measures steady updates separately from initialization.
"""
import argparse
import json
from multiprocessing import get_context
import os
import statistics
import time

import torch


def measure(rank, barrier, samples, args):
    torch.set_num_threads(args.threads)
    params = [torch.full((size,), 0.5) for size in args.sizes]
    for p in params:
        p.grad = torch.full_like(p, 0.125)
    groups = [[p] for p in params] if args.per_param else [params]
    optimizers = [torch.optim.AdamW(group, lr=0.001, fused=True) for group in groups]
    for opt in optimizers:
        opt.step()
    for i in range(args.steps):
        barrier.wait(timeout=120)
        start = time.perf_counter_ns()
        for opt in optimizers:
            opt.step()
        samples[rank * args.steps + i] = (time.perf_counter_ns() - start) * 1e-9
    assert all(p[0].item() < 0.5 for p in params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", required=True, help="parameter numels per worker")
    parser.add_argument("--steps", type=int, default=7)
    parser.add_argument("--per-param", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.threads, args.steps, *args.sizes) < 1:
        parser.error("counts must be positive")
    ctx = get_context("spawn")
    samples = ctx.RawArray("d", args.workers * args.steps)
    barrier = ctx.Barrier(args.workers)
    processes = [ctx.Process(target=measure, args=(rank, barrier, samples, args))
                 for rank in range(args.workers)]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join()
        if any(p.exitcode != 0 for p in processes):
            raise RuntimeError("Calibration worker failed")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
    critical = [max(samples[i::args.steps]) for i in range(args.steps)]
    print(json.dumps(dict(torch_version=torch.__version__, affinity_cpus=len(os.sched_getaffinity(0)),
                          workers=args.workers, threads=args.threads, sizes=args.sizes,
                          per_param=args.per_param, step_max_seconds=critical,
                          seconds_per_gparam=statistics.median(critical) * 1e9 / sum(args.sizes))))


if __name__ == "__main__":
    main()
