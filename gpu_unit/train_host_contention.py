"""Time offload primitives on independent synthetic shards under per-node rank contention."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch


def measure_native(size, copies, barrier):
    from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer
    from transformer_engine.pytorch.optimizers import FusedAdam
    from train_ddp_resident import host_phases

    weights = list(torch.ones((copies, size), dtype=torch.bfloat16, device="cuda").unbind())
    grads = torch.ones((copies, size), device="cuda")
    for weight, grad in zip(weights, grads.unbind()):
        weight.decoupled_grad = grad
    optimizer = HybridDeviceOptimizer(weights, lr=1e-5, betas=(0.9, 0.98), weight_decay=.1,
                                      offload_fraction=1, overlap_cpu_optimizer_d2h_h2d=True,
                                      param_update_in_fp32=True, cpu_optimizer_cls=torch.optim.AdamW,
                                      gpu_optimizer_cls=FusedAdam, fused=True)
    optimizer.step()
    measurements = [host_phases(optimizer, barrier) for _ in range(3)]
    names = ("cuda_to_cpu", "cpu_to_cuda", "adam", "event_wait")
    for result in measurements:
        assert all(result["calls"][name] == copies for name in names)
    times = {name: median(m["milliseconds"][name] for m in measurements) * 1000 / copies for name in names}
    times["total"] = median(m["wall_ms"] for m in measurements) * 1000 / copies
    return times


def worker(rank, workers, core_sets, barrier, working_set_gib, native):
    os.sched_setaffinity(0, core_sets[rank])
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    # A rotating working set larger than the socket's LLC. Gradients are pinned;
    # the historical optimizer's FP32 host master parameters are pageable.
    records = []
    for size in (2**20, 3 * 2**20, 6 * 2**20):
        copies = max(8, int(working_set_gib * 2**30) // (16 * size))
        if native:
            times = measure_native(size, copies, barrier)
            records.append(dict(elements=size, shards=copies, host_bytes=16*size*copies, host_us=times))
            continue
        masters = [torch.nn.Parameter(torch.ones(size)) for _ in range(copies)]
        weights = [torch.zeros(size, device="cuda", dtype=torch.bfloat16) for _ in masters]
        grads = [torch.ones(size, device="cuda") for _ in masters]
        updates = [torch.optim.AdamW([p], fused=True) for p in masters]
        for p, update in zip(masters, updates):
            p.grad = torch.ones_like(p, pin_memory=True)
            update.step()
        times = []
        for step in range(7):
            torch.cuda.synchronize()
            barrier.wait(timeout=120)
            start = perf_counter_ns()
            for p, grad in zip(masters, grads):
                p.grad.copy_(grad, non_blocking=True)
            torch.cuda.synchronize()
            copied = perf_counter_ns()
            cpu_ns = copy_ns = 0
            for update, p, weight in zip(updates, masters, weights):
                begin = perf_counter_ns()
                update.step()
                updated = perf_counter_ns()
                weight.copy_(p.detach(), non_blocking=True)
                cpu_ns += updated - begin
                copy_ns += perf_counter_ns() - updated
            torch.cuda.synchronize()
            end = perf_counter_ns()
            if step >= 2:
                times.append([(copied-start)/copies, cpu_ns/copies, copy_ns/copies, (end-start)/copies])
        assert all(float(w[0]) < 1 for w in weights)
        records.append(dict(elements=size, shards=copies, host_bytes=16*size*copies, us={k: median(col)/1000 for k,col in zip(
            ("d2h_fp32", "cpu", "h2d_submit", "total"),zip(*times))}))
    print(json.dumps(dict(workers=workers, rank=rank, device=torch.cuda.get_device_name(), rows=records)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--working-set-gib", type=float, default=0.5)
    args = parser.parse_args()
    n = args.workers
    if not 0 < args.working_set_gib <= 64:
        parser.error("Expected a per-rank host working set in (0, 64] GiB")
    if not 1 <= n <= torch.cuda.device_count():
        parser.error("worker count must fit the GPU allocation")
    # Match the scheduler's physical order; do not assign sibling threads to different ranks.
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        sibling = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text()
        cores.setdefault(sibling, []).append(cpu)
    physical = list(cores.values())
    core_sets = [sum(physical[i*len(physical)//n:(i+1)*len(physical)//n], []) for i in range(n)]
    barrier = torch.multiprocessing.get_context("spawn").Barrier(n)
    torch.multiprocessing.spawn(worker, args=(n, core_sets, barrier, args.working_set_gib, args.native), nprocs=n)
