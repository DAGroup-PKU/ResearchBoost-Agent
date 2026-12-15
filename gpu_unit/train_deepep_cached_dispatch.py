"""Calibrate DeepEP cached-handle dispatch vs uncached dispatch, combine clone, and pinned offload on 8x SM90."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
import torch.distributed as dist
from deep_ep.utils import EventHandle, EventOverlap
from megatron.core.transformer.moe.fused_a2a import get_buffer, get_hidden_bytes, set_deepep_num_sms

from megatron_router import cpu_router, synthetic_route_lookup, training_router
from routing_workload import route_digest


def measure_dispatch_pair(ids, hidden, probs, group, warmup=2, iters=6):
    buffer = get_buffer(group, get_hidden_bytes(hidden))
    # First run uncached + cached once to verify exact numerical equivalence and grab handle.
    dist.barrier(group=group)
    prev = EventOverlap(EventHandle())
    nt_rank, nt_rdma, nt_exp, is_tok, ev = buffer.get_dispatch_layout(
        ids, 256, previous_event=prev, async_finish=True, allocate_on_comm_stream=True
    )
    rx_ref, _, _, _, handle, after = buffer.dispatch(
        hidden,
        topk_idx=ids,
        topk_weights=probs,
        num_tokens_per_rank=nt_rank,
        num_tokens_per_rdma_rank=nt_rdma,
        is_token_in_rank=is_tok,
        num_tokens_per_expert=nt_exp,
        previous_event=ev,
        async_finish=True,
        allocate_on_comm_stream=True,
    )
    after.current_stream_wait()

    prev2 = EventOverlap(EventHandle())
    rx_cached, _, _, _, _, after2 = buffer.dispatch(
        hidden,
        handle=handle,
        previous_event=prev2,
        async_finish=True,
        allocate_on_comm_stream=True,
    )
    after2.current_stream_wait()
    torch.cuda.synchronize()
    max_abs_diff = float((rx_ref - rx_cached).abs().max().item())
    received = int(rx_ref.size(0))
    assert max_abs_diff == 0.0, f"Cached dispatch mismatch: {max_abs_diff}"
    del rx_ref, rx_cached

    uncached_samples = []
    cached_samples = []
    for step in range(warmup + iters):
        # Measure uncached dispatch (layout + dispatch + stream wait)
        dist.barrier(group=group)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        p0 = EventOverlap(EventHandle())
        nt_rank, nt_rdma, nt_exp, is_tok, ev = buffer.get_dispatch_layout(
            ids, 256, previous_event=p0, async_finish=True, allocate_on_comm_stream=True
        )
        rx_u, _, _, _, cur_handle, after_u = buffer.dispatch(
            hidden,
            topk_idx=ids,
            topk_weights=probs,
            num_tokens_per_rank=nt_rank,
            num_tokens_per_rdma_rank=nt_rdma,
            is_token_in_rank=is_tok,
            num_tokens_per_expert=nt_exp,
            previous_event=ev,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        after_u.current_stream_wait()
        b.record()
        torch.cuda.synchronize()
        u_us = 1000.0 * a.elapsed_time(b)
        del rx_u

        # Measure cached-handle dispatch (dispatch with handle + stream wait)
        dist.barrier(group=group)
        c, d = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        c.record()
        p1 = EventOverlap(EventHandle())
        rx_c, _, _, _, _, after_c = buffer.dispatch(
            hidden,
            handle=cur_handle,
            previous_event=p1,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        after_c.current_stream_wait()
        d.record()
        torch.cuda.synchronize()
        c_us = 1000.0 * c.elapsed_time(d)
        del rx_c

        if step >= warmup:
            uncached_samples.append(u_us)
            cached_samples.append(c_us)

    u_med = median(uncached_samples)
    c_med = median(cached_samples)
    return dict(
        received=received,
        max_abs_diff=max_abs_diff,
        uncached_us=u_med,
        cached_us=c_med,
        ratio=c_med / u_med,
        uncached_samples_us=uncached_samples,
        cached_samples_us=cached_samples,
    )


def measure_clone_and_offload(rows, width, received_meta=98304, warmup=10, iters=30):
    x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    idx = torch.randint(0, 32, (received_meta, 8), device="cuda", dtype=torch.int64)
    probs = torch.full((received_meta, 8), 0.125, device="cuda", dtype=torch.float32)

    clone_samples = []
    for step in range(warmup + iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        y = x.clone()
        b.record()
        torch.cuda.synchronize()
        del y
        if step >= warmup:
            clone_samples.append(1000.0 * a.elapsed_time(b))

    store_stream = torch.cuda.Stream()
    load_stream = torch.cuda.Stream()
    host_x = torch.empty_like(x, device="cpu", pin_memory=True)
    host_idx = torch.empty_like(idx, device="cpu", pin_memory=True)
    host_probs = torch.empty_like(probs, device="cpu", pin_memory=True)
    d2h_samples = []
    h2d_samples = []
    for step in range(warmup + iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(store_stream):
            a.record(store_stream)
            host_x.copy_(x, non_blocking=True)
            host_idx.copy_(idx, non_blocking=True)
            host_probs.copy_(probs, non_blocking=True)
            b.record(store_stream)
        store_stream.synchronize()
        if step >= warmup:
            d2h_samples.append(1000.0 * a.elapsed_time(b))

        c, d = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(load_stream):
            c.record(load_stream)
            dx = host_x.cuda(non_blocking=True)
            di = host_idx.cuda(non_blocking=True)
            dp = host_probs.cuda(non_blocking=True)
            d.record(load_stream)
        load_stream.synchronize()
        del dx, di, dp
        if step >= warmup:
            h2d_samples.append(1000.0 * c.elapsed_time(d))

    total_bytes = x.nbytes + idx.nbytes + probs.nbytes
    d2h_med = median(d2h_samples)
    h2d_med = median(h2d_samples)
    return dict(
        clone_shape=[rows, width],
        clone_dtype="bfloat16",
        clone_bytes=x.nbytes,
        clone_median_us=median(clone_samples),
        clone_samples_us=clone_samples,
        offload_total_bytes=total_bytes,
        offload_meta_rows=received_meta,
        d2h_median_us=d2h_med,
        d2h_gbps=(total_bytes / 1e9) / (d2h_med / 1e6),
        h2d_median_us=h2d_med,
        h2d_gbps=(total_bytes / 1e9) / (h2d_med / 1e6),
    )


def run(num_sms=40, seed=122, warmup=2, iters=6, output=None):
    rank = dist.get_rank()
    world = dist.group.WORLD
    if world.size() != 8:
        raise ValueError("Expected a single EP8 node")
    set_deepep_num_sms(num_sms)
    rows, width, topk = 16384, 3072, 8

    groups = SimpleNamespace(tp=world, cp=world, tp_cp=world, tp_dp_cp=world)
    with cpu_router(), torch.device("cpu"):
        router = training_router(width, 256, topk, groups).cpu()
    manager = SimpleNamespace(router_topk=topk)
    lookup = synthetic_route_lookup(router, manager, rank, rows, seed=seed)

    torch.manual_seed(1000 + rank)
    hidden = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    probs = torch.full((rows, topk), 1.0 / topk, device="cuda", dtype=torch.float32)

    balanced = (torch.arange(rows)[:, None] + torch.arange(topk)[None, :] * 32 + rank) % 256
    cohort_specs = [("balanced", None)]
    for layer in (1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48):
        cohort_specs.append((f"layer{layer}_batch0", (layer, 0)))
    for layer, batch in ((1, 1), (24, 4), (48, 7)):
        cohort_specs.append((f"layer{layer}_batch{batch}", (layer, batch)))

    cohorts = []
    with cpu_router():
        for label, spec in cohort_specs:
            ids = balanced if spec is None else lookup(*spec)
            digest = route_digest(ids)
            stats = measure_dispatch_pair(ids.cuda(), hidden, probs, world, warmup=warmup, iters=iters)
            entry = dict(rank=rank, digest=digest, **stats)
            gathered = [None] * 8 if rank == 0 else None
            dist.gather_object(entry, gathered, dst=0)
            if rank == 0:
                u_max = max(r["uncached_us"] for r in gathered)
                c_max = max(r["cached_us"] for r in gathered)
                cohorts.append(dict(
                    label=label,
                    max_rank_uncached_us=u_max,
                    max_rank_cached_us=c_max,
                    max_rank_ratio=c_max / u_max,
                    ranks=gathered,
                ))
                print(
                    f"[{label:14s}] max_rank uncached={u_max:7.1f}us cached={c_max:7.1f}us "
                    f"ratio={c_max/u_max:.4f} diff={max(r['max_abs_diff'] for r in gathered):.1g}",
                    flush=True,
                )

    dist.barrier(group=world)
    mem_stats = measure_clone_and_offload(rows, width)
    mem_all = [None] * 8 if rank == 0 else None
    dist.gather_object(dict(rank=rank, **mem_stats), mem_all, dst=0)

    if rank == 0:
        all_rank_ratios = [r["ratio"] for c in cohorts for r in c["ranks"]]
        all_max_ratios = [c["max_rank_ratio"] for c in cohorts]
        non_balanced_max = [c["max_rank_ratio"] for c in cohorts if c["label"] != "balanced"]
        summary = dict(
            num_cohorts=len(cohorts),
            max_abs_diff=max(r["max_abs_diff"] for c in cohorts for r in c["ranks"]),
            median_rank_ratio=median(all_rank_ratios),
            median_max_rank_ratio=median(all_max_ratios),
            median_routed_max_rank_ratio=median(non_balanced_max),
            min_max_rank_ratio=min(all_max_ratios),
            max_max_rank_ratio=max(all_max_ratios),
            clone_96mib_median_us=median(r["clone_median_us"] for r in mem_all),
            clone_96mib_max_rank_us=max(r["clone_median_us"] for r in mem_all),
            d2h_median_us=median(r["d2h_median_us"] for r in mem_all),
            d2h_median_gbps=median(r["d2h_gbps"] for r in mem_all),
            h2d_median_us=median(r["h2d_median_us"] for r in mem_all),
            h2d_median_gbps=median(r["h2d_gbps"] for r in mem_all),
        )
        payload = dict(
            schema="sft_deepep_cached_dispatch_v1",
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            seed=seed,
            rows=rows,
            width=width,
            topk=topk,
            num_experts=256,
            num_sms=num_sms,
            summary=summary,
            cohorts=cohorts,
            memory_ops=mem_all,
        )
        print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-sms", type=int, default=40)
    parser.add_argument("--seed", type=int, default=122)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    try:
        run(num_sms=args.num_sms, seed=args.seed, warmup=args.warmup, iters=args.iters, output=args.output)
    finally:
        dist.destroy_process_group()
