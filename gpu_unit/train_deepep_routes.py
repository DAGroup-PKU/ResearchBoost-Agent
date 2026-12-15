"""Measure native DeepEP forward and adjoint calls on the synthetic PP2 x CP8 routing workloads."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
import torch.distributed as dist
from megatron.core.transformer.moe.token_dispatcher import _DeepepManager
from megatron.core.transformer.moe.fused_a2a import FusedCombine, FusedDispatch

from deepep_validation import check_routed_values
from megatron_router import cpu_router, synthetic_route_lookup, training_router
from routing_workload import deepep_num_sms, route_digest


def measure(ids, hidden, probs, dy, group, manager):
    samples = []
    for _ in range(4):
        events = {}
        @contextmanager
        def timed(op):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            yield
            b.record()
            events[op] = (a, b)

        dist.barrier(group=group)
        with timed("dispatch_forward"):
            rx, indices, rp, counts, handle = FusedDispatch.apply(hidden, ids, probs, 256, group, True, True)
        local = rx.detach().requires_grad_()
        weights = rp.detach().requires_grad_()
        manager.dispatched_indices, manager.dispatched_probs, manager.tokens_per_expert = indices, weights, counts
        with timed("permute_forward"):
            packed, packed_weights = manager.get_permuted_hidden_states_by_experts(local)
        expert_output = packed.detach().requires_grad_()
        with timed("unpermute_forward"):
            restored = manager.get_restored_hidden_states_by_experts(expert_output)
        partial = restored.detach().requires_grad_()
        with timed("combine_forward"):
            out, _ = FusedCombine.apply(partial, group, handle, True, True)
        with timed("combine_backward"):
            dx, = torch.autograd.grad(out, partial, dy)
        with timed("unpermute_backward"):
            dpacked, = torch.autograd.grad(restored, expert_output, dx)
        dweights = torch.ones_like(packed_weights)
        with timed("permute_backward"):
            dlocal, dp = torch.autograd.grad((packed, packed_weights), (local, weights), (dpacked, dweights))
        with timed("dispatch_backward"):
            gx, gp = torch.autograd.grad((rx, rp), (hidden, probs), (dlocal, dp))
        torch.cuda.synchronize()
        samples.append({op: 1000*a.elapsed_time(b) for op, (a, b) in events.items()})
        if len(samples) == 1:
            assert gx.shape == hidden.shape and gp.shape == probs.shape and torch.isfinite(gx).all()
        received = rx.size(0)
    medians = {op: median(s[op] for s in samples[1:]) for op in samples[0]}
    return dict(received=received, times_us=medians)


def run(routes_only=False, check_counts=None, seed=122, route_plan=None):
    rank = dist.get_rank()
    world = dist.group.WORLD
    if world.size() != 8:
        raise ValueError("Expected a single EP8 node")
    num_sms = deepep_num_sms()
    groups = SimpleNamespace(tp=world, cp=world, tp_cp=world, tp_dp_cp=world)
    with cpu_router(), torch.device("cpu"):
        router = training_router(3072, 256, 8, groups).cpu()
    rows = 16384
    manager = SimpleNamespace(router_topk=8)
    pin = None
    if route_plan is not None:
        from sft_inputs import file_digest, frozen_routes
        pin = file_digest(route_plan / 'manifest.json')
        lookup = frozen_routes(route_plan / 'routes', rank)
    else:
        lookup = synthetic_route_lookup(router, manager, rank, rows, seed=seed)
    if not routes_only:
        router.config.moe_permute_fusion = True
        router.config.moe_flex_dispatcher_num_sms = num_sms
        dispatcher = _DeepepManager(world, 32, 8, 256, router.config)
        hidden = torch.ones(rows, 3072, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        probs = torch.full((rows, 8), .125, device="cuda", requires_grad=True)
        dy = torch.ones_like(hidden)
    def check_native(ids):
        ids = ids.cuda()
        def forward(experts, hidden, probs):
            rx, indices, weights, counts, handle = FusedDispatch.apply(hidden, ids, probs, 256, world, True, True)
            dispatcher.dispatched_indices, dispatcher.dispatched_probs, dispatcher.tokens_per_expert = indices, weights, counts
            packed, weights = dispatcher.get_permuted_hidden_states_by_experts(rx)
            output, _ = experts(packed, dispatcher.tokens_per_expert, weights)
            restored = dispatcher.get_restored_hidden_states_by_experts(output)
            return FusedCombine.apply(restored, world, handle, True, True)[0]
        check_routed_values(ids, 3072, 256, world, forward)

    def calibrate(ids):
        local = route_digest(ids)
        result = {} if routes_only else measure(ids.cuda(), hidden, probs, dy, world, dispatcher)
        item = dict(rank=rank, digest=local, **result)
        ranks = [None]*8 if rank == 0 else None
        dist.gather_object(item, ranks, dst=0)
        return ranks
    balanced = (torch.arange(rows)[:, None] + torch.arange(8)[None, :] * 32 + rank) % 256
    if not routes_only:
        check_native(balanced)
        with cpu_router():
            check_native(lookup(1, 0))
    records = [calibrate(balanced)]
    observed = [set(), set()]
    with cpu_router():
        for layer in range(1, 49):
            for batch in range(8):
                ids = lookup(layer, batch)
                records.append(calibrate(ids))
                if check_counts:
                    counts = torch.bincount(ids.flatten(), minlength=256)
                    dist.all_reduce(counts)
                    observed[(layer-1)//24].add(tuple(counts.chunk(8)[rank].tolist()))
    if check_counts:
        for stage in range(2):
            reference = {tuple(row) for row in json.loads((check_counts / f"rank-{rank+8*stage}.json").read_text())}
            if observed[stage] != reference:
                raise ValueError(f"Native workload differs from training mesh at stage {stage} rank {rank}")
    if rank == 0:
        if routes_only:
            keys = {tuple(item["digest"] for item in cohort) for cohort in records}
            assert len(keys) == 385
            print(f"{len(keys)} distinct EP8 routing workloads")
            return
        print(json.dumps(dict(device=torch.cuda.get_device_name(), seed=seed, width=3072, rows=rows, topk=8, num_sms=num_sms,
                              route_manifest_sha256=pin, checked_routes=["balanced", "layer1_batch0"], records=records)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes-only", action="store_true", help="Verify the calibration workload on Gloo")
    parser.add_argument("--check-counts", type=Path, help="Compare Gloo expert histograms with an exported training mesh")
    parser.add_argument('--route-plan', type=Path, help='Sealed native step-1 calibration export')
    parser.add_argument("--seed", type=int, default=122)
    args = parser.parse_args()
    if args.check_counts and not args.routes_only:
        parser.error("--check-counts requires --routes-only")
    torch.set_num_threads(1)
    if args.routes_only:
        dist.init_process_group("gloo")
    else:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    try:
        run(args.routes_only, args.check_counts, args.seed, args.route_plan)
    finally:
        dist.destroy_process_group()
