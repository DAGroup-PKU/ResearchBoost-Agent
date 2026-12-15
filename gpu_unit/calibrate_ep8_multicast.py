"""Measure the archived EP8 backup-expert kernel together with its dependent NVLS poll."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
import torch.distributed as dist

from calibrate_bs8_boundaries import measure


def run(rank, seed, repetitions):
    from sglang.kernels.ops.communication import nvls_direct_ar as nvls
    from sglang.kernels.ops.moe import hopper_bf16_moe_smallm as moe

    device = torch.device("cuda", torch.cuda.current_device())
    group = SimpleNamespace(world_size=8, rank_in_group=rank, device_group=dist.group.WORLD)
    if nvls.init_nvls_direct_ar(group, device, 4096) is None:
        raise RuntimeError("Multicast initialization failed")
    torch.manual_seed(seed)
    width, hidden = 4096, 1024

    def activation(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16)

    x = activation(8, width)
    x[:, :8] = torch.eye(8, device=device)
    up = activation(2 * hidden, width) / 64
    down = activation(width, hidden) / 32
    def weights(experts):
        scale = torch.tensor([1 + (i % 8) / 8 for i in experts], device=device, dtype=x.dtype)
        return up.repeat(len(experts), 1, 1), down[None] * scale[:, None, None]

    w13, w2 = weights(range(rank * 64, (rank + 1) * 64))
    b13, b2 = weights([((rank - 1 - j % 7) % 8) * 64 + j for j in range(21)])
    shared = [torch.zeros(s, device=device, dtype=x.dtype) for s in ((256, width), (width, 128), (width,))]
    residual = activation(8, width)
    gamma = torch.ones(width, device=device, dtype=x.dtype)
    results = []
    generator = torch.Generator().manual_seed(seed)
    # Vary both ownership locality and token reuse. Repeated 10-expert pools
    # exercise the same total token count with very different per-rank work.
    for workload in range(4 * repetitions):
        span = (1, 2, 4, 8)[workload % 4]
        limit = (64 * span, 10, 21, 48)[(workload // 4) % 4]
        pool = torch.randperm(64 * span, generator=generator)[:limit]
        first_owner = int(torch.randint(8, (), generator=generator))
        pool = (pool + first_owner * 64) % 512
        router = torch.zeros(512, width, device=device, dtype=x.dtype)
        for row in range(8):
            experts = pool[torch.randperm(len(pool), generator=generator)[:10]]
            router[experts, row] = 1 + torch.arange(10, device=device, dtype=x.dtype) / 8
        def expert(push):
            return moe.hopper_bf16_full_moe_ep8(
                x, router, w13, w2, *shared, rank * 64, (rank + 1) * 64,
                skip_cast=True, w13_backup=b13, w2_backup=b2, nvls_direct_push=push)
        # The publisher packs each rank to BF16. reduce_vec sums in rank
        # order in FP32 and rounds to BF16 before the FP32 residual add.
        partial = expert(False).to(torch.bfloat16)
        peers = [torch.empty_like(partial) for _ in range(8)]
        dist.all_gather(peers, partial)
        raw = peers[0].float()
        for peer in peers[1:]:
            raw.add_(peer.float())
        expected = raw.bfloat16().float() + residual.float()
        norm = expected * (expected.square().mean(1, keepdim=True) + 1e-6).rsqrt()
        meta = moe._get_ep8_workspace(device)[0].cpu()
        active = int(meta[0])
        counts = meta[68:68+active].tolist()
        for write in (False, True):
            target = torch.empty_like(residual) if write else None
            def invoke():
                marker = expert(True)
                if not nvls.is_nvls_plane_sentinel(marker, 1):
                    raise RuntimeError("Expert kernel did not use the multicast plane")
                return nvls.nvls_ar_poll_gemma_rmsnorm(1, residual, gamma, 1e-6, residual_out=target)
            times = measure(invoke, norm, expected)
            results.append(dict(workload=workload, owner_span=span, write=write, counts=counts, samples_us=times))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--repetitions", type=int, default=1)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        if dist.get_world_size() != 8:
            raise ValueError("Expected eight native ranks")
        rank = dist.get_rank()
        ranks = [None] * 8 if rank == 0 else None
        dist.gather_object(run(rank, args.seed, args.repetitions), ranks, dst=0)
        if rank == 0:
            medians = [median(map(max, zip(*(entry["samples_us"] for entry in cohort), strict=True)))
                       for cohort in zip(*ranks, strict=True)]
            args.output.write_text(json.dumps(dict(seed=args.seed, ranks=ranks, max_rank_median_us=medians)))
    finally:
        dist.destroy_process_group()
