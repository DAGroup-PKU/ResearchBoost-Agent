"""Measure the original TP8 registered reduction with a distinct residual output."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from calibrate_bs8_boundaries import measure


def run(rank, host_group):
    from sglang.kernels.ops.communication import all_reduce_fusion as fusion
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2

    comm = CustomAllReduceV2(host_group, torch.device("cuda", rank), max_pull_size=0,
                             max_pull_blocks=0, max_push_size=2 * 1024 * 1024, max_push_blocks=64)
    if comm.disabled:
        raise RuntimeError("Original TP8 push-plane communicator unavailable")
    fusion.register_comm(comm.obj)
    try:
        base = (torch.arange(4096, device="cuda") % 3 - 1).expand(8, -1)
        partial = (base * (rank + 1)).to(torch.bfloat16)
        residual = torch.full_like(partial, .5)
        dest = torch.empty_like(residual)
        gamma = torch.ones_like(partial[0])
        expected = (base * 36).float() + residual.float()
        norm = expected * (expected.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        original = fusion._all_reduce_residual_norm_op
        signatures = []

        def observe(world, hidden, cluster, out, inp, weight, eps, resid, target,
                    offset, two_shot, vecs, early, fp32, early_v2):
            if resid is target or offset != 0.0:
                raise ValueError("Unexpected reduction epilogue")
            signatures.append([world, hidden, cluster, str(inp.dtype), two_shot, vecs, early, fp32, early_v2])
            return original(world, hidden, cluster, out, inp, weight, eps, resid, target,
                            offset, two_shot, vecs, early, fp32, early_v2)

        def invoke():
            return fusion.all_reduce_residual_norm(partial, residual, gamma, 1e-6,
                                                   world_size=8, residual_out=dest)
        with patch.object(fusion, "_all_reduce_residual_norm_op", observe):
            invoke()
        signature, = signatures
        return signature, measure(invoke, norm, expected)
    finally:
        comm.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        if dist.get_world_size() != 8:
            raise ValueError("Expected eight ranks")
        host_group = dist.new_group(backend="gloo")
        from sglang.srt.runtime_context import get_parallel
        world = SimpleNamespace(local_rank=rank, cpu_group=host_group, barrier=lambda: dist.barrier(host_group))
        with get_parallel().override(world_group=world):
            local = run(rank, host_group)
        all_results = [None] * 8 if rank == 0 else None
        dist.gather_object(local, all_results, dst=0)
        if rank == 0:
            signature, samples = zip(*all_results, strict=True)
            if any(item != signature[0] for item in signature):
                raise ValueError("Ranks disagree on selected reduction kernel")
            us = median(max(window) for window in zip(*samples, strict=True))
            args.output.write_text(json.dumps(dict(signature=signature[0], rows=8,
                                                  max_rank_median_us=us, samples=samples)))
    finally:
        dist.destroy_process_group()
