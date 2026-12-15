"""Time the submitted eight-rank multicast reduction paths after checking their outputs."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
import torch.distributed as dist


def measure(invoke, expected_norm, expected_residual):
    norm, residual = invoke()
    torch.testing.assert_close(norm.float(), expected_norm, rtol=.012, atol=.012)
    if residual is not None:
        torch.testing.assert_close(residual.float(), expected_residual, rtol=.004, atol=.004)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(16):
            invoke()
    graph.replay()
    torch.cuda.synchronize()
    elapsed = []
    for _ in range(9):
        dist.barrier()
        torch.cuda.synchronize()
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        elapsed.append(begin.elapsed_time(end)*1000/16)
    return elapsed


def run(rank):
    from sglang.kernels.ops.communication import nvls_direct_ar as nvls
    group = SimpleNamespace(world_size=dist.get_world_size(), rank_in_group=rank, device_group=dist.group.WORLD)
    if nvls.init_nvls_direct_ar(group, torch.device("cuda", torch.cuda.current_device()), 4096) is None:
        raise RuntimeError("Expected the measured TP8 multicast capability")
    rows, width = 8, 4096
    x = torch.zeros(rows, 1024, device="cuda", dtype=torch.bfloat16)
    x[:, 0] = (rank+1)*torch.arange(1, rows+1, device="cuda")
    w = torch.zeros(width, 1024, device="cuda", dtype=x.dtype)
    w[:, 0] = torch.arange(width, device="cuda") % 3 - 1
    partial = (x[:, :1]*w[None, :, 0]).contiguous()
    residual = torch.full_like(partial, .5)
    gamma = torch.ones(width, dtype=x.dtype, device="cuda")
    raw = partial.float()
    dist.all_reduce(raw)
    expected = raw + residual.float()
    norm = expected * (expected.square().mean(1, keepdim=True) + 1e-6).rsqrt()
    records = {}
    for write in (False, True):
        res_out = torch.empty_like(residual) if write else None
        def project():
            marker = nvls.nvls_gemm_k1024_direct_push(x, w)
            if not nvls.is_nvls_plane_sentinel(marker, 0):
                raise RuntimeError("Projection did not push into the attention plane")
            return nvls.nvls_ar_poll_gemma_rmsnorm(0, residual, gamma, 1e-6, residual_out=res_out)
        records[f"projection_and_poll_write_{int(write)}"] = measure(project, norm, expected)
        for dtype in (torch.bfloat16, torch.float32):
            source = partial.to(dtype)
            def push_poll():
                return nvls.nvls_ar_bf16_push_poll_gemma_rmsnorm(source, residual, gamma, 1e-6, residual_out=res_out)
            records[f"moe_push_poll_{dtype}_write_{int(write)}"] = measure(push_poll, norm, expected)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        rank = dist.get_rank()
        local = run(rank)
        ranks = [None]*8 if rank == 0 else None
        dist.gather_object(local, ranks, dst=0)
        if rank == 0:
            medians = {k:median(max(v) for v in zip(*(r[k] for r in ranks), strict=True)) for k in local}
            args.output.write_text(json.dumps(dict(ranks=ranks, max_rank_median_us=medians)))
    finally:
        dist.destroy_process_group()
