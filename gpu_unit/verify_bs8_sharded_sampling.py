"""Check the submitted eight-rank stochastic sampler against dense synthetic BF16 logits."""
import argparse
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import distributed as dist


def verify(cta_stats, *, in_graph=False, expected_kernel=None):
    from sglang.kernels.ops.sampling.temperature_softmax import hopper_distributed_sharded_topk_topp_sample_logprob
    rank = dist.get_rank()
    group = SimpleNamespace(world_size=8, rank_in_group=rank, device_group=dist.group.WORLD)
    rows, width = 8, 31040
    # Put the high-probability alternatives on different physical vocabulary shards.
    logits = torch.full((rows, width * 8), -16., dtype=torch.bfloat16)
    for row in range(rows):
        for i in range(32):
            logits[row, ((i + row) % 8)*width + 50 + i] = 4.0 - i/8
    probs = logits.float().softmax(-1)
    sorted_p, indices = probs.sort(dim=1, descending=True)
    support = (sorted_p.cumsum(1)-sorted_p < .95)
    support[:, 20:] = False
    filtered = torch.zeros_like(probs).scatter_(1, indices, sorted_p * support)
    filtered /= filtered.sum(1, keepdim=True)
    local = logits[:, rank*width:(rank+1)*width].contiguous().cuda()
    kwargs = {}
    if cta_stats:
        padded = torch.nn.functional.pad(local.float(), (0, (-width) % 128), value=-float("inf"))
        tiles = padded.reshape(rows, -1, 128)
        maxima = tiles.amax(-1)
        padding = (0, 512 - maxima.shape[-1])
        kwargs = dict(cta_max=torch.nn.functional.pad(maxima, padding, value=-float("inf")),
                      cta_sum=torch.nn.functional.pad((tiles-maxima[:,:,None]).exp().sum(-1), padding))
    def vector(value, dtype):
        return torch.full((rows,), value, device="cuda", dtype=dtype)
    t, ks, ps = vector(1., torch.float32), vector(20, torch.int32), vector(.95, torch.float32)
    torch.cuda.manual_seed(63491)
    sampled, lps = [], []
    verify_stash = expected_kernel is not None and (expected_kernel.endswith("_stash") or in_graph)
    stash = torch.full((32,), -1, device="cuda", dtype=torch.int64)
    positions = torch.arange(1, rows+1, device="cuda", dtype=torch.int64)
    stashed, graph_times = [], []
    if in_graph:
        from sglang.kernels.ops.sampling.temperature_softmax import (
            _get_sharded_symm_state, _next_tp_synced_philox_seed_offset, hopper_distributed_sharded_sample_v3_in_graph,
        )
        if _get_sharded_symm_state(group, local.device, use_v2=True) is None:
            raise RuntimeError("Cannot initialize symmetric memory before graph capture")
        ctrl = torch.zeros(8, device="cuda", dtype=torch.int32)
        ids_ring = torch.full((4, 32), -1, device="cuda", dtype=torch.int64)
        lp_ring = torch.full((4, 32), float("nan"), device="cuda", dtype=torch.float32)
        if expected_kernel:
            start, end = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            if expected_kernel:
                start.record()
            if not hopper_distributed_sharded_sample_v3_in_graph(
                    local, kwargs["cta_max"], kwargs["cta_sum"], t, ks, ps, ids_ring, lp_ring,
                    positions, ctrl, tp_group=group):
                raise RuntimeError("Native sampler declined graph capture")
            if expected_kernel:
                end.record()
        graph.replay()
        if (ids_ring != -1).any() or not lp_ring.isnan().all():
            raise RuntimeError("Disabled sampler changed the output ring")
    from contextlib import ExitStack
    from unittest.mock import patch
    from sglang.kernels.ops.sampling import temperature_softmax as backend
    timings = []
    with ExitStack() as stack:
        if expected_kernel and not in_graph:
            original = backend._get_hopper_softmax()
            class TimedExtension:
                def __getattr__(self, name):
                    launch = getattr(original, name)
                    if name != expected_kernel:
                        return launch
                    def timed(*args):
                        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        start.record()
                        value = launch(*args)
                        end.record()
                        timings.append((start, end))
                        return value
                    return timed
            stack.enter_context(patch.object(backend, "_get_hopper_softmax", return_value=TimedExtension()))
        for step in range(256):
            if in_graph:
                seed, offset = _next_tp_synced_philox_seed_offset(local.device)
                slot = step % 4
                ptr = stash.data_ptr() if verify_stash else 0
                words = [1, slot, seed & 0xffffffff, (seed >> 32) & 0xffffffff,
                         offset & 0xffffffff, (offset >> 32) & 0xffffffff, ptr & 0xffffffff, (ptr >> 32) & 0xffffffff]
                ctrl.copy_(torch.tensor(words, dtype=torch.int64).int())
                graph.replay()
                if expected_kernel:
                    end.synchronize()
                    graph_times.append(start.elapsed_time(end)*1000)
                sampled.append(ids_ring[slot, :rows].clone())
                lps.append(lp_ring[slot, :rows].clone())
            else:
                if verify_stash:
                    kwargs.update(stash_buf=stash, stash_indices=positions, stash_done_out=[])
                out = hopper_distributed_sharded_topk_topp_sample_logprob(local, t, ks, ps, tp_group=group,
                                                                          return_logprob=True, **kwargs)
                if out is None:
                    raise RuntimeError("Native symmetric-memory sampler unavailable")
                token, lp = out
                sampled.append(token)
                lps.append(lp)
                if verify_stash and not kwargs["stash_done_out"]:
                    raise RuntimeError("Native sampler did not report a fused stash")
            if verify_stash:
                stashed.append(stash.index_select(0, positions))
    ids = torch.stack(sampled).long()
    other = [torch.empty_like(ids) for _ in range(8)]
    dist.all_gather(other, ids)
    if any(not torch.equal(ids, peer) for peer in other):
        raise ValueError("Sampled tokens differ across TP ranks")
    if verify_stash and (not torch.equal(torch.stack(stashed), ids) or stash[0] != -1 or (stash[rows+1:] != -1).any()):
        raise ValueError("Sampler stash differs from its token output or modified an inactive slot")
    ids = ids.cpu()
    row = torch.arange(rows)
    if ((ids < 0) | (ids >= probs.shape[1])).any() or (filtered[row, ids] == 0).any():
        raise ValueError("Sampled token outside joint truncation support")
    errors = (torch.stack(lps).cpu() - probs[row, ids].log()).abs()
    if not errors.isfinite().all():
        raise ValueError("Missing or non-finite sampled-token log probability")
    # Aggregate the most probable token as a preselected bin with known probability.
    hits = (ids == indices[:,0]).sum().item()
    expected = len(sampled) * filtered.max(1).values.sum().item()
    p = filtered.max(1).values
    sd = math.sqrt(len(sampled) * (p*(1-p)).sum().item())
    measured = {}
    if expected_kernel:
        from statistics import median
        if len(graph_times if in_graph else timings) != len(sampled):
            raise ValueError("Native sampling dispatched a different kernel")
        torch.cuda.synchronize()
        local_us = graph_times[16:] if in_graph else [a.elapsed_time(b)*1000 for a, b in timings[16:]]
        by_rank = [None]*8
        dist.all_gather_object(by_rank, local_us)
        critical = [max(t) for t in zip(*by_rank, strict=True)]
        measured = dict(op=expected_kernel, key=[rows, width, "torch.bfloat16", 8, 20, .95, True],
                        median_us=median(critical), samples_us=critical)
    return dict(**measured, draws=ids.numel(), ranks=8, cta_stats=cta_stats, in_graph=in_graph, checked_stash=verify_stash, max_logprob_error=errors.max().item(),
                most_probable_count=hits, expected_count=expected, standardized_count=(hits-expected)/sd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--time-native", choices=("distributed_sharded_sample_v2_i64", "distributed_sharded_sample_v3_i64", "distributed_sharded_sample_v2_i64_stash",
                                               "distributed_sharded_sample_v3_i64_stash", "distributed_sharded_sample_v3_i64_in_graph"))
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        if args.time_native:
            records = [verify("v3" in args.time_native, in_graph=args.time_native.endswith("_in_graph"), expected_kernel=args.time_native)]
        else:
            records = [verify(False), verify(True), verify(True, in_graph=True)]
        if dist.get_rank() == 0:
            args.output.write_text(json.dumps(records))
        if any(row["max_logprob_error"] > 0.01 or abs(row["standardized_count"]) > 5 for row in records):
            raise RuntimeError("Sampler disagrees with the dense numerical control")
    finally:
        dist.destroy_process_group()
