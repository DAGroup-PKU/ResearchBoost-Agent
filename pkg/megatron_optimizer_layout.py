"""Use the archived DistributedOptimizer's bucket padding and per-parameter shard ownership."""
from types import SimpleNamespace

import torch


def local_shards(parameters, dense_rank, dense_world, expert_rank, expert_world,
                 bucket_size=None, grad_reduce_in_fp32=False, pad_for_bandwidth=False):
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer as Original

    parameters = list(parameters)
    config = SimpleNamespace(grad_reduce_in_fp32=grad_reduce_in_fp32, pad_buckets_for_high_nccl_busbw=pad_for_bandwidth)
    layout = Original.compute_full_param_layout(parameters, bucket_size, dense_world, config, expert_world)
    owned = {}
    for key, buffer_layout in layout.layouts.items():
        rank, world = (expert_rank, expert_world) if key.is_expert_parallel else (dense_rank, dense_world)
        if not 0 <= rank < world:
            raise ValueError("Invalid optimizer data parallel rank")
        group = SimpleNamespace(rank=lambda: rank, size=lambda: world)
        buckets = [SimpleNamespace(grad_data=torch.empty(end-start, device="meta"), offset=start)
                   for start, end in buffer_layout.bucket_indices]
        buffer = SimpleNamespace(data_parallel_group=group, buckets=buckets, param_index_map=buffer_layout.param_index_map,
                                 num_optimizer_shards=buffer_layout.num_optimizer_shards)
        for i in range(len(buckets)):
            for p, ranges in Original._build_model_gbuf_range(buffer, i)["param_map"].items():
                r = ranges["param"]
                owned[p] = (r.start, r.end)
    return [(p, *owned[p]) for p in parameters if p in owned]
