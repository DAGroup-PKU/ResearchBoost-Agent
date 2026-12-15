"""Construct the historical model on meta tensors, accounting each registered storage once."""
from itertools import chain
from types import SimpleNamespace
from unittest.mock import patch

import torch


def qwen_groups(tp_size, rank, dp_size=1, group_factory=SimpleNamespace):
    """Single-stage TP=EP, with contiguous attention TP subgroups."""
    if dp_size < 1 or tp_size % dp_size or not 0 <= rank < tp_size:
        raise ValueError("Invalid Qwen rank topology")
    def group(width):
        local_rank = rank % width
        return group_factory(rank_in_group=local_rank, world_size=width,
                             is_first_rank=local_rank == 0, is_last_rank=local_rank == width - 1,
                             device_group=None, cpu_group=None,
                             ranks=list(range(rank - local_rank, rank - local_rank + width)))
    world, single = group(tp_size), group(1)
    return dict(world_group=world, tp_group=world, attn_tp_group=group(tp_size // dp_size),
                moe_ep_group=world, pp_group=single, moe_tp_group=single,
                moe_dp_group=single, attn_cp_group=single)


def build_qwen_moe(config, tp_size, rank=0, *, groups=None):
    from sglang.srt.layers.rotary_embedding import base as rotary
    from sglang.srt.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration
    from sglang.srt.runtime_context import get_parallel

    if groups is None:
        groups = qwen_groups(tp_size, rank)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with get_parallel().override(**groups), torch.device("meta"), patch.object(rotary, "_is_cuda", True):
            return Qwen3_5MoeForConditionalGeneration(config)
    finally:
        torch.set_default_dtype(previous)


def resident_storage_sizes(model):
    seen = set()
    for value in chain(model.parameters(), model.buffers()):
        storage = value.untyped_storage()
        if storage._cdata not in seen and storage.nbytes():
            yield storage.nbytes()
            seen.add(storage._cdata)


def charge_resident_storage(model, allocator):
    for size in resident_storage_sizes(model):
        allocator.malloc(size)
