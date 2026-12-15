"""Trace the archived sampler's JIT launch with shape-only CUDA and symmetric-memory operands."""
from types import SimpleNamespace
from unittest.mock import patch

import torch


def trace_hopper_sampler(stack, calls, top_k, top_p, return_logprob, multicast):
    from sglang.kernels.ops.sampling import temperature_softmax as backend
    from sglang.srt.runtime_context import get_parallel
    from torch.distributed import _symmetric_memory as symm

    group = get_parallel().tp_group
    capability = SimpleNamespace(rank=group.rank_in_group, multicast_ptr=int(multicast), signal_pad_ptrs_dev=1)
    for name, target in (("empty", torch.empty), ("rendezvous", lambda *a, **kw: capability),
                         ("get_signal_pad_size", lambda: 0), ("set_signal_pad_size", lambda size: None)):
        stack.enter_context(patch.object(symm, name, target))
    stack.enter_context(patch.object(torch.cuda, "is_current_stream_capturing", return_value=False))
    stack.enter_context(patch.object(torch.cuda, "synchronize", return_value=None))
    for name in ("_HOPPER_SHARDED_SYMM_STATES", "_HOPPER_FUSED_SAMPLE_WS"):
        stack.enter_context(patch.object(backend, name, {}))
    stack.enter_context(patch.object(backend, "_next_tp_synced_philox_seed_offset", return_value=(0, 0)))

    class DeviceModule:
        def __getattr__(self, name):
            if not name.startswith(("distributed_sharded_sample", "fused_topk_topp")):
                raise ValueError(f"Unsupported sampler launch {name}")

            def launch(logits, *args):
                calls.append(("sampling", name, (*logits.shape, str(logits.dtype), group.world_size,
                                                  top_k, top_p, return_logprob)))
            return launch

    stack.enter_context(patch.object(backend, "_get_hopper_softmax", return_value=DeviceModule()))
