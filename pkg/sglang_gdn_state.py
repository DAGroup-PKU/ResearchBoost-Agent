"""Observe which state buffers the archived FlashInfer decode wrapper passes to its kernel."""
from contextlib import ExitStack
from unittest.mock import patch

import torch


def observe_decode(kernel, inputs, slots, *, emulate):
    signatures = []
    original = kernel._decode_fn

    def launch(**kwargs):
        indexed = kwargs["state"] is None
        state = kwargs["initial_state"] if indexed else kwargs["state"]
        if indexed and state is not inputs["ssm_states"]:
            raise ValueError("Indexed recurrence must write the live state pool")
        if not indexed and len(state) != len(slots):
            raise ValueError("Gathered recurrence must receive one state per request")
        signature = ["indexed" if indexed else "gather_scatter", len(slots)]
        for tensor in (inputs["ssm_states"], state, inputs["cache_indices"],
                       *(kwargs[name] for name in ("q", "k", "v", "a", "b", "A_log", "dt_bias"))):
            signature.extend((str(tensor.dtype), *tensor.shape, *tensor.stride()))
        signatures.append((*signature, *slots))
        if emulate:
            return torch.empty_like(kwargs["v"]), None if indexed else torch.empty_like(state)
        return original(**kwargs)

    with ExitStack() as stack:
        if emulate:
            stack.enter_context(patch.object(torch.Tensor, "data_ptr", lambda t: t.storage_offset() * t.element_size()))
        stack.enter_context(patch.object(kernel, "_decode_fn", launch))
        output = kernel.decode(**inputs)
    signature, = signatures
    return output, signature


def meta_flashinfer():
    from sglang.srt.layers.attention.linear.kernels import gdn_flashinfer as fi
    # The constructor requires all three native entry points; decode is intercepted at dispatch.
    def unavailable(*args, **kwargs):
        raise RuntimeError("Unexpected native FlashInfer call in shape-only decode")
    with patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)), \
         patch.object(fi, "_get_flashinfer_gdn_kernels", return_value=(True, unavailable, unavailable, unavailable, None)):
        return fi.FlashInferGDNKernel()
