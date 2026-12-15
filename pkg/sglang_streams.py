"""Record stream operations performed by the archived CUDA-graph model branches."""
from contextlib import contextmanager
from unittest.mock import patch

import torch


class TraceStream:
    def __init__(self, index, calls):
        self.index = index
        self.calls = calls

    def wait_stream(self, other):
        self.calls.append(("stream_wait", self.index, other.index))


def capture_streams(stack, model, calls):
    from sglang.srt.models import qwen2_moe, qwen3_5

    primary, alternate = TraceStream(0, calls), TraceStream(1, calls)
    current = primary

    @contextmanager
    def use(stream):
        nonlocal current
        previous = current
        current = stream
        calls.append(("stream_switch", previous.index, current.index))
        try:
            yield
        finally:
            calls.append(("stream_switch", current.index, previous.index))
            current = previous

    stack.enter_context(patch.object(torch.cuda, "current_stream", lambda: current))
    stack.enter_context(patch.object(torch.cuda, "stream", use))
    for module in (qwen2_moe, qwen3_5):
        stack.enter_context(patch.object(module, "get_is_capture_mode", return_value=True))
    stack.enter_context(patch.object(qwen3_5, "_is_cpu", False))
    stack.enter_context(patch.object(qwen3_5, "_gdn_use_alt_stream", True))
    for layer in model.layers:
        stack.enter_context(patch.object(layer.mlp, "alt_stream", alternate))
        if hasattr(layer, "linear_attn"):
            stack.enter_context(patch.object(layer.linear_attn, "alt_stream", alternate))
