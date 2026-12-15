"""Save one fused metadata snapshot per layer in a dedicated non-timed native run."""
import os
from pathlib import Path

import torch
from sglang_route_trace import RouteCapture

_capture=None
_step=0
_next_layer=0
_backup_slots=[]


def record_layer(block, hidden, batch, kernel, rank):
    global _capture, _step, _next_layer
    if _step>=4 or batch is None or not batch.forward_mode.is_decode() or len(hidden)!=8:
        return
    if torch.cuda.is_current_stream_capturing():
        raise ValueError("Eager diagnostic requested during CUDA graph capture")
    from sglang.kernels.ops.moe import hopper_bf16_moe_smallm as original
    width=hidden.shape[1]
    layers={2048:40,3072:48,4096:60}[width]
    if block.layer_id!=_next_layer:
        raise ValueError("Fused path changed within a decode step")
    if _capture is None:
        _capture=RouteCapture(layers,hidden.device)
    getter=original._get_ep8_workspace if width==4096 else original._get_full_workspace
    args=(hidden.device,block.gate.weight.shape[0],block.experts.w2_weight.shape[-1],
          block.shared_expert.down_proj.weight.shape[1],width)
    workspace=getter(*args)[0 if width==4096 else 2]
    if width == 4096:
        backup = getattr(block.experts, "_w13_ep8_backup", None)
        _backup_slots.append(0 if backup is None else len(backup))
    _capture.record(block.layer_id,workspace)
    _next_layer+=1
    if _next_layer==layers:
        target=Path(os.environ["RBB_DIAGNOSTIC_DIR"])/f"step{_step}_rank{rank}.pt"
        torch.save(dict(words=_capture.snapshot(),kernel=kernel,backup_slots=list(_backup_slots)),target)
        _backup_slots.clear()
        _step+=1
        _next_layer=0
