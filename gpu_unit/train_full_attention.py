"""Profile one archived 122B SelfAttention module, with synthetic CP-sharded inputs."""
import argparse
from contextlib import ExitStack
from unittest.mock import patch
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron_full_attention import build_attention
from kernel_storage import profile_peak, record


def measure(config_dir, communication):
    world = dist.get_world_size()
    parallel_state.initialize_model_parallel(context_parallel_size=world)
    model_parallel_cuda_manual_seed(122)
    hf = json.loads((Path(config_dir) / "config.json").read_text())["text_config"]
    layer = build_attention(config_dir, world, communication).cuda()
    rows = 16384
    ends = [0, rows * world]
    offsets = torch.tensor(ends, dtype=torch.int32, device="cuda")
    packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=offsets, cu_seqlens_kv=offsets,
                             cu_seqlens_q_padded=offsets, cu_seqlens_kv_padded=offsets,
                             max_seqlen_q=ends[-1], max_seqlen_kv=ends[-1])
    rotary = RotaryEmbedding(hf["head_dim"], .25, rotary_base=10000000)(ends[-1], packed_seq=True)
    torch.manual_seed(1000 + dist.get_rank())
    x = torch.randn(rows, 1, hf["hidden_size"], device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(x)
    def forward():
        return layer(x, None, packed_seq_params=packed, rotary_pos_emb=rotary)[0]
    forward().backward(grad)
    profiles = {}
    def measured(name, module, argument_count):
        native = module.forward
        params = tuple(module.parameters())
        def capture(*args, **kwargs):
            operands = (*args[:argument_count], *params)
            def op(*operands):
                result = native(*operands[:argument_count], *args[argument_count:], **kwargs)
                if isinstance(result, tuple):
                    value, bias = result
                    if bias is not None:
                        raise ValueError("Expected bias-free attention projections")
                    return value
                return result
            peaks = profile_peak(op, operands)
            out, spec = record(op, operands)
            profiles[name] = dict(spec, peak_delta_bytes=peaks)
            return (out, None) if name in ("linear_qkv", "linear_proj") else out
        return capture
    gate = layer._apply_output_gate
    def capture_gate(x, g):
        peaks = profile_peak(gate, (x, g))
        out, spec = record(gate, (x, g))
        profiles["output_gate"] = dict(spec, peak_delta_bytes=peaks)
        return out
    with ExitStack() as patches:
        patches.enter_context(patch.object(layer, "_apply_output_gate", capture_gate))
        for name in ("linear_qkv", "q_layernorm", "k_layernorm", "core_attention", "linear_proj"):
            module = getattr(layer, name)
            patches.enter_context(patch.object(module, "forward", measured(name, module, 3 if name=="core_attention" else 1)))
        forward().backward(grad)
    y, whole = record(lambda x, *params: layer(x, None, packed_seq_params=packed, rotary_pos_emb=rotary)[0],
                      (x, *layer.parameters()))
    resident = {d["store"] for d in whole["inputs"][1:]}
    saved = sum({d["store"]: d["nbytes"] for d in whole["saved"] if d["store"] not in resident}.values())
    y.backward(grad)
    del y
    samples = []
    for _ in range(4):
        layer.zero_grad(set_to_none=True)
        x.grad = None
        dist.barrier()
        initial = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        a.record()
        y = forward()
        b.record()
        fw_peak = torch.cuda.max_memory_allocated() - initial
        y.backward(grad)
        c.record()
        c.synchronize()
        samples.append((fw_peak, torch.cuda.max_memory_allocated() - initial, a.elapsed_time(b), b.elapsed_time(c)))
        assert torch.isfinite(x.grad).all() and torch.isfinite(y).all()
        del y
    return dict(rank=dist.get_rank(), world=world, rows=rows, ends=ends, comm=communication,
                primitives=profiles, whole_storage=whole, retained_bytes=saved, peak_and_time=list(map(median, zip(*samples))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config_dir")
    parser.add_argument("communication", choices=("p2p","all_gather"))
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda",rank))
    try:
        result = measure(args.config_dir, args.communication)
        rows = [None]*dist.get_world_size() if rank == 0 else None
        dist.gather_object(result,rows,dst=0)
        if rank == 0:
            print(json.dumps(dict(device=torch.cuda.get_device_name(), entries=rows)),flush=True)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
