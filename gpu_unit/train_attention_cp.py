"""Measure TE THD attention and compare against the CPU ring on synthetic packed data."""
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("NVTE_FUSED_ATTN", "0")
os.environ.setdefault("NVTE_FLASH_ATTN", "1")

import torch
import torch.distributed as dist
from transformer_engine.pytorch.attention import DotProductAttention

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from training_attention import packed_ring_attention


def measure(lengths):
    rank, size = dist.get_rank(), dist.get_world_size()
    host = dist.new_group(backend="gloo")
    gen = torch.Generator().manual_seed(122 + rank)
    ends = [0]
    for length in lengths:
        ends.append(ends[-1] + length * size)
    refs = [torch.randn(384, h, 256, generator=gen).bfloat16().float().requires_grad_() for h in (32, 2, 2)]
    args = [x.detach().to("cuda", torch.bfloat16).requires_grad_() for x in refs]
    grad = torch.randn(refs[0].shape, generator=gen).bfloat16()
    layer = DotProductAttention(32, 256, num_gqa_groups=2, attention_dropout=0.0,
                                qkv_format="thd", attn_mask_type="padding_causal",
                                cp_group=dist.group.WORLD, cp_global_ranks=list(range(size)),
                                cp_stream=torch.cuda.Stream(), cp_comm_type="p2p")
    cu = torch.tensor(ends, device="cuda", dtype=torch.int32)
    out = layer(*args, cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=cu, cu_seqlens_kv_padded=cu,
                max_seqlen_q=max(lengths)*size, max_seqlen_kv=max(lengths)*size).reshape_as(args[0])
    out.backward(grad.cuda())
    ref = packed_ring_attention(*refs, ends, host)
    ref.backward(grad.float())
    errors = {}
    for name, a, b in zip(("output", "dq", "dk", "dv"), (out, *(x.grad for x in args)), (ref, *(x.grad for x in refs))):
        a, b = a.detach().float().cpu(), b.detach()
        err = (a-b).norm() / b.norm()
        if not torch.isfinite(err):
            raise AssertionError((rank, name, float(err)))
        errors[name] = float(err)
    return errors


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        errors = {str(layout): measure(layout) for layout in ([384], [128, 256])}
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, errors)
        if not rank:
            print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                                  fused_enabled=os.environ["NVTE_FUSED_ATTN"], relative_l2=gathered)), flush=True)
        if any(v > 0.02 for entry in gathered for layout in entry.values() for v in layout.values()):
            raise AssertionError("GPU and CPU attention differ by more than 2% relative L2")
    finally:
        dist.destroy_process_group()
