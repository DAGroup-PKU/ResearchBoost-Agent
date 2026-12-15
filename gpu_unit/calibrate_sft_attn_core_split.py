"""Calibrate 122B SelfAttention forward split (core_attention vs projections-only recompute) on 8x SM90."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron_full_attention import build_attention


def measure(config_dir, communication, warmup=2, iters=6):
    world = dist.get_world_size()
    rank = dist.get_rank()
    parallel_state.initialize_model_parallel(context_parallel_size=world)
    model_parallel_cuda_manual_seed(122)
    hf = json.loads((Path(config_dir) / "config.json").read_text())["text_config"]
    layer = build_attention(config_dir, world, communication).cuda()
    rows = 16384
    ends = [0, rows * world]
    offsets = torch.tensor(ends, dtype=torch.int32, device="cuda")
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=offsets,
        cu_seqlens_kv=offsets,
        cu_seqlens_q_padded=offsets,
        cu_seqlens_kv_padded=offsets,
        max_seqlen_q=ends[-1],
        max_seqlen_kv=ends[-1],
    )
    rotary = RotaryEmbedding(hf["head_dim"], 0.25, rotary_base=10000000)(ends[-1], packed_seq=True)
    torch.manual_seed(1000 + rank)
    x = torch.randn(rows, 1, hf["hidden_size"], device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(x)

    def run_layer():
        return layer(x, None, packed_seq_params=packed, rotary_pos_emb=rotary)[0]

    native_core = layer.core_attention.forward

    def log(msg):
        if rank == 0:
            print(f"[{communication}] {msg}", flush=True)

    def run_whole_step():
        layer.zero_grad(set_to_none=True)
        x.grad = None
        core_events = {}

        def timed_core(*args, **kwargs):
            c0 = torch.cuda.Event(enable_timing=True)
            c1 = torch.cuda.Event(enable_timing=True)
            c0.record()
            out = native_core(*args, **kwargs)
            c1.record()
            core_events["pair"] = (c0, c1)
            core_events["out_detach"] = out.detach().clone()
            return out

        dist.barrier()
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        c = torch.cuda.Event(enable_timing=True)
        with patch.object(layer.core_attention, "forward", timed_core):
            a.record()
            y = run_layer()
            b.record()
        y.backward(grad)
        c.record()
        c.synchronize()
        assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
        core_ms = core_events["pair"][0].elapsed_time(core_events["pair"][1])
        y_det = y.detach().clone()
        core_out = core_events["out_detach"]
        del y
        return y_det, core_out, a.elapsed_time(b), core_ms, b.elapsed_time(c)

    def run_proj_only_fwd(cached_core_out):
        layer.zero_grad(set_to_none=True)
        x.grad = None

        class _FwdOnlyBridge(torch.autograd.Function):
            @staticmethod
            def forward(ctx, q, k, v):
                return cached_core_out.detach()

            @staticmethod
            def backward(ctx, g):
                return (None, None, None)

        def skip_core(q, k, v, *args, **kwargs):
            return _FwdOnlyBridge.apply(q, k, v)

        dist.barrier()
        r0 = torch.cuda.Event(enable_timing=True)
        r1 = torch.cuda.Event(enable_timing=True)
        with patch.object(layer.core_attention, "forward", skip_core):
            r0.record()
            y = run_layer()
            r1.record()
        r1.synchronize()
        assert torch.isfinite(y).all()
        y_det = y.detach().clone()
        del y
        return y_det, r0.elapsed_time(r1)

    log("warmup start")
    for w in range(warmup):
        y_ref, core_out, wf, cf, wb = run_whole_step()
        y_proj, pf = run_proj_only_fwd(core_out)
        log(f"warmup {w}: whole_fwd={wf:.2f} core_fwd={cf:.2f} proj_fwd={pf:.2f} bwd={wb:.2f}")
    max_y_diff = float((y_ref - y_proj).abs().max().item())
    log(f"warmup OK, max_y_diff={max_y_diff:.6g}")

    whole_fwd_samples = []
    core_fwd_samples = []
    whole_bwd_samples = []
    proj_fwd_samples = []

    for i in range(iters):
        _, core_out, wf, cf, wb = run_whole_step()
        _, pf = run_proj_only_fwd(core_out)
        whole_fwd_samples.append(wf)
        core_fwd_samples.append(cf)
        whole_bwd_samples.append(wb)
        proj_fwd_samples.append(pf)
        log(f"iter {i}: whole_fwd={wf:.2f} core_fwd={cf:.2f} proj_fwd={pf:.2f} sum={cf+pf:.2f} bwd={wb:.2f}")

    log(
        f"MEDIAN: whole_fwd={median(whole_fwd_samples):.3f}ms, "
        f"core_fwd={median(core_fwd_samples):.3f}ms, "
        f"proj_fwd={median(proj_fwd_samples):.3f}ms, "
        f"sum={median(core_fwd_samples) + median(proj_fwd_samples):.3f}ms, "
        f"whole_bwd={median(whole_bwd_samples):.3f}ms"
    )

    return dict(
        rank=rank,
        world=world,
        rows=rows,
        ends=ends,
        comm=communication,
        whole_fwd_ms=median(whole_fwd_samples),
        core_attention_fwd_ms=median(core_fwd_samples),
        attn_projections_fwd_ms=median(proj_fwd_samples),
        whole_bwd_ms=median(whole_bwd_samples),
        max_y_abs_diff=max_y_diff,
        samples=dict(
            whole_fwd_ms=whole_fwd_samples,
            core_attention_fwd_ms=core_fwd_samples,
            attn_projections_fwd_ms=proj_fwd_samples,
            whole_bwd_ms=whole_bwd_samples,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_dir")
    parser.add_argument("communication", choices=("all_gather", "p2p"))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        result = measure(args.config_dir, args.communication, warmup=args.warmup, iters=args.iters)
        rows = [None] * dist.get_world_size() if rank == 0 else None
        dist.gather_object(result, rows, dst=0)
        if rank == 0:
            payload = dict(
                schema="sft_attn_core_split_v1",
                device=torch.cuda.get_device_name(),
                comm=args.communication,
                entries=rows,
            )
            args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
