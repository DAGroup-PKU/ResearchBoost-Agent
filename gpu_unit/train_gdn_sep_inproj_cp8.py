"""Calibrate 122B GDN SeqCP with 4 separate contiguous in_proj_{qkv,z,b,a} on 8x SM90."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from slime_plugins.models import qwen3_5 as archive

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from kernel_storage import profile_peak, record


def _apply_zz_contig_schedule_overlap(x, group, schedule, forward_zz_to_cg):
    r = dist.get_rank(group)
    x = x.contiguous()
    out = torch.empty_like(x)
    send_ops = []
    recv_ops = []
    local_copies = []
    for zz_r, z_lo, z_hi, cg_r, c_lo, c_hi in schedule:
        src_r, s_lo, s_hi, dst_r, d_lo, d_hi = (
            (zz_r, z_lo, z_hi, cg_r, c_lo, c_hi)
            if forward_zz_to_cg
            else (cg_r, c_lo, c_hi, zz_r, z_lo, z_hi)
        )
        if src_r == r and dst_r == r:
            local_copies.append((d_lo, d_hi, s_lo, s_hi))
        elif src_r == r:
            send_ops.append(
                dist.P2POp(dist.isend, x[s_lo:s_hi], dist.get_global_rank(group, dst_r), group=group)
            )
        elif dst_r == r:
            recv_ops.append(
                dist.P2POp(dist.irecv, out[d_lo:d_hi], dist.get_global_rank(group, src_r), group=group)
            )
    ops = send_ops + recv_ops
    reqs = dist.batch_isend_irecv(ops) if ops else None
    for d_lo, d_hi, s_lo, s_hi in local_copies:
        out[d_lo:d_hi].copy_(x[s_lo:s_hi])
    if reqs is not None:
        for req in reqs:
            req.wait()
    return out


class _ZZToContigOverlap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group, schedule):
        ctx.group = group
        ctx.schedule = schedule
        return _apply_zz_contig_schedule_overlap(x, group, schedule, True)

    @staticmethod
    def backward(ctx, grad_out):
        return _apply_zz_contig_schedule_overlap(grad_out, ctx.group, ctx.schedule, False), None, None


class _ContigToZZOverlap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group, schedule):
        ctx.group = group
        ctx.schedule = schedule
        return _apply_zz_contig_schedule_overlap(x, group, schedule, False)

    @staticmethod
    def backward(ctx, grad_out):
        return _apply_zz_contig_schedule_overlap(grad_out, ctx.group, ctx.schedule, True), None, None


def forward_cp_seqcp_sep(model, hidden_states, packed_seq_params, cp_group, *, already_contig=False, overlap_cp=False):
    """Exact 4-separate contiguous in_proj_{qkv,z,b,a} forward_cp_seqcp."""
    seq_local, batch_size, _ = hidden_states.shape
    cp_size = dist.get_world_size(cp_group)
    seq_global = seq_local * cp_size

    sched = None
    if not already_contig:
        sched = archive.get_cached_thd_zz_contig_schedule(packed_seq_params, cp_size, seq_global)
        if sched is not None:
            if overlap_cp:
                x = _ZZToContigOverlap.apply(hidden_states, cp_group, sched)
            else:
                x = archive.zigzag_to_contig(hidden_states, cp_group, sched)
        else:
            x = hidden_states
    else:
        x = hidden_states

    if batch_size == 1:
        x_bs = x.view(1, seq_local, -1).contiguous()
    else:
        x_bs = x.transpose(0, 1).contiguous()

    qkv = model.in_proj_qkv(x_bs)
    z = model.in_proj_z(x_bs)
    b = model.in_proj_b(x_bs)
    a = model.in_proj_a(x_bs)

    cp_ctx = archive.get_cached_fla_cp_context(
        packed_seq_params, cp_group, model.conv_kernel_size, batch_size, seq_global
    )
    qkv = archive.fast_causal_conv1d_cp(
        qkv,
        model.conv1d.weight.squeeze(1),
        model.activation,
        cp_ctx,
    )
    query, key, value = torch.split(qkv, [model.key_dim, model.key_dim, model.value_dim], dim=-1)
    query = query.reshape(batch_size, seq_local, -1, model.head_k_dim)
    key = key.reshape(batch_size, seq_local, -1, model.head_k_dim)
    value = value.reshape(batch_size, seq_local, -1, model.head_v_dim)

    core_attn_out, _ = model.chunk_gated_delta_rule(
        query,
        key,
        value,
        g=a,
        beta=b,
        A_log=model.A_log,
        dt_bias=model.dt_bias,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        cp_context=cp_ctx,
    )
    z_shape_og = z.shape
    core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
    z = z.reshape(-1, z.shape[-1])
    core_attn_out = model.norm(core_attn_out, z)
    core_attn_out = core_attn_out.reshape(z_shape_og)
    out = model.out_proj(core_attn_out)

    if batch_size == 1:
        out = out.view(seq_local, 1, -1)
    else:
        out = out.transpose(0, 1).contiguous()

    if not already_contig and sched is not None:
        if overlap_cp:
            out = _ContigToZZOverlap.apply(out, cp_group, sched)
        else:
            out = archive.contig_to_zigzag(out, cp_group, sched)
    return out


def bench_fwd_bwd(fn, x_in, grad_out, model, warmup, iters):
    times = []
    for step in range(warmup + iters):
        model.zero_grad(set_to_none=True)
        x_in.grad = None
        dist.barrier()
        a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        a.record()
        y = fn(x_in)
        b.record()
        y.backward(grad_out)
        c.record()
        c.synchronize()
        assert torch.isfinite(y).all() and torch.isfinite(x_in.grad).all()
        del y
        if step >= warmup:
            times.append((a.elapsed_time(b) * 1000.0, b.elapsed_time(c) * 1000.0))
    return dict(
        samples_us=times,
        median_us=[statistics.median(t[0] for t in times), statistics.median(t[1] for t in times)],
    )


def measure(directory, local_rows, warmup=6, iters=6):
    rank, size = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    torch.manual_seed(122)
    text = json.loads((Path(directory) / "config.json").read_text())["text_config"]
    cfg = SimpleNamespace(**text)
    cfg.dtype = torch.bfloat16
    model = archive.Qwen3_5GatedDeltaNet(cfg, 0).to("cuda", torch.bfloat16)
    torch.manual_seed(1000 + rank)
    x = torch.randn(local_rows, 1, cfg.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(x)
    ends = [0, local_rows * size]
    packed = SimpleNamespace(
        cu_seqlens_q=torch.tensor(ends, device="cuda", dtype=torch.int32),
        cu_seqlens_q_cpu=ends,
    )
    sched = archive.get_cached_thd_zz_contig_schedule(packed, size, local_rows * size)
    assert sched is not None

    # 1. Capture storage & peak profiles for 4-separate contiguous in_proj
    profiles = {}

    def captured(name, operation, operands):
        peaks = profile_peak(operation, operands)
        out, spec = record(operation, operands)
        spec["peak_delta_bytes"] = peaks
        profiles[name] = spec
        return out

    raw_rec = model.chunk_gated_delta_rule
    raw_conv = archive.fast_causal_conv1d_cp
    raw_norm = model.norm.forward

    def cap_rec(q, k, v, g, beta, A_log, dt_bias, **kw):
        def call(q, k, v, g, b, A, dt):
            return raw_rec(q, k, v, g=g, beta=b, A_log=A, dt_bias=dt, **kw)[0]
        return captured("recurrence", call, (q, k, v, g, beta, A_log, dt_bias)), None

    def cap_conv(qkv, weight, act, context):
        return captured("conv", lambda t, w: raw_conv(t, w, act, context), (qkv, weight))

    def cap_norm(t, z):
        return captured("norm", lambda t_, z_, w_: raw_norm(t_, z_), (t, z, model.norm.weight))

    model.chunk_gated_delta_rule = cap_rec
    archive.fast_causal_conv1d_cp = cap_conv
    model.norm.forward = cap_norm
    y = forward_cp_seqcp_sep(model, x, packed, dist.group.WORLD, already_contig=False)
    y.backward(grad)
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    del y
    model.chunk_gated_delta_rule = raw_rec
    archive.fast_causal_conv1d_cp = raw_conv
    model.norm.forward = raw_norm
    model.zero_grad(set_to_none=True)
    x.grad = None

    # 2. Whole-layer retained bytes & peak delta under 4-separate in_proj
    y, whole = record(
        lambda hs, *params: forward_cp_seqcp_sep(model, hs, packed, dist.group.WORLD, already_contig=False),
        (x, *model.parameters()),
    )
    resident = {d["store"] for d in whole["inputs"][1:]}
    retained = sum({d["store"]: d["nbytes"] for d in whole["saved"] if d["store"] not in resident}.values())
    y.backward(grad)
    del y
    model.zero_grad(set_to_none=True)
    x.grad = None

    # 3. Numerical equivalence: fused vs 4-separate in_proj (BF16)
    y_fused = model.forward_cp_seqcp(x, packed, dist.group.WORLD, already_contig=False)
    y_fused.backward(grad)
    y_fused_det = y_fused.detach().clone()
    dx_fused = x.grad.detach().clone()
    dw_fused = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    del y_fused
    model.zero_grad(set_to_none=True)
    x.grad = None

    y_sep = forward_cp_seqcp_sep(model, x, packed, dist.group.WORLD, already_contig=False, overlap_cp=True)
    y_sep.backward(grad)
    max_y_abs_diff = float((y_fused_det - y_sep.detach()).abs().max().item())
    max_dx_abs_diff = float((dx_fused - x.grad.detach()).abs().max().item())
    max_dw_abs_diff = max(
        float((dw_fused[n] - p.grad.detach()).abs().max().item())
        for n, p in model.named_parameters()
        if p.grad is not None
    )
    del y_sep, y_fused_det, dx_fused, dw_fused
    model.zero_grad(set_to_none=True)
    x.grad = None

    # 4. Peak delta bytes for 4-separate in_proj
    live_bytes = []
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        x.grad = None
        dist.barrier()
        initial = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = forward_cp_seqcp_sep(model, x, packed, dist.group.WORLD, already_contig=False)
        fwd_peak = torch.cuda.max_memory_allocated() - initial
        y.backward(grad)
        torch.cuda.synchronize()
        live_bytes.append((fwd_peak, torch.cuda.max_memory_allocated() - initial))
        del y

    # 5. Timings
    gdn_fused_full = bench_fwd_bwd(
        lambda t: model.forward_cp_seqcp(t, packed, dist.group.WORLD, already_contig=False),
        x, grad, model, warmup, iters,
    )
    gdn_sep_full = bench_fwd_bwd(
        lambda t: forward_cp_seqcp_sep(model, t, packed, dist.group.WORLD, already_contig=False, overlap_cp=False),
        x, grad, model, warmup, iters,
    )
    gdn_sep_overlap_full = bench_fwd_bwd(
        lambda t: forward_cp_seqcp_sep(model, t, packed, dist.group.WORLD, already_contig=False, overlap_cp=True),
        x, grad, model, warmup, iters,
    )
    gdn_sep_contig = bench_fwd_bwd(
        lambda t: forward_cp_seqcp_sep(model, t, packed, dist.group.WORLD, already_contig=True, overlap_cp=False),
        x, grad, model, warmup, iters,
    )
    cp_zz_contig_overlap = bench_fwd_bwd(
        lambda t: _ZZToContigOverlap.apply(t, dist.group.WORLD, sched),
        x, grad, model, warmup, iters,
    )
    cp_contig_zz_overlap = bench_fwd_bwd(
        lambda t: _ContigToZZOverlap.apply(t, dist.group.WORLD, sched),
        x, grad, model, warmup, iters,
    )

    if rank == 0:
        print(
            f"[rank 0] diff y={max_y_abs_diff:.4g} dx={max_dx_abs_diff:.4g} dw={max_dw_abs_diff:.4g} "
            f"retained={retained/1e6:.1f}MB | "
            f"fused_full={gdn_fused_full['median_us']} "
            f"sep_full={gdn_sep_full['median_us']} "
            f"sep_ov_full={gdn_sep_overlap_full['median_us']} "
            f"sep_contig={gdn_sep_contig['median_us']}",
            flush=True,
        )

    return dict(
        rank=rank,
        world=size,
        rows=local_rows,
        ends=ends,
        hidden_size=cfg.hidden_size,
        retained_bytes=retained,
        profiles=profiles,
        forward_and_step_peak_delta_bytes=live_bytes,
        max_y_abs_diff=max_y_abs_diff,
        max_dx_abs_diff=max_dx_abs_diff,
        max_dw_abs_diff=max_dw_abs_diff,
        gdn_fused_full=gdn_fused_full,
        gdn_sep_full=gdn_sep_full,
        gdn_sep_overlap_full=gdn_sep_overlap_full,
        gdn_sep_contig=gdn_sep_contig,
        cp_zz_contig_overlap=cp_zz_contig_overlap,
        cp_contig_zz_overlap=cp_contig_zz_overlap,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_dir")
    parser.add_argument("local_rows", type=int, nargs="?", default=16384)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        entry = measure(args.config_dir, args.local_rows, warmup=args.warmup, iters=args.iters)
        entries = [None] * dist.get_world_size() if rank == 0 else None
        dist.gather_object(entry, entries, dst=0)
        if rank == 0:
            payload = dict(
                schema="sft_gdn_sep_inproj_cp8_v1",
                device=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
                entries=entries,
            )
            rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
            if args.output is not None:
                args.output.write_text(rendered)
            else:
                print(rendered)
    finally:
        dist.destroy_process_group()
