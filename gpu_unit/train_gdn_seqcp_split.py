"""Calibrate 122B GDN SeqCP split (gdn_full vs gdn_contig + zigzag_to_contig + contig_to_zigzag) on 8x SM90."""
import argparse
import json
import os
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch
import torch.distributed as dist
from slime_plugins.models import qwen3_5 as archive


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
    assert sched is not None, "Expected valid THD zigzag<->contig schedule"

    # Numerical equivalence: full vs zigzag_to_contig -> already_contig=True -> contig_to_zigzag.
    model.zero_grad(set_to_none=True)
    x.grad = None
    y_full = model.forward_cp_seqcp(x, packed, dist.group.WORLD, already_contig=False)
    y_full.backward(grad)
    y_full_det = y_full.detach().clone()
    dx_full = x.grad.detach().clone()
    dw_full = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    del y_full

    model.zero_grad(set_to_none=True)
    x.grad = None
    x_c = archive.zigzag_to_contig(x, dist.group.WORLD, sched)
    y_c = model.forward_cp_seqcp(x_c, packed, dist.group.WORLD, already_contig=True)
    y_split = archive.contig_to_zigzag(y_c, dist.group.WORLD, sched)
    y_split.backward(grad)
    max_y_abs_diff = float((y_full_det - y_split.detach()).abs().max().item())
    max_dx_abs_diff = float((dx_full - x.grad.detach()).abs().max().item())
    max_dw_abs_diff = max(
        float((dw_full[n] - p.grad.detach()).abs().max().item())
        for n, p in model.named_parameters()
        if p.grad is not None
    )
    del y_split, y_c, x_c, y_full_det, dx_full, dw_full
    model.zero_grad(set_to_none=True)
    x.grad = None

    gdn_full = bench_fwd_bwd(
        lambda t: model.forward_cp_seqcp(t, packed, dist.group.WORLD, already_contig=False),
        x, grad, model, warmup, iters,
    )
    gdn_contig = bench_fwd_bwd(
        lambda t: model.forward_cp_seqcp(t, packed, dist.group.WORLD, already_contig=True),
        x, grad, model, warmup, iters,
    )
    cp_zz_contig = bench_fwd_bwd(
        lambda t: archive.zigzag_to_contig(t, dist.group.WORLD, sched),
        x, grad, model, warmup, iters,
    )
    cp_contig_zz = bench_fwd_bwd(
        lambda t: archive.contig_to_zigzag(t, dist.group.WORLD, sched),
        x, grad, model, warmup, iters,
    )

    if rank == 0:
        f_full, b_full = gdn_full["median_us"]
        f_cg, b_cg = gdn_contig["median_us"]
        f_z2c, b_z2c = cp_zz_contig["median_us"]
        f_c2z, b_c2z = cp_contig_zz["median_us"]
        print(
            f"[rank 0] diff y={max_y_abs_diff:.3g} dx={max_dx_abs_diff:.3g} dw={max_dw_abs_diff:.3g} | "
            f"fwd(us): full={f_full:.1f} contig={f_cg:.1f} z2c={f_z2c:.1f} c2z={f_c2z:.1f} sum={f_cg+f_z2c+f_c2z:.1f} | "
            f"bwd(us): full={b_full:.1f} contig={b_cg:.1f} z2c={b_z2c:.1f} c2z={b_c2z:.1f} sum={b_cg+b_z2c+b_c2z:.1f}",
            flush=True,
        )

    return dict(
        rank=rank,
        world=size,
        rows=local_rows,
        ends=ends,
        hidden_size=cfg.hidden_size,
        max_y_abs_diff=max_y_abs_diff,
        max_dx_abs_diff=max_dx_abs_diff,
        max_dw_abs_diff=max_dw_abs_diff,
        gdn_full=gdn_full,
        gdn_contig=gdn_contig,
        cp_zz_contig=cp_zz_contig,
        cp_contig_zz=cp_contig_zz,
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
                schema="sft_gdn_seqcp_split_v1",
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
