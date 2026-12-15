"""Calibrate H200 BS128 hierarchical collectives, tensor ops, and EP8 vs EP16 MoE GEMMs.

Run on an 8-GPU H200 node with:
  torchrun --nproc_per_node=8 calibrate_bs128_hier.py <model_dir> <output.json>
"""
import argparse
from hashlib import sha256
import itertools
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.rotary_embedding import base as rotary
from sglang.srt.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration
from sglang.srt.runtime_context import SpawnRanks, get_parallel, publish
from sglang.srt.server_args import ServerArgs


def _graph_time_collective(invoke, verify, sync_fn, launches, trials=9):
    """Time an 8-GPU collective inside a CUDA graph (matching decode_collective_graph.py)."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        invoke()
    stream.synchronize()

    verify(stream)
    stream.synchronize()

    activation = torch.ones((128, 4096), dtype=torch.bfloat16, device="cuda")
    weight = torch.ones((4096, 128), dtype=torch.bfloat16, device="cuda")
    projected = torch.empty((128, 128), dtype=torch.bfloat16, device="cuda")
    with torch.cuda.stream(stream):
        sync_fn()
        torch.mm(activation, weight, out=projected)
    stream.synchronize()

    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        sync_fn()
        torch.mm(activation, weight, out=projected)
        start.record(stream)
        for _ in range(launches):
            invoke()
        end.record(stream)
    graph.replay()
    stream.synchronize()

    times = []
    for _ in range(trials):
        dist.barrier()
        torch.cuda.synchronize()
        graph.replay()
        end.synchronize()
        times.append(1000.0 * start.elapsed_time(end) / launches)
    return times


def measure_node_collectives(rank, host_group):
    """Measure 8-GPU intra-node sp_collective and PyNcclCommunicator ops."""
    device = torch.device("cuda", rank)
    nccl = PyNcclCommunicator(host_group, device)
    assert nccl.available, "PyNcclCommunicator unavailable on 8-GPU node"
    sync_buf = torch.zeros(1024, dtype=torch.bfloat16, device=device)

    def nccl_sync():
        with nccl.change_state(enable=True):
            nccl.all_reduce(sync_buf)

    max_bytes = 2 * 1024 * 1024
    plane = None
    sp_available = False
    sp_error = None
    try:
        plane = CustomAllReduceV2(
            group=host_group,
            device=device,
            max_push_size=max_bytes // 8,
            max_pull_blocks=0,
        )
        sp_available = bool(
            plane is not None
            and not plane.disabled
            and plane.has_multicast
            and plane.supports_push(nbytes=max_bytes // 8, num_blocks=33)
        )
    except Exception as exc:
        sp_error = repr(exc)

    # Confirm all 8 ranks agree on sp_available.
    flag = torch.tensor([int(sp_available)], dtype=torch.int32, device="cpu")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=host_group)
    sp_available = bool(flag.item())

    sp_mod = None
    if sp_available:
        from sglang.kernels.ops.communication import sp_collective
        sp_collective.register_comm(plane.obj)
        sp_mod = sp_collective

    rows_list = [32, 64, 128, 256]
    records = []
    try:
        for rows in rows_list:
            hidden = 4096
            nbytes = rows * hidden * 2
            numel = rows * hidden
            shard_numel = numel // 8

            # 1. PyNccl reduce_scatter, all_gather, all_reduce
            x_in = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
            shard_out = torch.empty((shard_numel,), dtype=torch.bfloat16, device=device)
            full_out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)

            def nccl_rs():
                with nccl.change_state(enable=True):
                    nccl.reduce_scatter(shard_out, x_in)

            def verify_nccl_rs(stream):
                x_in.fill_(rank + 1)
                shard_out.zero_()
                with torch.cuda.stream(stream):
                    nccl_rs()
                stream.synchronize()
                assert (shard_out == 36).all().item(), f"nccl_rs mismatch on rank {rank}"

            def nccl_ag():
                with nccl.change_state(enable=True):
                    nccl.all_gather(full_out, shard_out)

            def verify_nccl_ag(stream):
                shard_out.fill_(rank + 1)
                full_out.zero_()
                with torch.cuda.stream(stream):
                    nccl_ag()
                stream.synchronize()
                flat = full_out.view(8, shard_numel)
                assert all((flat[i] == i + 1).all().item() for i in range(8)), "nccl_ag mismatch"

            def nccl_ar():
                with nccl.change_state(enable=True):
                    nccl.all_reduce(x_in)

            def verify_nccl_ar(stream):
                x_in.fill_(rank + 1)
                with torch.cuda.stream(stream):
                    nccl_ar()
                stream.synchronize()
                assert (x_in == 36).all().item(), "nccl_ar mismatch"

            for op_name, fn, ver in (
                ("nccl_reduce_scatter", nccl_rs, verify_nccl_rs),
                ("nccl_all_gather", nccl_ag, verify_nccl_ag),
                ("nccl_all_reduce", nccl_ar, verify_nccl_ar),
            ):
                for launches in (1, 16):
                    x_in.zero_()
                    shard_out.zero_()
                    full_out.zero_()
                    times = _graph_time_collective(fn, ver, nccl_sync, launches)
                    records.append(dict(
                        op=op_name, backend="pynccl", ranks=8, rows=rows, hidden=hidden,
                        nbytes=nbytes, dtype="bfloat16", launches=launches, rank=rank,
                        median_us=median(times), samples_us=times,
                    ))

            # 2. sp_collective reduce_scatter_res and all_gather (if available)
            if sp_mod is not None:
                tunings = [(32, 256)]
                if rows == 128:
                    tunings.append((16, 256))
                for nb, bs in tunings:
                    tuning = sp_mod.Tuning(num_blocks=nb, block_size=bs)

                    def sp_rs(t=tuning):
                        sp_mod.reduce_scatter_res(8, x_in, shard_out, tuning=t)

                    def verify_sp_rs(stream, fn=sp_rs):
                        x_in.fill_(rank + 1)
                        shard_out.zero_()
                        with torch.cuda.stream(stream):
                            fn()
                        stream.synchronize()
                        assert (shard_out == 36).all().item(), f"sp_rs mismatch on rank {rank}"

                    def sp_ag(t=tuning):
                        sp_mod.all_gather(8, shard_out, full_out, tuning=t)

                    def verify_sp_ag(stream, fn=sp_ag):
                        shard_out.fill_(rank + 1)
                        full_out.zero_()
                        with torch.cuda.stream(stream):
                            fn()
                        stream.synchronize()
                        flat = full_out.view(8, shard_numel)
                        assert all((flat[i] == i + 1).all().item() for i in range(8)), "sp_ag mismatch"

                    for op_name, fn, ver in (
                        ("sp_reduce_scatter_res", sp_rs, verify_sp_rs),
                        ("sp_all_gather", sp_ag, verify_sp_ag),
                    ):
                        for launches in (1, 16):
                            x_in.zero_()
                            shard_out.zero_()
                            full_out.zero_()
                            times = _graph_time_collective(fn, ver, nccl_sync, launches)
                            records.append(dict(
                                op=op_name, backend="sp_collective", ranks=8, rows=rows, hidden=hidden,
                                nbytes=nbytes, dtype="bfloat16", num_blocks=nb, block_size=bs,
                                launches=launches, rank=rank, median_us=median(times), samples_us=times,
                            ))
    finally:
        if plane is not None:
            try:
                plane.close()
            except Exception:
                pass

    return dict(sp_available=sp_available, sp_error=sp_error, records=records)


@torch.inference_mode()
def measure_tensor_ops():
    """Measure torch.add (shard reduction) and hidden_states.clone() under CUDA graph."""
    evict = torch.empty(96 << 20, device="cuda", dtype=torch.uint8)
    results = []

    def time_op(fn, launches, cold):
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(launches):
                fn()
        g.replay()
        torch.cuda.synchronize()
        times = []
        for _ in range(15):
            if cold:
                evict.fill_(1)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            g.replay()
            end.record()
            end.synchronize()
            times.append(1000.0 * start.elapsed_time(end) / launches)
        return times

    for rows in (32, 64, 128, 256):
        shard_numel = rows * 4096 // 8
        pair = torch.randn((2, shard_numel), dtype=torch.bfloat16, device="cuda")
        out = torch.empty((shard_numel,), dtype=torch.bfloat16, device="cuda")
        for cold in (False, True):
            for launches in (1, 16):
                times = time_op(lambda: torch.add(pair[0], pair[1], out=out), launches, cold)
                results.append(dict(
                    op="torch_add", rows=rows, shard_nbytes=shard_numel * 2, dtype="bfloat16",
                    cold_l2=cold, launches=launches, median_us=median(times), samples_us=times,
                ))

    for rows in (64, 128):
        x = torch.randn((rows, 4096), dtype=torch.bfloat16, device="cuda")
        for cold in (False, True):
            for launches in (1, 16):
                times = time_op(lambda: x.clone(), launches, cold)
                results.append(dict(
                    op="tensor_clone", rows=rows, nbytes=rows * 4096 * 2, dtype="bfloat16",
                    cold_l2=cold, launches=launches, median_us=median(times), samples_us=times,
                ))
    return results


@torch.inference_mode()
def measure_moe_ep(directory, ep_size, rows=128, seed=397):
    """Measure BS128 MoE core for tp=16, ep=ep_size (moe_tp = 16 // ep_size)."""
    torch.manual_seed(seed)
    moe_tp = 16 // ep_size
    args = ServerArgs(
        model_path=directory, device="cuda", tp_size=16, ep_size=ep_size,
        page_size=64, mamba_ssm_dtype="bfloat16", kv_cache_dtype="fp8_e4m3",
    )
    publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
    cfg = ModelConfig.from_server_args(args)

    def mk(w, ranks_list, r=0):
        return SimpleNamespace(
            rank_in_group=r, world_size=w, is_first_rank=r == 0, is_last_rank=r == w - 1,
            device_group=None, cpu_group=None, ranks=ranks_list,
        )

    groups = dict(
        world_group=mk(16, list(range(16))),
        tp_group=mk(16, list(range(16))),
        attn_tp_group=mk(16, list(range(16))),
        moe_ep_group=mk(ep_size, list(range(0, 16, moe_tp))),
        moe_tp_group=mk(moe_tp, list(range(moe_tp))),
        pp_group=mk(1, [0]),
        moe_dp_group=mk(1, [0]),
        attn_cp_group=mk(1, [0]),
    )
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with (get_parallel().override(**groups), torch.device("meta"),
              patch.object(rotary, "_is_cuda", True),
              patch("sglang.srt.layers.logits_processor.triton_symm_mem_ag.MultimemAllGatherer", return_value=None)):
            model = Qwen3_5MoeForConditionalGeneration(cfg.hf_config)
    finally:
        torch.set_default_dtype(prev_dtype)

    with get_parallel().override(**groups):
        core = model.model.layers[0].mlp.experts.to_empty(device="cuda")
        w13, w2 = core.w13_weight, core.w2_weight
        slots, doubled, width = w13.shape
        intermediate = doubled // 2
        w13.normal_(std=width ** -0.5)
        w2.normal_(std=intermediate ** -0.5)
        verify_w13 = w13[:2].cpu().float()
        verify_w2 = w2[:2].cpu().float()
        core.quant_method.process_weights_after_loading(core)
        topk = cfg.hf_text_config.num_experts_per_tok
        x = torch.randn(rows, width, dtype=torch.bfloat16, device="cuda")
        weights = torch.rand(rows, topk, device="cuda").softmax(-1)

        def inputs(ids):
            return StandardDispatchOutput(x.clone(), None, StandardTopKOutput(weights, ids, None))

        # Numerical verification against reference fp32 F.linear.
        ids = torch.full((rows, topk), -1, dtype=torch.int32, device="cuda")
        ids[::2, 0] = 0
        ids[1::3, 1] = 1
        host_x = x.cpu().float()
        expected = torch.zeros_like(host_x)
        for expert in range(2):
            row, lane = (ids.cpu() == expert).nonzero(as_tuple=True)
            gate, up = F.linear(host_x[row], verify_w13[expert]).chunk(2, dim=-1)
            result = F.linear(F.silu(gate) * up, verify_w2[expert])
            expected[row] += result * weights.cpu()[row, lane, None]
        actual = core.run_moe_core(inputs(ids)).hidden_states.cpu().float()
        torch.testing.assert_close(actual, expected, atol=0.018, rtol=0.06)

        evict = torch.empty(96 << 20, device="cuda", dtype=torch.uint8)

        def time_ids(ids_tensor):
            hist = ids_tensor[ids_tensor >= 0].bincount(minlength=slots).tolist()
            batch = inputs(ids_tensor)
            core.run_moe_core(batch)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                core.run_moe_core(batch)
            times = []
            for _ in range(15):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                batch.hidden_states.copy_(x)
                evict.fill_(1)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) * 1000.0)
            return dict(counts=hist, median_us=median(times), samples_us=times)

        # 1. Fit grid for ExpertCost across EP1/EP2/EP4/EP8 (plus small validation for EP16).
        entries = []
        if ep_size in (1, 2, 4, 8):
            scale = slots // 64
            if scale == 1:
                active_points = [0, 1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 60, 64]
            else:
                active_points = sorted(set(
                    [0, 1, 2, 4, 8, 16]
                    + [p * scale for p in (8, 12, 16, 24, 32, 40, 48, 56, 60, 64)]
                ))
            for active in active_points:
                for dense in (False, True):
                    if active == 0 and dense:
                        continue
                    local = torch.randperm(slots, device="cuda")[:active]
                    lanes = min(topk, active)
                    assigned = rows * lanes if dense else active
                    ids_t = torch.full((rows, topk), -1, dtype=torch.int32, device="cuda")
                    if assigned:
                        indices = torch.arange(assigned, device="cuda")
                        ids_t[indices // lanes, indices % lanes] = local[indices % active].int()
                    ids_t = ids_t.gather(1, torch.rand(rows, topk, device="cuda").argsort(dim=1))
                    entries.append(time_ids(ids_t))
            limits = [x * scale for x in (8, 16, 32, 48, 64)]
            for limit, fraction in itertools.product(limits, [0.0625, 0.25, 0.5, 1.0]):
                ids_t = torch.rand(rows, limit, device="cuda").topk(min(limit, topk)).indices
                ids_t = F.pad(ids_t, (0, topk - ids_t.shape[1]), value=-1).int()
                ids_t.masked_fill_(torch.rand(rows, topk, device="cuda") >= fraction, -1)
                entries.append(time_ids(ids_t))

        # 2. Direct A/B synthetic BS128 routing comparison (same logits across EP sizes).
        synthetic_layers = []
        for layer in range(4):
            gen = torch.Generator(device="cpu").manual_seed(9000 + layer)
            logits = torch.randn(rows, 512, device="cpu", generator=gen)
            global_ids = logits.argsort(dim=-1, descending=True, stable=True)[..., :topk]
            rank_times = []
            for ep_rank in range(ep_size):
                lo, hi = ep_rank * slots, (ep_rank + 1) * slots
                local_ids = (global_ids - lo).masked_fill((global_ids < lo) | (global_ids >= hi), -1).int().cuda()
                rank_times.append(time_ids(local_ids))
            synthetic_layers.append(dict(
                layer=layer,
                max_rank_us=max(r["median_us"] for r in rank_times),
                mean_rank_us=sum(r["median_us"] for r in rank_times) / len(rank_times),
                ranks=rank_times,
            ))

        report = dict(
            seed=seed, eviction_mib=96, interleaved=bool(core.quant_method.w13_swiglu_interleaved),
            model="397B-A17B", tp_size=16, ep_size=ep_size, moe_tp_size=moe_tp,
            rows=rows, width=width, intermediate=intermediate, slots=slots, topk=topk,
            backend=str(core.quant_method.runner.runner_backend),
            device=torch.cuda.get_device_name(),
            entries=entries,
            synthetic_ab=synthetic_layers,
        )
        del model, core, w13, w2, x, weights, evict
        torch.cuda.empty_cache()
        return report


@torch.inference_mode()
def measure_attn_tp8_bs128(workload_paths):
    """Measure single-GPU H200 attn_tp=8, bs=128 projections, GDN recurrence, and FA3 decode."""
    root = Path(__file__).resolve().parents[1]
    for p in (root / "gpu_unit", root / "pkg", root / "eval"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from decode_gemm import measure as measure_gemm
    from decode_gdn import measure as measure_gdn
    from decode_fa3 import check as check_fa3
    from bs128_frozen import materialize_prompts
    from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import FlashInferGDNKernel

    torch.manual_seed(35)
    torch.set_num_threads(2)

    # 1. Projections (exact 96 MiB rotating-weight methodology of decode_projection_sm90.json)
    weight_window_bytes = 96 << 20
    proj_shapes = [
        (128, 4096, 2560),  # gdn_qkvz + attention_qkv at attn_tp=8, bs=128
        (128, 4096, 16),    # gdn_ba at attn_tp=8, bs=128
        (128, 1024, 4096),  # gdn_output + attention_output at attn_tp=8, bs=128
    ]
    projections = [
        measure_gemm(m, k, n, launches=12, weight_window_bytes=weight_window_bytes)
        for m, k, n in proj_shapes
    ]

    # 2. GDN recurrence (exact 8-state-pool methodology of decode_gdn_sm90.json)
    gdn_kernel = FlashInferGDNKernel()
    gdn_entries = [measure_gdn(gdn_kernel, 128, 2, 8)]

    # 3. Full Attention FA3 decode (rows=128, q_heads=4, kv_heads=1, head_dim=256, page_size=64, fp8)
    check_fa3(8, 4, 137, verify=True, page=64, decode_steps=32)
    probe_sha = sha256((root / "gpu_unit/decode_fa3.py").read_bytes()).hexdigest()
    fa3_grids = {}
    for wpath in workload_paths:
        raw = Path(wpath).read_bytes()
        prompts = materialize_prompts(raw)
        prompts_sha = sha256(prompts).hexdigest()
        lengths = [len(r["input_ids"]) for r in json.loads(prompts)]
        entries = []
        for step in range(1, 128):
            current = [n + step for n in lengths]
            entries.append(
                check_fa3(128, 4, max(current), page=64, decode_steps=step, lengths=current)
            )
        fa3_grids[prompts_sha] = dict(
            workload_name=Path(wpath).name,
            workload_sha256=sha256(raw).hexdigest(),
            prompts_sha256=prompts_sha,
            probe_sha256=probe_sha,
            layout=dict(
                tp=8, dp=1, attn_cp=2, rows=128, q_heads=4, kv_heads=1,
                head_dim=256, page_size=64, dtype="float8_e4m3fn",
                backend="flash_attn_with_kvcache/ver3",
            ),
            orders=[list(range(128))],
            entries=entries,
        )

    props = torch.cuda.get_device_properties(0)
    return dict(
        device=props.name,
        capability=[props.major, props.minor],
        sm_count=props.multi_processor_count,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        weight_window_mib=96,
        projections=projections,
        gdn=gdn_entries,
        fa3_grids=fa3_grids,
    )


def measure_custom_ar_v2(rank, host_group):
    """Measure 8-GPU intra-node CustomAllReduceV2.custom_all_reduce inside CUDA graph."""
    device = torch.device("cuda", rank)
    nccl = PyNcclCommunicator(host_group, device)
    assert nccl.available, "PyNcclCommunicator unavailable on 8-GPU node"
    sync_buf = torch.zeros(1024, dtype=torch.bfloat16, device=device)

    def nccl_sync():
        with nccl.change_state(enable=True):
            nccl.all_reduce(sync_buf)

    ca = CustomAllReduceV2(group=host_group, device=device)
    assert not ca.disabled, "CustomAllReduceV2 disabled on 8-GPU node"

    rows_list = [32, 64, 128, 256]
    records = []
    try:
        for rows in rows_list:
            hidden = 4096
            nbytes = rows * hidden * 2
            x_in = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)

            cfg_graph = ca._pick_config(nbytes, True)
            cfg_eager = ca._pick_config(nbytes, False)
            algo_name = cfg_graph.algo.algo_name if cfg_graph is not None else None
            use_mc = bool(cfg_graph.use_multicast) if cfg_graph is not None else False
            use_graph_ipc = bool(cfg_graph.use_graph) if cfg_graph is not None else False
            should_ar_eager = bool(ca.should_custom_ar(x_in))

            # Verify numerical exactness first (eager)
            x_in.fill_(rank + 1)
            out_check = ca.custom_all_reduce(x_in)
            torch.cuda.synchronize()
            assert (out_check == 36).all().item(), f"custom_ar_v2 mismatch on rank {rank}"

            for launches in (1, 16):
                stream = torch.cuda.Stream()
                activation = torch.ones((128, 4096), dtype=torch.bfloat16, device=device)
                weight = torch.ones((4096, 128), dtype=torch.bfloat16, device=device)
                projected = torch.empty((128, 128), dtype=torch.bfloat16, device=device)
                with torch.cuda.stream(stream):
                    nccl_sync()
                    torch.mm(activation, weight, out=projected)
                    ca.custom_all_reduce(x_in)
                stream.synchronize()

                start = torch.cuda.Event(enable_timing=True, external=True)
                end = torch.cuda.Event(enable_timing=True, external=True)
                graph = torch.cuda.CUDAGraph()
                with ca.capture():
                    with torch.cuda.graph(graph, stream=stream):
                        nccl_sync()
                        torch.mm(activation, weight, out=projected)
                        start.record(stream)
                        for _ in range(launches):
                            out_g = ca.custom_all_reduce(x_in)
                        end.record(stream)
                x_in.fill_(rank + 1)
                torch.cuda.synchronize()
                dist.barrier()
                graph.replay()
                stream.synchronize()
                if launches == 1:
                    assert (out_g == 36).all().item(), f"graph custom_ar_v2 mismatch on rank {rank}: got {out_g.flatten()[:4].tolist()}"
                x_in.zero_()
                torch.cuda.synchronize()

                times = []
                for _ in range(9):
                    dist.barrier()
                    torch.cuda.synchronize()
                    graph.replay()
                    end.synchronize()
                    times.append(1000.0 * start.elapsed_time(end) / launches)

                records.append(dict(
                    op="custom_ar_v2",
                    backend="custom_all_reduce_v2",
                    ranks=8,
                    rows=rows,
                    hidden=hidden,
                    nbytes=nbytes,
                    dtype="bfloat16",
                    launches=launches,
                    rank=rank,
                    has_multicast=bool(ca.has_multicast),
                    num_mc_blocks=ca.config.num_mc_blocks,
                    graph_algo=algo_name,
                    graph_use_multicast=use_mc,
                    graph_use_ipc=use_graph_ipc,
                    eager_algo=cfg_eager.algo.algo_name if cfg_eager is not None else None,
                    should_custom_ar=should_ar_eager,
                    median_us=median(times),
                    samples_us=times,
                ))
    finally:
        try:
            ca.close()
        except Exception:
            pass
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("output", type=Path)
    parser.add_argument("--moe-only", action="store_true",
                        help="Run single-GPU MoE ExpertCost calibration without distributed collectives")
    parser.add_argument("--ep-sizes", default="4,2,1",
                        help="Comma-separated EP sizes to calibrate in --moe-only mode (default: 4,2,1)")
    parser.add_argument("--attn-tp8-only", action="store_true",
                        help="Run single-GPU attn_tp=8, bs=128 projection/GDN/FA3 calibration")
    parser.add_argument("--workloads", nargs="*", default=[],
                        help="Workload JSON paths for --attn-tp8-only FA3 calibration")
    parser.add_argument("--custom-ar-v2-only", action="store_true",
                        help="Run 8-GPU intra-node CustomAllReduceV2 CUDA graph calibration")
    args = parser.parse_args()

    if args.attn_tp8_only:
        torch.cuda.set_device(0)
        rec = measure_attn_tp8_bs128(args.workloads)
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=2))
        tmp.replace(args.output)
        print("ATTN_TP8_CALIBRATION_DONE", args.output, flush=True)
        return

    if args.moe_only:
        torch.cuda.set_device(0)
        ep_sizes = [int(x.strip()) for x in args.ep_sizes.split(",") if x.strip()]
        out = {}
        for ep in ep_sizes:
            print(f"[calibrate_bs128_hier] Measuring moe_ep{ep} (slots={512 // ep}, inter={1024 // (16 // ep)})...", flush=True)
            rec = measure_moe_ep(args.model_dir, ep_size=ep)
            out[f"moe_ep{ep}"] = rec
            syn_max = [layer["max_rank_us"] for layer in rec["synthetic_ab"]]
            print(
                f"[calibrate_bs128_hier] moe_ep{ep}: interleaved={rec['interleaved']} backend={rec['backend']} "
                f"entries={len(rec['entries'])} synthetic_max_us={[round(v, 2) for v in syn_max]}",
                flush=True,
            )
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=2))
        tmp.replace(args.output)
        print("MOE_CALIBRATION_DONE", args.output, flush=True)
        return

    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 8:
        raise ValueError("Expected 8 local GPUs")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        host_group = dist.new_group(backend="gloo")
        world_ns = SimpleNamespace(
            local_rank=rank, cpu_group=host_group,
            barrier=lambda: dist.barrier(host_group),
        )
        if args.custom_ar_v2_only:
            with get_parallel().override(world_group=world_ns):
                recs = measure_custom_ar_v2(rank, host_group)
            gathered = [None] * 8 if rank == 0 else None
            dist.gather_object(recs, gathered, dst=0)
            if rank == 0:
                by_key = {}
                for rows_r in gathered:
                    for row in rows_r:
                        key = (row["op"], row["rows"], row["nbytes"], row["dtype"], row["launches"])
                        by_key.setdefault(key, []).append(row)
                agg = []
                for key, rows_per_rank in sorted(by_key.items()):
                    rows_per_rank.sort(key=lambda r: r["rank"])
                    trial_max = [max(trial) for trial in zip(*(r["samples_us"] for r in rows_per_rank), strict=True)]
                    s0 = rows_per_rank[0]
                    agg.append(dict(
                        op=s0["op"], backend=s0["backend"], ranks=8,
                        rows=s0["rows"], hidden=s0["hidden"], nbytes=s0["nbytes"],
                        dtype=s0["dtype"], launches=s0["launches"],
                        has_multicast=s0["has_multicast"],
                        num_mc_blocks=s0["num_mc_blocks"],
                        graph_algo=s0["graph_algo"],
                        graph_use_multicast=s0["graph_use_multicast"],
                        graph_use_ipc=s0["graph_use_ipc"],
                        eager_algo=s0["eager_algo"],
                        should_custom_ar=s0["should_custom_ar"],
                        max_rank_median_us=median(trial_max),
                        trial_max_us=trial_max,
                        rank_medians_us=[r["median_us"] for r in rows_per_rank],
                    ))
                report = dict(
                    device=torch.cuda.get_device_name(),
                    torch=torch.__version__,
                    nccl=list(torch.cuda.nccl.version()),
                    custom_ar_v2=agg,
                )
                tmp = args.output.with_suffix(".tmp")
                tmp.write_text(json.dumps(report, indent=2))
                tmp.replace(args.output)
                print("CUSTOM_AR_V2_CALIBRATION_DONE", args.output, flush=True)
            return

        with get_parallel().override(world_group=world_ns):
            comm = measure_node_collectives(rank, host_group)

        gathered = [None] * 8 if rank == 0 else None
        dist.gather_object(comm, gathered, dst=0)

        if rank == 0:
            # Aggregate 8-rank collective timings (median of max-across-ranks per trial).
            by_key = {}
            for item in gathered:
                for row in item["records"]:
                    key = (row["op"], row["backend"], row["rows"], row["nbytes"],
                           row["dtype"], row["launches"], row.get("num_blocks"), row.get("block_size"))
                    by_key.setdefault(key, []).append(row)
            agg_collectives = []
            for key, rows_per_rank in sorted(by_key.items(), key=lambda kv: str(kv[0])):
                rows_per_rank.sort(key=lambda r: r["rank"])
                trial_max = [max(trial) for trial in zip(*(r["samples_us"] for r in rows_per_rank), strict=True)]
                sample0 = rows_per_rank[0]
                entry = dict(
                    op=sample0["op"], backend=sample0["backend"], ranks=8,
                    rows=sample0["rows"], hidden=sample0["hidden"], nbytes=sample0["nbytes"],
                    dtype=sample0["dtype"], launches=sample0["launches"],
                    max_rank_median_us=median(trial_max),
                    trial_max_us=trial_max,
                    rank_medians_us=[r["median_us"] for r in rows_per_rank],
                )
                if "num_blocks" in sample0:
                    entry["num_blocks"] = sample0["num_blocks"]
                    entry["block_size"] = sample0["block_size"]
                agg_collectives.append(entry)

            tensor_ops = measure_tensor_ops()
            moe_ep8 = measure_moe_ep(args.model_dir, ep_size=8)
            moe_ep16 = measure_moe_ep(args.model_dir, ep_size=16)

            report = dict(
                device=torch.cuda.get_device_name(),
                torch=torch.__version__,
                nccl=list(torch.cuda.nccl.version()),
                sp_collective_available=gathered[0]["sp_available"],
                sp_collective_error=gathered[0]["sp_error"],
                node_collectives=agg_collectives,
                tensor_ops=tensor_ops,
                moe_ep8=moe_ep8,
                moe_ep16_ab=dict(
                    tp_size=16, ep_size=16, moe_tp_size=1,
                    rows=moe_ep16["rows"], width=moe_ep16["width"],
                    intermediate=moe_ep16["intermediate"], slots=moe_ep16["slots"],
                    topk=moe_ep16["topk"], interleaved=moe_ep16["interleaved"],
                    synthetic_ab=moe_ep16["synthetic_ab"],
                ),
            )
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2))
            tmp.replace(args.output)
            print("CALIBRATION_DONE", args.output, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
