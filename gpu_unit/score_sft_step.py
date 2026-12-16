"""Price a two-stage SFT trace and check rank memory budgets in the trusted process."""
from collections import Counter
import argparse
import json
from pathlib import Path

from price_sft_activity import measured_grouped_gemms, price
from price_sft_optimizer import price_hybrid_optimizer
from sft_device_capacity import compare
from sft_primitive_costs import PrimitiveCosts

_GIB = 1 << 30
# Per-rank HBM safety reserve deducted from raw pre-step device budgets (~136.53 GiB on H200).
# Empirically derived from 16xH200 native SFT logs (j304 Neon R1, sft-neon-final Neon R4,
# sft-astra-r4-diag Astra R4):
#   - +5.47 GiB (stage 0) / +7.05 GiB (stage 1) unmodeled PyTorch resident allocations
#     (63.15/64.73 GiB allocated after clear_memory vs 57.68 GiB modeled DDP buffers)
#   - +6.76 to +9.93 GiB dynamic non-PyTorch CUDA/NCCL/DeepEP/TileLang memory during training
#     beyond the 3.28 GiB pre-step overhead captured in budgets.json (10.04-13.21 GiB vs 3.28 GiB)
#   - ~2.5-3.0 GiB PyTorch expandable_segments allocator fragmentation slack
# Effective cap ~118.53 GiB cleanly intercepts Neon R4 (~119.6-122.7 GiB) and Astra R4 (~121.1 GiB)
# while passing Neon R1 (~85.6-88.6 GiB), control-3/4 (~105.7 GiB), and Astra R1 (~108.5 GiB).
HBM_SAFETY_RESERVE_BYTES = 18 * _GIB
# Empirically observed on real 16xH200 SFT Neon R5 (VPP=6, node-0:j320 + node-1:j429):
# Each additional virtual pipeline chunk introduces separate DDP param/grad buckets,
# interleaved P2P recv buffers, and expandable_segments allocator fragmentation (~1.2 GiB/extra chunk),
# causing VPP=6 (+2.74 GiB under 18 GiB base reserve) to saturate 143 GiB and trigger 30+ OOM retries/step.
VPP_EXTRA_CHUNK_RESERVE_BYTES = int(1.2 * _GIB)


def load(path):
    return json.loads(path.read_text())


def validate_backward(stream, layers, microbatches, cohorts, stage):
    # Recompute changes how often forward runs. Each layer still receives one
    # backward pass per microbatch, with the workload's original logical routes.
    n = len(layers) * microbatches
    required = Counter({name: n for name in ("router_bwd", "shared_bwd", "pre_mlp_norm_bwd",
                       "weighted_swiglu_bwd", "permute_bwd", "unpermute_bwd",
                       "deepep_dispatch_backward", "deepep_combine_backward")})
    full_attention = sum(layer % 4 == 0 for layer in layers) * microbatches
    required.update(attention_bwd=full_attention, gdn_bwd=n-full_attention)
    required["token_embedding_bwd" if stage == 0 else "final_norm_head_loss_bwd"] = microbatches
    actual = Counter(e["primitive"] for e in stream if "primitive" in e and
                     e["primitive"].endswith(("_bwd", "_backward")))
    cp_z2c_bwd = actual.pop("cp_zz_contig_bwd", 0)
    cp_c2z_bwd = actual.pop("cp_contig_zz_bwd", 0)
    if cp_z2c_bwd != cp_c2z_bwd:
        raise ValueError("Unbalanced CP zigzag<->contig backward redistributions")
    for alias in ("gdn_contig_bwd", "gdn_sep_bwd", "gdn_contig_sep_bwd"):
        count = actual.pop(alias, 0)
        if count:
            actual["gdn_bwd"] += count
    if actual != required:
        raise ValueError("Backward operations do not cover the full stage and loss")
    gemms = Counter(e["grouped_gemm"][0] for e in stream if "grouped_gemm" in e)
    if gemms["dgrad"] != 2*n or gemms["wgrad"] != 2*n or gemms["forward"] < 2*n:
        raise ValueError("Incomplete expert gradient or forward work")
    routes = Counter(tuple(e["operands"][1]) for e in stream if e.get("primitive") == "deepep_dispatch_backward")
    required_routes = Counter(cohorts[1+(layer-1)*microbatches+mb] for layer in layers for mb in range(microbatches))
    if routes != required_routes:
        raise ValueError("Backward expert dispatch does not match the independently executed workload")


def validate_attention_replay(stream, row, layers, microbatches):
    """Ensure attn_proj_only_fwd and core_attn_fwd appear only during backward recomputation and never replace forward attention."""
    replay_ops = {"attn_proj_only_fwd", "core_attn_fwd"}
    has_replay = any(e.get("primitive") in replay_ops for e in stream)
    if not has_replay:
        return
    trace = row.get("pipeline_trace")
    spans = row.get("phase_spans")
    if not isinstance(trace, list) or not isinstance(spans, list) or len(trace) != len(spans):
        raise ValueError("Missing phase metadata for attention replay validation")
    backward_positions = set()
    full_attn_layers = sum(layer % 4 == 0 for layer in layers)
    fwd_full_attn = 0
    for phase, (start, end) in zip(trace, spans):
        if phase[0] == "backward":
            backward_positions.update(range(start, end))
        elif phase[0] == "forward":
            fwd_events = stream[start:end]
            if any(e.get("primitive") in replay_ops for e in fwd_events):
                raise ValueError("Attention replay primitive is forbidden during forward phase")
            fwd_full_attn += sum(e.get("primitive") == "attention_fwd" for e in fwd_events)
    for idx, event in enumerate(stream):
        if event.get("primitive") in replay_ops and idx not in backward_positions:
            raise ValueError(f"{event['primitive']} occurred outside backward phase")
    if fwd_full_attn != full_attn_layers * microbatches:
        raise ValueError("Forward phase missing full attention_fwd calls")


def validate_deepep_replay(stream, row, layers, microbatches):
    """Ensure every forward phase runs full DeepEP dispatch & combine and cached dispatch occurs only in backward."""
    trace = row.get("pipeline_trace")
    spans = row.get("phase_spans")
    if not isinstance(trace, list) or not isinstance(spans, list) or len(trace) != len(spans):
        raise ValueError("Missing phase metadata for DeepEP replay validation")
    n = len(layers) * microbatches
    backward_positions = set()
    fwd_dispatch = 0
    fwd_combine = 0
    for phase, (start, end) in zip(trace, spans):
        if phase[0] == "backward":
            backward_positions.update(range(start, end))
        elif phase[0] == "forward":
            for event in stream[start:end]:
                prim = event.get("primitive")
                if prim == "deepep_dispatch_cached":
                    raise ValueError("deepep_dispatch_cached is forbidden during forward phase")
                if prim == "deepep_dispatch_forward":
                    fwd_dispatch += 1
                elif prim == "deepep_combine_forward":
                    fwd_combine += 1
    for idx, event in enumerate(stream):
        if event.get("primitive") == "deepep_dispatch_cached" and idx not in backward_positions:
            raise ValueError("deepep_dispatch_cached occurred outside backward phase")
    if fwd_dispatch != n:
        raise ValueError("Forward phase missing full deepep_dispatch_forward calls")
    if fwd_combine != n:
        raise ValueError("Forward phase missing full deepep_combine_forward calls")


def validate_gdn_contig(stream, row, layers, microbatches):
    """Verify strict per-phase CP zigzag<->contig layout invariants whenever split SeqCP primitives appear."""
    cp_prims = {
        "gdn_contig_fwd", "gdn_contig_bwd",
        "gdn_contig_sep_fwd", "gdn_contig_sep_bwd",
        "cp_zz_contig_fwd", "cp_contig_zz_fwd",
        "cp_zz_contig_bwd", "cp_contig_zz_bwd",
    }
    if not any(e.get("primitive") in cp_prims for e in stream):
        return
    trace = row.get("pipeline_trace")
    spans = row.get("phase_spans")
    if not isinstance(trace, list) or not isinstance(spans, list) or len(trace) != len(spans):
        raise ValueError("Missing phase metadata for GDN SeqCP validation")
    covered = set()
    require_zigzag = {
        "gdn_fwd", "gdn_bwd",
        "gdn_sep_fwd", "gdn_sep_bwd",
        "attention_fwd", "attention_bwd", "attn_proj_only_fwd", "core_attn_fwd",
        "token_embedding_fwd", "token_embedding_bwd",
        "final_norm_head_loss_fwd", "final_norm_head_loss_bwd",
    }
    for phase, (start, end) in zip(trace, spans):
        direction = phase[0]
        is_contig = False
        for idx in range(start, end):
            covered.add(idx)
            prim = stream[idx].get("primitive")
            if prim is None:
                continue
            if prim == "cp_zz_contig_fwd":
                if is_contig:
                    raise ValueError("cp_zz_contig_fwd called while already contiguous")
                is_contig = True
            elif prim == "cp_contig_zz_fwd":
                if not is_contig:
                    raise ValueError("cp_contig_zz_fwd called while already zigzag")
                is_contig = False
            elif prim == "cp_contig_zz_bwd":
                if direction != "backward" or is_contig:
                    raise ValueError("Invalid cp_contig_zz_bwd transition")
                is_contig = True
            elif prim == "cp_zz_contig_bwd":
                if direction != "backward" or not is_contig:
                    raise ValueError("Invalid cp_zz_contig_bwd transition")
                is_contig = False
            elif prim in ("gdn_contig_fwd", "gdn_contig_bwd", "gdn_contig_sep_fwd", "gdn_contig_sep_bwd"):
                if prim.endswith("_bwd") and direction != "backward":
                    raise ValueError(f"{prim} outside backward phase")
                if not is_contig:
                    raise ValueError(f"{prim} requires contiguous CP layout")
            elif prim in require_zigzag:
                if is_contig:
                    raise ValueError(f"{prim} requires zigzag CP layout")
        if is_contig:
            raise ValueError(f"Phase {phase[:2]} ended in contiguous CP layout")
    for idx, event in enumerate(stream):
        if event.get("primitive") in cp_prims and idx not in covered:
            raise ValueError(f"{event['primitive']} occurred outside a pipeline phase")


def score(args):
    data = Path(__file__).parent / "data"
    grouped = measured_grouped_gemms()
    grouped.update(measured_grouped_gemms(args.grouped))
    profiles = args.profiles
    streams = [load(args.activity / f"activity-{rank}.json") for rank in range(16)]
    mesh = price(streams, grouped, load(args.wire), load(profiles / "ddp_bucket_collectives.json"),
                 load(profiles / "resident.json"), PrimitiveCosts(data, profiles))
    ranks = []
    elements = load(args.elements)
    if len(elements) != 16:
        raise ValueError("Incomplete expected DDP shard geometry")
    route_rows = load(args.expected_routes)["records"]
    cohorts = [tuple(row["digest"] for row in cohort) for cohort in route_rows]
    if len(cohorts) != 385 or any(len(c) != 8 for c in cohorts) or len(set(cohorts)) != len(cohorts):
        raise ValueError("Incomplete independent EP8 routing reference")
    stages = {}
    for rank in range(16):
        row = load(args.activity / f"optimizer-{rank}.json")
        layers = row["layers"]
        if (row["rank"] != rank or row["microbatches"] != 8 or not layers or
                stages.setdefault(rank // 8, layers) != layers or row["optimizer_elements"] != elements[rank]):
            raise ValueError("Rank disagrees with the pipeline workload")
        validate_backward(streams[rank], layers, row["microbatches"], cohorts, rank // 8)
        validate_attention_replay(streams[rank], row, layers, row["microbatches"])
        validate_deepep_replay(streams[rank], row, layers, row["microbatches"])
        validate_gdn_contig(streams[rank], row, layers, row["microbatches"])
        us, opt_summary = price_hybrid_optimizer(
            row["optimizer_trace"], row["optimizer_placement"], data, 8, elements[rank]
        )
        def nbytes(n):
            if type(n) is not int or n < 0:
                raise ValueError("Invalid device byte count")
            return n
        opt_cuda_live = sum(nbytes(n) for n in row["optimizer_live_bytes"]["cuda"].values())
        placement = row.get("optimizer_placement") or {}
        if placement.get("use_precision_aware_optimizer") is True:
            main_b = 2 if placement.get("store_param_remainders") else 4
            m1_b = 2 if "bfloat16" in str(placement.get("exp_avg_dtype", "")) else 4
            m2_b = 2 if "bfloat16" in str(placement.get("exp_avg_sq_dtype", "")) else 4
            bytes_per_gpu_param = main_b + m1_b + m2_b
        else:
            bytes_per_gpu_param = 12
        min_opt_cuda_live = bytes_per_gpu_param * opt_summary["gpu_elements"]
        if opt_cuda_live < min_opt_cuda_live:
            raise ValueError("Reported GPU optimizer live bytes below physical minimum for resident shards")
        opt_cuda_extra = max(
            nbytes(row["optimizer_step_peak"]["cuda"]["extra_peak_bytes"]),
            4 * opt_summary["max_h2d_numel"],
            12 * opt_summary.get("max_streamed_batch_numel", 0),
        )
        ddp_buffers_bytes = sum(nbytes(n) for n in row["ddp_buffers"].values())
        sched_delta_bytes = nbytes(row["schedule_peak_delta_bytes"])
        resident = ddp_buffers_bytes + opt_cuda_live
        peak = resident + max(sched_delta_bytes, opt_cuda_extra)
        ranks.append(dict(
            rank=rank,
            optimizer_us=us,
            modeled_live_device_peak_bytes=peak,
            ddp_buffers_bytes=ddp_buffers_bytes,
            optimizer_gpu_live_bytes=opt_cuda_live,
            schedule_peak_delta_bytes=sched_delta_bytes,
        ))
    if sorted(stages[0] + stages[1]) != list(range(1, 49)) or len(stages[0]) + len(stages[1]) != 48:
        raise ValueError("Pipeline stages must cover the model layers in order")
    budgets = load(args.budgets)
    vpp_degree = 1
    first_trace = load(args.activity / "optimizer-0.json").get("pipeline_trace") or []
    if len(first_trace) > 16 and len(first_trace) % 16 == 0:
        vpp_degree = len(first_trace) // 16
    safety_reserve = getattr(args, "safety_reserve_bytes", None)
    if safety_reserve is None:
        safety_reserve = HBM_SAFETY_RESERVE_BYTES
    if vpp_degree > 1 and safety_reserve == HBM_SAFETY_RESERVE_BYTES:
        safety_reserve += (vpp_degree - 1) * VPP_EXTRA_CHUNK_RESERVE_BYTES
    capacity = compare(ranks, budgets, safety_reserve_bytes=safety_reserve)
    effective_budgets = capacity["effective_budgets_bytes"]
    for row in ranks:
        r = row["rank"]
        eff_budget = effective_budgets[r]
        headroom_b = eff_budget - row["modeled_live_device_peak_bytes"]
        row["raw_budget_bytes"] = budgets[r]
        row["safety_reserve_bytes"] = safety_reserve
        row["budget_bytes"] = eff_budget
        row["headroom_bytes"] = headroom_b
        row["over_budget_bytes"] = max(0, -headroom_b)
    stage0_headroom_gib = round(min(r["headroom_bytes"] for r in ranks if r["rank"] < 8) / float(_GIB), 3)
    stage1_headroom_gib = round(min(r["headroom_bytes"] for r in ranks if r["rank"] >= 8) / float(_GIB), 3)
    return dict(
        covered_mesh_us=mesh,
        rank_memory_and_optimizer=ranks,
        capacity=capacity,
        safety_reserve_bytes=safety_reserve,
        stage0_headroom_gib=stage0_headroom_gib,
        stage1_headroom_gib=stage1_headroom_gib,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("activity", "grouped", "wire", "profiles", "elements", "budgets", "expected_routes"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--safety-reserve-bytes", type=int, default=HBM_SAFETY_RESERVE_BYTES)
    print(json.dumps(score(parser.parse_args()), allow_nan=False))
