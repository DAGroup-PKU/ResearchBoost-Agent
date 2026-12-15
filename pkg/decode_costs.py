"""Single-rank serial kernel accounting for calibrated 397B decode primitives."""
from collections import Counter
import json
from pathlib import Path
from statistics import median

from expert_cost import ExpertCost
from gdn_pool_cost import GDNPoolCosts
from low_batch_cost import LowBatchCost


def joint_expert_events(traces):
    """Join an immediately consumed multicast expert launch using all eight rank workloads."""
    rewritten = [list(events) for events in traces]
    by_rank = []
    for rank, events in enumerate(rewritten):
        pairs = []
        for i, (op, layer, args) in enumerate(events[:-1]):
            if (op != "ep8_fused" or not isinstance(args, (tuple, list)) or len(args) != 4
                    or args[3] != "run_ep8_bkp_nvls_push"):
                continue
            next_op, name, poll = events[i + 1]
            if (next_op, name) != ("nvls", "poll"):
                raise ValueError("No adjacent poll for the calibrated expert multicast pair")
            slots, rows, counts, _ = args
            if len(poll) != 4 or tuple(poll[:3]) != ("moe", rank, rows):
                raise ValueError("Expert multicast poll does not match its producer")
            pairs.append((i, (layer, slots, rows, poll[3]), counts))
        by_rank.append(pairs)
    if not any(by_rank):
        return rewritten
    if len(by_rank) != 8:
        raise ValueError("Expert multicast requires eight ranks")
    for cohort in zip(*by_rank, strict=True):
        layer, slots, rows, write = signature = cohort[0][1]
        if any(sig != signature for _, sig, _ in cohort):
            raise ValueError("Mismatched expert multicast layer or layout")
        if sum(sum(c.values()) for _, _, c in cohort) != rows * 10:
            raise ValueError("Incomplete EP8 assignments")
        peak = max(len(counts) for _, _, counts in cohort)
        for rank, (i, _, _) in enumerate(cohort):
            rewritten[rank][i] = ("nvls", "expert_and_poll", ("moe", rank, rows, write, slots, peak))
            rewritten[rank][i + 1] = None
    return [[event for event in events if event is not None] for events in rewritten]


def measured_kernel_events(events):
    """Join adjacent projection and attention-plane poll measured together on TP8."""
    pending = None
    for event in events:
        op, name, args = event
        if pending is not None:
            if (op == "nvls" and name == "poll" and len(args) == 4
                    and tuple(args[:3]) == tuple(pending[2])):
                yield ("nvls", "projection_and_poll", args)
                pending = None
                continue
            yield pending
            pending = None
        if (op == "nvls" and name == "direct_push_n64" and len(args) == 3
                and args[0] == "attention" and args[2] == 8):
            pending = event
        else:
            yield event
    if pending is not None:
        yield pending


def projection_key(name, m, k, n, module, backend, layout, branch):
    dtype, stride, weight_dtype, weight_stride, bias = layout
    return (name, m, k, n, module, backend, dtype, tuple(stride),
            weight_dtype, tuple(weight_stride), bias, branch)


def kernel_lookup(data=None, *, low_batch_expert=None):
    data = Path(data) if data else Path(__file__).resolve().parents[1] / "gpu_unit/data"

    def table(kind, keys):
        entries = json.loads((data / f"decode_{kind}_sm90.json").read_text())["entries"]
        return {tuple(row[k] for k in keys): row["median_us"] for row in entries}

    gemm = table("projection", ("m", "k", "n"))
    transfer_projection = {}
    projection_path = data / "decode_seed_projection_sm90.json"
    if projection_path.exists():
        for row in json.loads(projection_path.read_text())["entries"]:
            fields = ("name", "m", "k", "n", "module", "backend", "layout", "branch")
            transfer_projection[projection_key(*(row[key] for key in fields))] = row["median_us"]
    conv = {}
    state_cost = {}
    for path in sorted(data.glob("decode_seed_gdn*_sm90.json")):
        transfers = json.loads(path.read_text())
        for row in transfers.get("state_access", []):
            state_cost[tuple(row["signature"])] = row["median_us"]
        for row in transfers.get("convolution", []):
            conv.setdefault((row["op"], tuple(row["signature"])), []).append(row["median_us"])
    pool_path = data / "decode_gdn_pool_sweep_sm90.json"
    pool_cost = GDNPoolCosts(json.loads(pool_path.read_text())["reports"]) if pool_path.exists() else None
    gdn = table("gdn", ("rows", "key_heads", "value_heads"))
    fa3 = {}
    for name in ("decode_fa3_sm90.json", "decode_fa3_pages_sm90.json", "decode_fa3_fixed_sm90.json",
                 "decode_fa3_router_steps_sm90.json"):
        path = data / name
        if not path.exists():
            continue
        for row in json.loads(path.read_text())["entries"]:
            rows, length = row["rows"], row["max_length"]
            lengths = row.get("sequence_lengths")
            if lengths is None:
                lengths = [length - i % min(length, 41) for i in range(rows)]
            geometry = row.get("page_geometry")
            key = (rows, row["q_heads"], row["kv_heads"], tuple(lengths), tuple(geometry) if geometry else None)
            fa3[key] = row["median_us"]
    gated_gqa4 = {}
    fp8_stores = {}
    for gated_path in (data / "decode_seed_gqa_sm90.json", data / "decode_bs8_captured_gqa_sm90.json"):
        if not gated_path.exists():
            continue
        for row in json.loads(gated_path.read_text())["entries"]:
            key = (tuple(row["sequence_lengths"]), tuple(row["page_geometry"]), row["variant"])
            gated_gqa4[key] = row["median_us"]
            for field in ("fp8_qkv_store", "fallback_store"):
                store = row.get(field)
                if store and "variant" in store:
                    signature = store["variant"], tuple(store["geometry"]), tuple(store["locations"])
                    fp8_stores[signature] = store["median_us"]
    expert = ExpertCost(json.loads((data / "decode_moe_sm90.json").read_text()))
    plain = data / "decode_moe_plain_fit_sm90.json"
    plain_expert = ExpertCost(json.loads(plain.read_text())) if plain.exists() else None
    hier_path = data / "decode_bs128_hier_ep8_sm90.json"
    ep_moe_experts = []
    tensor_op_curves = {}
    if hier_path.exists():
        hier = json.loads(hier_path.read_text())
        for key in ("moe_ep8", "moe_ep4", "moe_ep2", "moe_ep1"):
            if key in hier and hier[key].get("entries"):
                ep_moe_experts.append((bool(hier[key].get("interleaved", True)), ExpertCost(hier[key])))
        for row in hier.get("tensor_ops", []):
            if row.get("launches") != 16 or row.get("cold_l2") is not False:
                continue
            sz = row.get("shard_nbytes", row.get("nbytes"))
            if sz is not None:
                tensor_op_curves.setdefault((row["op"], row["dtype"]), {})[sz] = row["median_us"]
        attn_tp8 = hier.get("attn_tp8_bs128", {})
        for row in attn_tp8.get("projections", []):
            gemm.setdefault((row["m"], row["k"], row["n"]), row["median_us"])
        for row in attn_tp8.get("gdn", []):
            gdn.setdefault((row["rows"], row["key_heads"], row["value_heads"]), row["median_us"])
    sampling = {(r["op"], tuple(r["key"])): r["median_us"] for r in
                json.loads((data / "decode_sampling_sm90.json").read_text())["entries"]}
    gdn_fused_path = data / "decode_bs128_gdn_fused_proj_sm90.json"
    if gdn_fused_path.exists():
        gdn_fused = json.loads(gdn_fused_path.read_text())
        for row in gdn_fused.get("entries", []):
            gemm.setdefault((row["m"], row["k"], row["n"]), row["median_us"])
        for row in gdn_fused.get("logits_copies", []):
            sampling.setdefault((row["op"], tuple(row["key"])), row["median_us"])
    dp4_path = data / "decode_bs128_dp4_sm90.json"
    if dp4_path.exists():
        dp4_cal = json.loads(dp4_path.read_text())
        for row in dp4_cal.get("projections", []):
            gemm.setdefault((row["m"], row["k"], row["n"]), row["median_us"])
        for row in dp4_cal.get("gdn", []):
            gdn.setdefault((row["rows"], row["key_heads"], row["value_heads"]), row["median_us"])
        for row in dp4_cal.get("sampling", []):
            sampling.setdefault((row["op"], tuple(row["key"])), row["median_us"])
        for row in dp4_cal.get("logits_copies", []):
            sampling.setdefault((row["op"], tuple(row["key"])), row["median_us"])
    sampler_path = data / "decode_bs8_sharded_sampling_sm90.json"
    if sampler_path.exists():
        from math import isfinite
        for row in json.loads(sampler_path.read_text())["entries"]:
            samples = row["samples_us"]
            if (row["ranks"] != 8 or row["draws"] != 2048 or len(samples) != 240 or
                    any(not isfinite(t) or t <= 0 for t in samples) or median(samples) != row["median_us"] or
                    not 0 <= row["max_logprob_error"] <= .01 or not abs(row["standardized_count"]) <= 5):
                raise ValueError("Invalid native sampler calibration")
            sampling[(row["op"], tuple(row["key"]))] = row["median_us"]
    ep4 = {}
    for file in ("low_batch_ep4_sm90.json", "low_batch_rep4_sm90.json"):
        if not (data / file).exists():
            continue
        measurements = json.loads((data / file).read_text())
        for pattern in ("skewed", "mixed"):
            for variant, sample in measurements[pattern].items():
                for work, us in zip(sample["work_by_rank"], sample["rank_median_us"], strict=True):
                    key = (variant, sample["width"], sample["rows"], tuple(map(tuple,work)))
                    ep4.setdefault(key, []).append(us)
    curves={}
    fitted=data/"low_batch_ep4_cost_sm90.json"
    if fitted.exists():
        for entry in json.loads(fitted.read_text())["entries"]:
            curves[(entry["variant"],entry["width"],entry["rows"])]=LowBatchCost.from_record(entry)
    ep8 = {}
    ep8_fit = data / "low_batch_ep8_cost_sm90.json"
    if ep8_fit.exists():
        record = json.loads(ep8_fit.read_text())
        for slots, entry in record["entries"].items():
            ep8[(int(slots), record["rows"])] = LowBatchCost.from_record(entry)

    boundary_path = data / "decode_bs8_boundaries_sm90.json"
    boundaries = json.loads(boundary_path.read_text()) if boundary_path.exists() else {}
    reduce_path = data / "decode_bs8_custom_reduce_sm90.json"
    reduce_cost = {}
    if reduce_path.exists():
        r = json.loads(reduce_path.read_text())
        reduce_cost[(r["rows"], *r["signature"], 1e-6, 0.0, True)] = r["max_rank_median_us"]
    joint_path = data / "decode_bs8_ep8_multicast_sm90.json"
    joint = {r["write"]: r for r in json.loads(joint_path.read_text())["entries"]} if joint_path.exists() else {}
    fused_decode = {}
    for fused_path in (data / "decode_ep8_fused_sm90.json", data / "decode_bs8_embedding_sm90.json",
                       *sorted(data.glob("decode_bs8_gdn_pool*_sm90.json"))):
        if not fused_path.exists():
            continue
        for row in json.loads(fused_path.read_text())["entries"]:
            fused_decode[(row["op"], json.dumps(row["signature"]))] = row["median_us"]

    def lookup(op, name, args):
        if op in ("projection", "lm_head_mm"):
            if op == "projection" and len(args) > 3:
                duration = transfer_projection.get(projection_key(name, *args))
            else:
                duration = gemm.get(tuple(args))
            component = name if op == "projection" else op
        elif op in ("sampling", "logits_copy"):
            duration = sampling.get((name, tuple(args)))
            component = name
        elif op == "ep4_geometry":
            width, rows, work = args
            observed = ep4.get((name,width,rows,tuple(map(tuple,work))))
            duration = median(observed) if observed else None
            if duration is None and (name,width,rows) in curves:
                duration = curves[(name,width,rows)].estimate({slot:(a,b,c) for slot,a,b,c in work})
            component = "ep4_fused_experts"
        elif op == "nvls":
            component, duration = "nvls_" + name, None
            if name == "all_reduce_residual_norm" and args[0] == "custom_ar":
                duration = reduce_cost.get(tuple(args[2:]))
            elif name == "expert_and_poll":
                plane, rank, rows, write, slots, peak = args
                curve = joint.get(write)
                if (plane == "moe" and 0 <= rank < 8 and (rows, slots) == (8, 21)
                        and curve and curve["min_active"] <= peak <= curve["max_active"]):
                    duration = curve["base_us"] + peak * curve["per_active_us"]
            elif name == "embed_norm" and len(args) == 6:
                duration = fused_decode.get((name, json.dumps(args[3:])))
            elif name == "projection_and_poll" and len(args) == 4:
                plane, rank, rows, write = args
                if plane == "attention" and 0 <= rank < 8 and rows == 8:
                    duration = boundaries.get(f"projection_and_poll_write_{int(write)}")
            elif name == "push_poll" and len(args) == 5:
                plane, rank, rows, write, fp32 = args
                if plane == "moe" and 0 <= rank < 8 and rows == 8:
                    dtype = "float32" if fp32 else "bfloat16"
                    duration = boundaries.get(f"moe_push_poll_torch.{dtype}_write_{int(write)}")
        elif op == "ep8_fused":
            duration = None
            # Older event logs contain counts alone and cannot identify the launched kernel.
            if isinstance(args, (tuple, list)):
                slots, rows, counts = args[:3]
                variant = "run_ep8_bkp" if slots else "run_ep8"
                calibrated = len(args) == 3 or (len(args) == 4 and args[3] == variant)
                if calibrated:
                    ranges = {slot: (0, 4, count) for slot, count in counts.items()}
                    curve = ep8.get((slots, rows))
                    if curve is not None:
                        duration = curve.estimate(ranges)
                    elif slots > 0:
                        pos = sorted(s for s, r in ep8 if s > 0 and r == rows)
                        lo = max((s for s in pos if s < slots), default=None)
                        hi = min((s for s in pos if s > slots), default=None)
                        if lo is not None and hi is not None:
                            lo_est = ep8[(lo, rows)].estimate(ranges)
                            hi_est = ep8[(hi, rows)].estimate(ranges)
                            if lo_est is not None and hi_est is not None:
                                duration = lo_est + (slots - lo) / (hi - lo) * (hi_est - lo_est)
            component = "ep8_fused_experts"
        elif op == "expert_geometry":
            geometry, counts = args[:2]
            interleaved = len(args) == 2 or args[2]
            model = expert if interleaved else plain_expert
            duration = model.duration(geometry, counts) if model is not None else None
            if duration is None:
                for ep_interleaved, ep_model in ep_moe_experts:
                    if ep_interleaved == interleaved:
                        duration = ep_model.duration(geometry, counts)
                        if duration is not None:
                            break
            if low_batch_expert is not None and len(args) == 3:
                measured = low_batch_expert.duration(geometry, counts, args[2])
                if measured is not None:
                    duration = measured
            component = "routed_experts"
        elif op in ("torch_add", "tensor_clone"):
            if op == "tensor_clone" and len(args) == 3:
                rows, hidden, dtype = args
                itemsize = 2 if dtype in ("bfloat16", "float16") else 4 if dtype == "float32" else 1
                nbytes = rows * hidden * itemsize
            else:
                nbytes, dtype = args
            curve = tensor_op_curves.get((op, dtype), {})
            if not curve or not min(curve) <= nbytes <= max(curve):
                duration = None
            elif nbytes in curve:
                duration = curve[nbytes]
            else:
                import numpy as np
                sizes = sorted(curve)
                duration = float(np.interp(np.log(nbytes), np.log(sizes), [curve[s] for s in sizes]))
            component = op
        elif op in ("gdn_conv", "gdn_fused_conv", "gdn_unpack"):
            component = op
            samples = conv.get((op, tuple(args)))
            duration = median(samples) if samples else None
            if duration is None and pool_cost and op != "gdn_unpack":
                duration = pool_cost.lookup(op, args)
        elif op in ("hopper_gdn", "hopper_lm_head"):
            component, duration = op, fused_decode.get((op, json.dumps(args)))
            if duration is None and pool_cost and op == "hopper_gdn":
                duration = pool_cost.lookup(op, args)
        elif op == "gdn_geometry":
            rows, kh, vh, kd, vd = args[:5]
            if len(args) == 6:
                duration = state_cost.get(tuple(args[5]))
                if duration is None and pool_cost:
                    duration = pool_cost.lookup(op, args[5])
            else:
                duration = gdn.get((rows, kh, vh)) if kd == vd == 128 else None
            component = "gdn_recurrence"
        elif op == "fp8_qkv_store":
            duration = None
            if len(args) == 3:
                variant, geometry, locations = args
                duration = fp8_stores.get((variant, tuple(geometry), tuple(locations)))
            component = op
        elif op == "gated_gqa4":
            rows, heads, kv_heads, dim, lengths, pages, variant = args
            key = (tuple(lengths), tuple(pages), variant)
            duration = gated_gqa4.get(key) if (rows, heads, kv_heads, dim) == (len(lengths), 4, 1, 256) else None
            component = op
        elif op == "attention_geometry":
            rows, qh, kvh, dim, lengths = args[:5]
            geometry = tuple(args[5]) if len(args) == 6 else None
            key = (rows, qh, kvh, tuple(lengths), geometry)
            duration = fa3.get(key) if dim == 256 else None
            component = "paged_fa3"
        else:
            return None
        if op in ("lm_head_mm", "sampling", "logits_copy"):
            duration = fused_decode.get((op, json.dumps([name, args])), duration)
        return component, duration

    return lookup


def calibrated_components(events, data=None):
    lookup = kernel_lookup(data)
    component_us = Counter()
    missing = Counter()
    for event in events:
        result = lookup(*event)
        if result is None:
            continue
        component, duration = result
        if duration is None:
            missing[component] += 1
        else:
            component_us[component] += duration
    return dict(serial_component_us=dict(component_us), uncalibrated_calls=dict(missing))
