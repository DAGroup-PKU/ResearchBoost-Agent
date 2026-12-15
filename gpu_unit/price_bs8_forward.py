"""Price raw BS8 event traces in a process without the submitted framework."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from decode_timeline import native_network_lookup, replay_profile
from decode_costs import joint_expert_events, kernel_lookup, measured_kernel_events


def validate_expert_work(traces, expected, residency):
    """Recover logical expert loads across owners and replicas before timing any operations."""
    if len(expected) != 60 or len(traces) != 8 or len(residency) != 8:
        raise ValueError("Incomplete expert mesh")
    actual = [[0] * 512 for _ in expected]
    for rank, trace in enumerate(traces):
        seen = set()
        for op, layer, data in trace:
            if op not in ("expert_geometry", "ep8_fused"):
                continue
            if type(layer) is not int or not 0 <= layer < 60 or layer in seen:
                raise ValueError("Invalid expert layer")
            seen.add(layer)
            labels = residency[rank]["layers"][layer]
            if 'backends' in residency[rank]:
                backend = residency[rank]['backends'][layer]
                if backend == 'grouped':
                    if (op != 'expert_geometry' or tuple(data[0]) != (8, 4096, 1024, 64, 10)
                            or data[2] is not True):
                        raise ValueError('Grouped launch differs from observed operand partition')
                elif (backend != 'ep8' or op != 'ep8_fused' or len(data) != 4
                      or data[3] != ('run_ep8_bkp' if len(labels) > 64 else 'run_ep8')):
                    raise ValueError('Launch differs from fixed calibrated device binding')
            if op == "ep8_fused":
                if len(labels) != 64 + data[0] or data[1] != 8:
                    raise ValueError("Inconsistent fused expert layout")
                slots = data[2].items()
            else:
                if len(data[1]) != len(labels):
                    raise ValueError("Inconsistent grouped expert layout")
                slots = enumerate(data[1])
            for slot, count in slots:
                if (type(slot) is not int or not 0 <= slot < len(labels)
                        or type(count) is not int or not 0 <= count <= 8):
                    raise ValueError("Invalid physical expert work")
                expert = labels[slot]
                if type(expert) is not int or not 0 <= expert < 512:
                    raise ValueError("Invalid resident expert")
                actual[layer][expert] += count
        if len(seen) != 60:
            raise ValueError("Missing expert layer")
    if actual != expected:
        raise ValueError("Trace disagrees with independent logical expert loads")


def validate_token_dispatch(traces, physical, expected, residency, weights=None, oracle=None):
    """Reconstruct each token's ordered top-k from the physical slots that performed work."""
    if len(physical) != 8 or len(expected) != 60:
        raise ValueError("Incomplete per-token routing observations")
    from math import isclose
    occupied = [[[False] * 10 for _ in range(8)] for _ in range(60)]
    if oracle is not None and (not weights or len(weights) != 8):
        raise ValueError('Missing observed mixture coefficients')
    contributions = [[set() for _ in range(8)] for _ in range(60)]
    for rank, (layers, trace) in enumerate(zip(physical, traces, strict=True)):
        if len(layers) != 60:
            raise ValueError("Missing rank-local dispatch")
        for op, layer, data in trace:
            if op not in ("expert_geometry", "ep8_fused"):
                continue
            labels = residency[rank]["layers"][layer]
            counts = Counter()
            if len(layers[layer]) != 8:
                raise ValueError("Missing token rows")
            for row, (slots, experts) in enumerate(zip(layers[layer], expected[layer], strict=True)):
                if len(slots) != 10 or len(experts) != 10:
                    raise ValueError("Incomplete top-k")
                for i, slot in enumerate(slots):
                    if type(slot) is not int or not -1 <= slot < len(labels):
                        raise ValueError("Invalid routed slot")
                    if oracle is not None:
                        coefficient = weights[rank][layer][row][i]
                        reference = oracle[layer][row]
                        if not isclose(coefficient, reference[i], rel_tol=1e-4, abs_tol=1e-6):
                            raise ValueError('Wrong mixture coefficient')
                    if slot >= 0:
                        logical = labels[slot]
                        if (occupied[layer][row][i] or logical in contributions[layer][row]
                                or logical != experts[i]):
                            raise ValueError("Incorrect per-token routing")
                        contributions[layer][row].add(logical)
                        occupied[layer][row][i] = True
                        counts[slot] += 1
            measured = data[2] if op == "ep8_fused" else dict(enumerate(data[1]))
            if counts != Counter(measured):
                raise ValueError("Per-token dispatch differs from priced physical work")
    if not all(all(token) for layer in occupied for token in layer):
        raise ValueError("Incomplete distributed top-k")


def price(args, steps, *, route_counts=None, route_ids=None, residency=None):
    expert_curve = None
    if args.expert_grid:
        from low_batch_expert_cost import LowBatchExpertCost, validate_expert_grid
        fit, held = (json.loads(path.read_text()) for path in args.expert_grid)
        accuracy = validate_expert_grid(fit, held)
        if not accuracy["passed"]:
            raise ValueError(f"Rank-local expert cost failed holdout: {accuracy}")
        expert_curve = LowBatchExpertCost(fit)
    cost = kernel_lookup(args.data, low_batch_expert=expert_curve)
    network = None
    if args.native_network:
        network = native_network_lookup(json.loads(args.native_network.read_text()), launches=16, world_size=8)
    result = []
    fused_signatures = set()
    collective_signatures = set()
    for step, row in enumerate(steps):
        if step != row["step"] or len(row["traces"]) != 8:
            raise ValueError("Expected ordered eight-rank steps")
        traces = row["traces"]
        if route_counts is not None:
            validate_expert_work(traces, route_counts[step], residency)
        if route_ids is not None:
            validate_token_dispatch(traces, row["routed_slots"], route_ids[step], residency)
        ranks = []
        for trace, joint_trace in zip(traces, joint_expert_events(traces), strict=True):
            layer_counts, components, missing = {}, Counter(), Counter()
            device_entries = Counter()
            for event in trace:
                op, layer, data = event
                if op == "nvls":
                    device_entries["/".join((layer, data[0]))] += 1
                    if layer == "embed_norm":
                        fused_signatures.add(json.dumps([layer, data[3:]]))
                if op == "ep8_fused" and len(data) == 4:
                    device_entries[data[3]] += 1
                if op in ("ep8_fused", "expert_geometry"):
                    if layer in layer_counts:
                        raise ValueError("Multiple expert launches for one layer")
                    layer_counts[layer] = sum(data[2].values()) if op == "ep8_fused" else sum(data[1])
                if op in ("hopper_gdn", "hopper_lm_head"):
                    fused_signatures.add(json.dumps([op, data]))
                if op in ("lm_head_mm", "sampling", "logits_copy"):
                    fused_signatures.add(json.dumps([op, [layer, data]]))
                if op in ("all_reduce", "all_gather", "reduce_scatter"):
                    nbytes, dtype = data
                    collective_signatures.add((op, tuple(layer), nbytes, dtype))
            for event in measured_kernel_events(joint_trace):
                priced = cost(*event)
                if priced is not None:
                    name, us = priced
                    if us is None:
                        missing[name] += 1
                    else:
                        components[name] += us
            if set(layer_counts) != set(range(60)):
                raise ValueError("Missing expert work for a decode layer")
            ranks.append(dict(assignments=[layer_counts[i] for i in range(60)],
                              events=dict(Counter(ev[0] for ev in trace)), device_entries=dict(device_entries), covered_us=dict(components),
                              unpriced_calls=dict(missing)))
        if any(sum(r["assignments"][layer] for r in ranks) != 80 for layer in range(60)):
            raise ValueError("Mismatch in total expert assignments across ranks")
        record = dict(step=step, workload_sha256=row["workload_sha256"], ranks=ranks)
        if args.prepared_nvls:
            from sglang_nvls import validate_rank_handoffs
            record["validated_boundary_events_per_rank"] = validate_rank_handoffs(traces)
        if network is not None:
            record["device_timeline"] = replay_profile(traces, args.data, network=network, kernel=cost)
        result.append(record)
    if len(result) != 4:
        raise ValueError("Expected four decode steps")
    return dict(steps=result, collective_signatures=[dict(op=op, members=members, nbytes=nbytes, dtype=dtype)
                for op, members, nbytes, dtype in sorted(collective_signatures)], fused_signatures=list(map(json.loads, sorted(fused_signatures))))


def tuples(value):
    if isinstance(value, list):
        return tuple(tuples(item) for item in value)
    if isinstance(value, dict):
        return {int(key): tuples(item) for key, item in value.items()}
    return value


def read_traces(stream, expected_hashes):
    if len(expected_hashes) != 4:
        raise ValueError("Expected four independently pinned workload digests")
    for index, line in enumerate(stream):
        raw = json.loads(line)
        if (index >= len(expected_hashes) or set(raw).difference(('route_weights',)) != {"step", "traces", "workload_sha256", "routed_slots"}
                or raw["workload_sha256"] != expected_hashes[index]):
            raise ValueError("Trace does not match pinned workload")
        raw["traces"] = tuples(raw["traces"])
        yield raw


def add_price_options(parser):
    parser.add_argument("--expert-grid", nargs=2, type=Path, metavar=("FIT", "HOLDOUT"))
    parser.add_argument("--native-network", type=Path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("trace", "hashes", "data", "output"):
        parser.add_argument(field, type=Path)
    add_price_options(parser)
    parser.add_argument("--prepared-nvls", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--expected-routes", type=Path, required=True)
    parser.add_argument("--dispatch-report", type=Path)
    parser.add_argument("--expected-ids", type=Path, required=True)
    parser.add_argument("--residency", type=Path, required=True)
    parser.add_argument('--expected-weights', type=Path)
    args = parser.parse_args()
    weights = json.loads(args.expected_weights.read_text()) if args.expected_weights else None
    hashes = json.loads(args.hashes.read_text())
    expected = json.loads(args.expected_ids.read_text())
    counts = json.loads(args.expected_routes.read_text())
    residency = json.loads(args.residency.read_text())
    checked = []
    with args.trace.open() as stream:
        for step, row in enumerate(read_traces(stream, hashes)):
            if row["step"] != step:
                raise ValueError("Unexpected dispatch step")
            try:
                validate_expert_work(row['traces'], counts[step], residency)
                validate_token_dispatch(row['traces'], row['routed_slots'], expected[step], residency,
                                        row.get('route_weights'), None if weights is None else weights[step])
            except ValueError as exc:
                print(str(exc), file=sys.stderr)
                sys.exit(43)
            checked.append(row["workload_sha256"])
    if checked != hashes:
        raise ValueError("Incomplete dispatch observation")
    if args.dispatch_report:
        args.dispatch_report.write_text(json.dumps(dict(workload_sha256=checked, checked_steps=len(checked),
                                                layers_per_step=60, tokens_per_layer=8, topk=10)))
    try:
        with args.trace.open() as stream:
            result = price(args, read_traces(stream, hashes))
    except ValueError as exc:
        if str(exc).startswith(('Missing calibration for ', 'No native collective calibration for ',
                                'No measured network range for ')):
            sys.exit(44)
        raise
    args.output.write_text(json.dumps(result, allow_nan=False))
