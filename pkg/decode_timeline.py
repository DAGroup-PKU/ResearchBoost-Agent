"""Replay calibrated decode events on per-rank streams and matched NCCL operations."""
from collections import Counter, defaultdict
from graphlib import TopologicalSorter
import json
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np
from decode_costs import joint_expert_events, kernel_lookup, measured_kernel_events


def network_lookup(data):
    curves = defaultdict(dict)
    for file in ("gpu_unit_node.json", "gpu_unit_xnode.json"):
        for row in json.loads((data / file).read_text())["cases"]:
            if row["case"] in ("coll_node", "coll_group4"):
                key = (False, row["ranks"], row["op"])
            elif row["case"] == "xnode" and row["op"].startswith("flat_"):
                key = (True, row["ranks"], row["op"][5:])
            else:
                continue
            curves[key][row["bytes"]] = row["gpu_us"]

    def duration(op, ranks, nbytes):
        cross = len({rank // 8 for rank in ranks}) > 1
        curve = curves.get((cross, len(ranks), op), {})
        if not curve or not min(curve) <= nbytes <= max(curve):
            raise ValueError(f"No measured network range for {op} {ranks} {nbytes} bytes")
        sizes = sorted(curve)
        return np.interp(np.log(nbytes), np.log(sizes), [curve[size] for size in sizes])

    return duration


# Layer observations carry geometry for diagnostics. The adjacent launch pays its cost.
_LAYER_LAUNCH = {"attention": "attention_geometry", "gdn": "gdn_geometry",
                 "moe": "expert_geometry", "ep4_fused": "ep4_geometry"}


_COLLECTIVE_OPS = (
    "all_reduce",
    "custom_ar_v2",
    "all_gather",
    "reduce_scatter",
    "sp_reduce_scatter_res",
    "sp_all_gather",
    "p2p_swap",
)


def _interp_curve(curve, nbytes):
    if not curve or not min(curve) <= nbytes <= max(curve):
        return None
    if nbytes in curve:
        return float(curve[nbytes])
    sizes = sorted(curve)
    return float(np.interp(np.log(nbytes), np.log(sizes), [curve[s] for s in sizes]))


def native_network_lookup(profile, *, launches, world_size=16, data=None):
    if world_size not in (8, 16) or len(profile["ranks"]) != world_size:
        raise ValueError(f"Incomplete native {world_size}-rank communicator profile")
    samples = defaultdict(dict)
    for rank, entries in enumerate(profile["ranks"]):
        for row in entries:
            if row["launches"] != launches:
                continue
            members = tuple(row["members"])
            key = (row["op"], members, (row["nbytes"], row["dtype"]))
            times = row["samples_us"]
            if (not times or any(not isfinite(t) or t <= 0 for t in times)
                    or row["median_us"] != median(times)):
                raise ValueError("Invalid synchronized native timing samples")
            if rank != row["rank"] or rank not in members or rank in samples[key]:
                raise ValueError("Invalid native collective timing")
            samples[key][rank] = times
    if not samples or any(set(key[1]) != set(values) for key, values in samples.items()):
        raise ValueError("Native collective timing is missing participants")
    costs = {}
    for key, ranks in samples.items():
        if len({len(times) for times in ranks.values()}) != 1:
            raise ValueError("Unaligned native timing trials")
        # A different rank can finish last on each synchronized graph replay.
        costs[key] = median(max(trial) for trial in zip(*ranks.values(), strict=True))

    data_dir = Path(data) if data else Path(__file__).resolve().parents[1] / "gpu_unit/data"
    sp_curves = defaultdict(dict)
    nccl_node_curves = defaultdict(dict)
    custom_ar_v2_curves = defaultdict(dict)
    xnode_swap_curve = {}
    xnode_flat_curves = defaultdict(dict)
    hier_path = data_dir / "decode_bs128_hier_ep8_sm90.json"
    if hier_path.exists():
        hier = json.loads(hier_path.read_text())
        if (hier.get("device") == profile.get("device")
                and hier.get("torch") == profile.get("torch")
                and list(hier.get("nccl", ())) == list(profile.get("nccl", ()))):
            for row in hier.get("node_collectives", []):
                if row.get("launches") != launches or row.get("ranks") != 8:
                    continue
                if row["backend"] == "sp_collective":
                    sp_curves[(row["op"], row["dtype"], row["num_blocks"], row["block_size"])][row["nbytes"]] = row["max_rank_median_us"]
                elif row["backend"] == "pynccl" and row["op"].startswith("nccl_"):
                    nccl_node_curves[(row["op"].removeprefix("nccl_"), row["dtype"])][row["nbytes"]] = row["max_rank_median_us"]
            for row in hier.get("attn_tp8_bs128", {}).get("custom_ar_v2", []):
                if row.get("launches") != launches or row.get("ranks") != 8:
                    continue
                if row.get("op") == "custom_ar_v2":
                    custom_ar_v2_curves[(row["op"], row["dtype"])][row["nbytes"]] = row["max_rank_median_us"]
            xnode_path = data_dir / "gpu_unit_xnode.json"
            if xnode_path.exists():
                for row in json.loads(xnode_path.read_text()).get("cases", []):
                    if row.get("case") == "xnode":
                        if row.get("op") == "swap":
                            xnode_swap_curve[row["bytes"]] = row["gpu_us"]
                        elif row.get("ranks") == 16 and row.get("op", "").startswith("flat_"):
                            xnode_flat_curves[row["op"].removeprefix("flat_")][row["bytes"]] = row["gpu_us"]

    def duration(op, members, args):
        members = tuple(members)
        args_tuple = tuple(args) if isinstance(args, (list, tuple)) else args
        key = (op, members, args_tuple)
        if key in samples:
            return costs[key]
        nodes = {r // 8 for r in members}
        # Intra-node 8-GPU NVLink collectives (sp_collective or PyNccl)
        if len(members) == 8 and len(nodes) == 1:
            if op in ("sp_reduce_scatter_res", "sp_all_gather") and len(args_tuple) == 4:
                nbytes, dtype, num_blocks, block_size = args_tuple
                val = _interp_curve(sp_curves.get((op, dtype, num_blocks, block_size), {}), nbytes)
                if val is not None:
                    return val
                # Interpolate num_blocks between measured tuning points at the same size/block_size.
                if block_size == 256:
                    pts = {}
                    for (c_op, c_dt, c_nb, c_bs), curve in sp_curves.items():
                        if (c_op, c_dt, c_bs) == (op, dtype, block_size):
                            v = _interp_curve(curve, nbytes)
                            if v is not None:
                                pts[c_nb] = v
                    if pts and min(pts) <= num_blocks <= max(pts):
                        ks = sorted(pts)
                        return float(np.interp(num_blocks, ks, [pts[k] for k in ks]))
            elif op in ("all_reduce", "reduce_scatter", "all_gather") and len(args_tuple) == 2:
                nbytes, dtype = args_tuple
                val = _interp_curve(nccl_node_curves.get((op, dtype), {}), nbytes)
                if val is not None:
                    return val
            elif op == "custom_ar_v2" and len(args_tuple) == 2:
                nbytes, dtype = args_tuple
                val = _interp_curve(custom_ar_v2_curves.get((op, dtype), {}), nbytes)
                if val is not None:
                    return val
        # Cross-node 2-rank rail collectives (8 concurrent bidirectional twin exchanges over RoCE)
        if len(members) == 2 and len(nodes) == 2 and len(args_tuple) == 2 and xnode_swap_curve:
            nbytes, dtype = args_tuple
            if op in ("all_gather", "reduce_scatter"):
                equiv_bytes = 4 * nbytes  # each rank sends/recvs nbytes/2 across 8 concurrent rails
            elif op in ("all_reduce", "p2p_swap"):
                equiv_bytes = 8 * nbytes  # each rank sends/recvs nbytes across 8 concurrent rails
            else:
                equiv_bytes = None
            if equiv_bytes is not None:
                val = _interp_curve(xnode_swap_curve, equiv_bytes)
                if val is not None:
                    return val
        # Cross-node 16-rank flat collectives (e.g. DP=2 without --enable-dp-lm-head).
        if len(members) == 16 and len(nodes) == 2 and len(args_tuple) == 2:
            nbytes, dtype = args_tuple
            val = _interp_curve(xnode_flat_curves.get(op, {}), nbytes)
            if val is not None:
                return val
        raise ValueError(f"No native collective calibration for {key}")
    return duration


def replay_profile(traces, data=None, *, network=None, kernel=None, attention_us=None):
    """Return covered critical-path time and its primitive breakdown across all ranks."""
    data = Path(data) if data else Path(__file__).resolve().parents[1] / "gpu_unit/data"
    kernel = kernel_lookup(data) if kernel is None else kernel
    network = network_lookup(data) if network is None else network
    predecessors = defaultdict(set)
    durations = {}
    participants = defaultdict(set)
    labels = {}
    rank_collectives = []
    arrivals = []
    multicast_signatures = {}
    previous_layers = defaultdict(set)
    tails = []
    for rank, events in enumerate(joint_expert_events(traces)):
        streams = {}
        active = 0
        ordinal = Counter()
        calls = Counter()
        layer_kind = None
        events = list(measured_kernel_events(events))
        for i, (op, name, args) in enumerate(events):
            if op in _LAYER_LAUNCH:
                layer_kind = "expert" if op in ("moe", "ep4_fused") else "attention"
                if i + 1 == len(events) or events[i + 1][0] != _LAYER_LAUNCH[op]:
                    raise ValueError(f"Missing {_LAYER_LAUNCH[op]} after {op} on rank {rank}")
                continue
            if op == "stream_switch":
                if active != name:
                    raise ValueError("Stream context mismatch")
                active = args
                continue
            if op == "ep8_fused":
                layer_kind = "expert"
            elif op in ("hopper_gdn", "gated_gqa4"):
                layer_kind = "attention"
            component = op
            node = (rank, i)
            deps = [streams[active]] if active in streams else []
            if op == "stream_wait":
                deps = [streams[s] for s in (name, args) if s in streams]
                target, us = name, 0
            elif op in _COLLECTIVE_OPS:
                group = tuple(name)
                if rank not in group:
                    raise ValueError("Collective on a nonmember rank")
                node = ("collective", group, ordinal[group])
                ordinal[group] += 1
                norm_args = tuple(args) if isinstance(args, list) else args
                if node in durations and durations[node][:2] != (op, norm_args):
                    raise ValueError("Collective order or size mismatch")
                arrivals.append((rank, node, streams.get(active)))
                if op in ("all_reduce", "custom_ar_v2", "sp_reduce_scatter_res", "reduce_scatter"):
                    previous_layers[node].add(layer_kind or "before_layer")
                    layer_kind = None
                participants[node].add(rank)
                calls[op] += 1
                us = network(op, group, norm_args)
                target = active
            elif op == "sampling" and name.startswith("distributed_sharded_sample"):
                group = tuple(range(8))
                if len(traces) != len(group) or args[3] != len(group):
                    raise ValueError("Invalid sharded sampler mesh")
                node = ("sampler", group, ordinal["sampler"])
                ordinal["sampler"] += 1
                if multicast_signatures.setdefault(node, (name, tuple(args))) != (name, tuple(args)):
                    raise ValueError("Ranks disagree on sharded sampling")
                participants[node].add(rank)
                arrivals.append((rank, node, streams.get(active)))
                component, us = kernel(op, name, args)
                if us is None:
                    raise ValueError(f"Missing calibration for {name}")
                calls[name] += 1
                op, target = name, active
            elif op == "nvls" and name in ("expert_and_poll", "projection_and_poll", "push_poll", "all_reduce_residual_norm"):
                plane, worker, rows, *options = args
                if len(traces) != 8 or worker != rank:
                    raise ValueError("Invalid TP8 multicast participant")
                group = tuple(range(8))
                node = ("nvls", group, sum(n for k, n in calls.items() if k.startswith("nvls_")))
                signature = (name, plane, rows, *options)
                if multicast_signatures.setdefault(node, signature) != signature:
                    raise ValueError("TP8 multicast ranks disagree on launch arguments")
                participants[node].add(rank)
                arrivals.append((rank, node, streams.get(active)))
                component, us = kernel(op, name, args)
                if us is None:
                    raise ValueError("Missing calibration for TP8 multicast reduction")
                calls[component] += 1
                op = component
                target = active
            else:
                item = kernel(op, name, args)
                if item is None:
                    raise ValueError(f"Unmodeled decode operation {op!r} on rank {rank}")
                component, us = item
                if us is None:
                    raise ValueError(f"Missing calibration for {item[0]}")
                target = active
            norm_args = tuple(args) if isinstance(args, list) else args
            durations[node] = (op, norm_args if op in _COLLECTIVE_OPS else None, us)
            labels[node] = component
            predecessors[node].update(deps)
            streams[target] = node
        tails.extend(streams.values())
        rank_collectives.append(dict(calls))
    if any(set(node[1]) != members for node, members in participants.items()):
        raise ValueError("Collective missing participants")
    # All ranks contribute predecessors to each shared collective node.
    if attention_us is not None:
        # Vectorize over context steps, not ranks: the last arrival at each
        # collective can change as the two paged attention costs vary.
        grid = np.asarray(attention_us, dtype=float)
        if (grid.ndim != 2 or grid.shape[0] != len(traces) or not grid.shape[1]
                or not np.all(np.isfinite(grid) & (grid > 0))):
            raise ValueError("Incomplete rank attention series")
        ends = {}
        work = np.zeros_like(grid)
        for node in TopologicalSorter(predecessors).static_order():
            start = 0.
            for prev in predecessors[node]:
                start = np.maximum(start, ends[prev])
            op, _, us = durations[node]
            if op == "attention_geometry":
                us = grid[node[0]]
            elif not isfinite(us) or us < 0:
                raise ValueError("Invalid calibrated duration")
            if isinstance(node[0], int):
                work[node[0]] += us
            ends[node] = start + us
        steps = np.zeros(grid.shape[1])
        for tail in tails:
            np.maximum(steps, ends[tail], out=steps)
        rank_comm_total = [0.0] * len(traces)
        rank_comm_xnode = [0.0] * len(traces)
        rank_comm_intranode = [0.0] * len(traces)
        for node, members in participants.items():
            if node[0] != "collective":
                continue
            _, _, comm_us = durations[node]
            is_xnode = len({r // 8 for r in node[1]}) > 1
            for r in members:
                rank_comm_total[r] += comm_us
                if is_xnode:
                    rank_comm_xnode[r] += comm_us
                else:
                    rank_comm_intranode[r] += comm_us
        return dict(steps_us=steps.tolist(), rank_kernel_work_us=work.mean(axis=1).tolist(),
                    collectives_per_rank=rank_collectives,
                    rank_comm_total_us=rank_comm_total,
                    rank_comm_xnode_us=rank_comm_xnode,
                    rank_comm_intranode_us=rank_comm_intranode)
    end_us = {}
    parent = {}
    for node in TopologicalSorter(predecessors).static_order():
        # Equal-duration paths can have different components. Resolve ties consistently.
        prev = max(predecessors[node], key=lambda d: (end_us[d], repr(d)), default=None)
        parent[node] = prev
        end_us[node] = (end_us[prev] if prev is not None else 0.) + durations[node][2]
    node = max(tails, key=lambda t: (end_us[t], repr(t)), default=None)
    elapsed = end_us[node] if node is not None else 0.
    components = Counter()
    while node is not None:
        if durations[node][2]:
            components[labels[node]] += durations[node][2]
        node = parent[node]
    wait_us = [Counter() for _ in rank_collectives]
    transfer_us = [Counter() for _ in rank_collectives]
    host_arrivals = defaultdict(list)
    for rank, sync, predecessor in arrivals:
        op, _, cost = durations[sync]
        arrived = end_us[predecessor] if predecessor is not None else 0.
        host_arrivals[(sync, rank // 8)].append(arrived)
        wait_us[rank][op] += max(0., end_us[sync] - cost - arrived)
        transfer_us[rank][op] += cost
    spreads = defaultdict(list)
    phase_spreads = defaultdict(list)
    for (sync, host), times in host_arrivals.items():
        spread = max(times) - min(times)
        spreads[(host, durations[sync][0])].append(spread)
        if sync in previous_layers:
            phases = previous_layers[sync]
            phase = next(iter(phases)) if len(phases) == 1 else "mixed"
            phase_spreads[(host, phase)].append(spread)
    skew = [dict(host=host, op=op, calls=len(values), mean_us=sum(values)/len(values))
            for (host, op), values in sorted(spreads.items())]
    by_phase = [dict(host=host, preceding_component=phase, calls=len(values), mean_us=sum(values)/len(values))
                for (host, phase), values in sorted(phase_spreads.items())]
    return dict(covered_us=elapsed, local_start_spread=skew, all_reduce_start_spread_by_phase=by_phase, critical_path_us=dict(components), collectives_per_rank=rank_collectives,
                rank_collective_wait_us=[dict(w) for w in wait_us],
                rank_collective_transfer_us=[dict(t) for t in transfer_us])


def replay(traces, data=None):
    return replay_profile(traces, data)["covered_us"]
