"""Attribute independently measured device work to the archived PP execution order."""
from collections import Counter
from contextlib import contextmanager
from graphlib import TopologicalSorter
from math import isfinite
from statistics import median

import torch


class PhaseCosts:
    def __init__(self):
        self.phases = []
        self.execution = []
        self.activity = []
        self.current = None

    @contextmanager
    def phase(self, direction, microbatch):
        if self.current is not None:
            raise RuntimeError("Nested pipeline phase")
        self.current = dict(direction=direction, microbatch=microbatch, us=Counter(), missing=Counter(), calls=Counter())
        try:
            yield
            self.phases.append(self.current)
            self.execution.append(self.current)
        finally:
            self.current = None

    def add(self, operation, duration, *, expert_group=None):
        if self.current is None:
            raise RuntimeError("Device operation outside a pipeline phase")
        self.current["calls"][operation] += 1
        if isinstance(duration, dict) and set(duration) == {"operands"}:
            event = dict(primitive=operation, operands=duration["operands"])
            if expert_group is not None:
                event["members"] = expert_group
            self.activity.append(event)
            return
        if duration is None:
            self.current["missing"][operation] += 1
            if expert_group is None:
                self.activity.append(dict(unpriced=operation))
        elif isfinite(duration) and duration >= 0:
            self.current["us"][operation] += duration
            if expert_group is None:
                if self.activity and "compute_us" in self.activity[-1]:
                    self.activity[-1]["compute_us"] += duration
                else:
                    self.activity.append(dict(compute_us=duration))
        else:
            raise ValueError("Invalid device calibration")
        if expert_group is not None:
            exchange = dict(expert_exchange=operation, members=expert_group, elapsed_us=duration)
            if duration is None:
                exchange["unpriced"] = operation
            self.activity.append(exchange)

    def measured_output(self, operation, output, times_us):
        self.add(operation + "_fwd", times_us[0])
        tensor = output[0] if isinstance(output, tuple) else output
        if torch.is_grad_enabled() and tensor.requires_grad:
            tensor.register_hook(lambda grad: self.add(operation + "_bwd", times_us[1]))
        return output

    def measured_call(self, operation, fn, times_us):
        def invoke(*args, **kwargs):
            output = fn(*args, **kwargs)
            return self.measured_output(operation, output, times_us)
        return invoke


def covered_pipeline_us(stages):
    """Compute the ideal zero-wire-time PP path for measured work on one lane per stage."""
    if not stages or not stages[0]:
        raise ValueError("Empty pipeline")
    dependencies, work = {}, {}
    batches = {item["microbatch"] for item in stages[0]}
    required = {(phase, mb) for mb in batches for phase in ("forward", "backward")}
    for stage, events in enumerate(stages):
        previous = None
        seen = set()
        for item in events:
            phase, mb = item["direction"], item["microbatch"]
            node = (stage, phase, mb)
            if (phase, mb) in seen or (phase, mb) not in required:
                raise ValueError("Invalid or repeated pipeline phase")
            seen.add((phase, mb))
            deps = {previous} if previous is not None else set()
            if phase == "forward" and stage:
                deps.add((stage-1, phase, mb))
            if phase == "backward":
                deps.add((stage, "forward", mb))
                if stage+1 < len(stages):
                    deps.add((stage+1, phase, mb))
            previous = node
            dependencies[node] = deps
            work[node] = sum(item["us"].values())
        if seen != required:
            raise ValueError("Missing pipeline phase")
    end = {}
    for node in TopologicalSorter(dependencies).static_order():
        end[node] = max((end[d] for d in dependencies[node]), default=0) + work[node]
    return max(end.values())


def pp_pair_lookup(profile, *, per_pair=False):
    if (profile["world"], profile["ranks_per_host"], profile["dtype"]) != (16, 8, "bfloat16"):
        raise ValueError("Expected cross-node PP2 x 8 BF16 calibration")
    if per_pair:
        costs = {}
        expected = {(i, i + 8) for i in range(8)}
        for row in profile["entries"]:
            pairs = row["pairs"]
            if {tuple(p["members"]) for p in pairs} != expected or len(pairs) != len(expected):
                raise ValueError("Incomplete PP2 rank-pair calibration")
            for pair in pairs:
                key = (row["send_bytes"], row["recv_bytes"], tuple(pair["members"]),
                       tuple(profile["shape"]), profile["dtype"])
                value = pair["median_max_rank_us"]
                if key in costs or not isfinite(value) or value <= 0:
                    raise ValueError("Invalid PP2 rank-pair calibration")
                costs[key] = value
        return lambda tx, rx, members, shape, dtype: costs.get((tx, rx, members, shape, dtype))
    costs = {(r["send_bytes"], r["recv_bytes"]): r["median_max_rank_us"] for r in profile["entries"]}
    return lambda tx, rx: costs.get((tx, rx))


def replay_pp_pair(stages, exchange_us, *, per_pair=False):
    """Replay blocking PP2 exchanges, including the sender waiting for its peer."""
    if len(stages) != 2:
        raise ValueError("Expected two pipeline stages")
    clocks = [0., 0.]
    cursors = [0, 0]
    while True:
        pending = []
        for stage, events in enumerate(stages):
            while cursors[stage] < len(events):
                item = events[cursors[stage]]
                if "peer" in item:
                    break
                clocks[stage] += sum(item["us"].values())
                cursors[stage] += 1
            pending.append(events[cursors[stage]] if cursors[stage] < len(events) else None)
        left, right = pending
        if left is None and right is None:
            return max(clocks)
        if (left is None or right is None or left["peer"] != 1 or right["peer"] != 0
                or left["send_bytes"] != right["recv_bytes"] or left["recv_bytes"] != right["send_bytes"]):
            raise ValueError("Unmatched PP2 exchange")
        extra = ()
        if per_pair:
            extra = (tuple(left["members"]), tuple(left["shape"]), left["dtype"])
            if extra != (tuple(right["members"]), tuple(right["shape"]), right["dtype"]):
                raise ValueError("Rank disagreement on PP2 exchange")
        duration = exchange_us(left["send_bytes"], left["recv_bytes"], *extra)
        if duration is None or not isfinite(duration) or duration < 0:
            raise ValueError("Missing or invalid PP2 exchange calibration")
        finish = max(clocks) + duration
        clocks = [finish, finish]
        cursors = [cursor + 1 for cursor in cursors]


def ddp_bucket_lookup(profile):
    width = profile["ranks_per_host"]
    if width != 8:
        raise ValueError("Expected the single-host eight-rank DDP calibration")
    costs = {(e["op"], e["reduction"], e["dtype"], e["ranks"], e["bytes"], e.get("async_op", True)): e["median_max_rank_us"] for e in profile["entries"]}
    by_family = {}
    for (op, red, dt, ranks, nbytes, async_op), us in costs.items():
        by_family.setdefault((op, red, dt, ranks, async_op), []).append((nbytes, us))
    for pts in by_family.values():
        pts.sort()
    def duration(event):
        members = tuple(event["members"])
        if not members:
            return None
        base = (members[0] // width) * width
        if len(members) != 1 and members != tuple(range(base, base + width)):
            return None
        op, red, dt, nbytes, async_op = (
            event["op"], event["reduction"], event["dtype"], event["nbytes"], event.get("async_op", True)
        )
        exact = costs.get((op, red, dt, len(members), nbytes, async_op))
        if exact is not None:
            return exact
        pts = by_family.get((op, red, dt, len(members), async_op))
        if not pts:
            return None
        if len(pts) == 1:
            return pts[0][1] * (nbytes / pts[0][0]) if pts[0][0] > 0 else pts[0][1]
        if nbytes <= pts[0][0]:
            x0, y0 = pts[0]
            x1, y1 = pts[1]
        elif nbytes >= pts[-1][0]:
            x0, y0 = pts[-2]
            x1, y1 = pts[-1]
        else:
            for (a, ya), (b, yb) in zip(pts, pts[1:]):
                if a <= nbytes <= b:
                    x0, y0, x1, y1 = a, ya, b, yb
                    break
        if x1 == x0:
            return y0
        slope = (y1 - y0) / (x1 - x0)
        return max(1.0, y0 + slope * (nbytes - x0))
    return duration


def token_collective_lookup(profile):
    def key(row):
        return (row["op"], tuple(row["members"]), row["source"], row["dtype"], row["nbytes"])
    costs = {}
    for row in profile.get("token_collectives", []):
        if key(row) in costs:
            raise ValueError("Duplicate token collective calibration")
        costs[key(row)] = row["median_max_rank_us"]
    return lambda row: costs.get(key(row))


def gradient_layout(model):
    chunks = model if isinstance(model, (list, tuple)) else [model]
    return [[str(g.dtype).removeprefix("torch."), g.numel()]
              for chunk in chunks
              for b in (*chunk.buffers, *chunk.expert_parallel_buffers) for g in (b.grad_data, *b.extra_main_grads)]


def gradient_scale_us(model, token_dtype, controls):
    return price_gradient_layout(gradient_layout(model), token_dtype, controls)


def price_gradient_layout(layout, token_dtype, controls):
    for row in reversed(controls):
        case = row.get("normalize_gradients")
        if case and case["buffers"] == layout and case["token_dtype"] == token_dtype:
            samples = case["samples_us"]
            if (not samples or not all(isfinite(v) and v > 0 for v in samples)
                    or median(samples) != case["median_us"]):
                raise ValueError("Invalid gradient normalization calibration")
            return case["median_us"]
    layout_dtypes = {dt for dt, _ in layout}
    layout_elems = sum(n for _, n in layout)
    for row in reversed(controls):
        case = row.get("normalize_gradients")
        if case and case["token_dtype"] == token_dtype:
            ref_dtypes = {dt for dt, _ in case["buffers"]}
            ref_elems = sum(n for _, n in case["buffers"])
            if ref_dtypes == layout_dtypes and ref_elems > 0:
                samples = case["samples_us"]
                if (not samples or not all(isfinite(v) and v > 0 for v in samples)
                        or median(samples) != case["median_us"]):
                    raise ValueError("Invalid gradient normalization calibration")
                return case["median_us"] * (layout_elems / ref_elems)
    return None


def replay_training_mesh(streams, exchange_us, bucket_us, *, allow_partial=False, native_bucket_us=None, per_pair=False):
    """Covered device work with rank rendezvous, ordered asynchronous DDP, and explicit waits."""
    deps, duration, observed, signatures = {}, {}, {}, {}
    pp_sent, pp_recved = {}, {}
    for rank, stream in enumerate(streams):
        tail = None
        ordinal = Counter()
        requests = {}
        for i, event in enumerate(stream):
            if "unpriced" in event:
                if not allow_partial:
                    raise ValueError(f"Missing device calibration on rank {rank}: {event['unpriced']}")
                if "expert_exchange" not in event and "token_collective" not in event:
                    continue
            previous = [] if tail is None else [tail]
            if "compute_us" in event:
                node = (rank, i)
                cost = event["compute_us"]
            elif "wait" in event:
                node = (rank, i)
                previous.append(requests.pop(event["wait"]))
                cost = 0.
            elif "pp_send" in event:
                peer = event["peer"]
                members = tuple(sorted((rank, peer)))
                if rank == peer:
                    raise ValueError("PP exchange to same rank")
                msg_key = (rank, peer, event["pp_send"])
                if msg_key in pp_sent:
                    raise ValueError("Duplicate async PP send")
                sig = (event["send_bytes"], 0)
                if rank > peer:
                    sig = sig[::-1]
                if per_pair:
                    if tuple(event["members"]) != members:
                        raise ValueError("PP2 participant mapping disagrees with peer")
                    sig += (members, tuple(event["shape"]), event["dtype"])
                cost = exchange_us(*sig)
                if cost is None or not isfinite(cost) or cost < 0:
                    raise ValueError(f"Invalid or missing calibration for {event}")
                node = ("pp_msg", *msg_key)
                duration[node] = cost
                deps.setdefault(node, set()).update(previous)
                pp_sent[msg_key] = (event["send_bytes"], tuple(event["shape"]), event["dtype"])
                continue
            elif "pp_recv_wait" in event:
                peer = event["peer"]
                members = tuple(sorted((rank, peer)))
                if rank == peer:
                    raise ValueError("PP exchange to same rank")
                msg_key = (peer, rank, event["pp_recv_wait"])
                if msg_key in pp_recved:
                    raise ValueError("Duplicate async PP recv")
                pp_recved[msg_key] = (event["recv_bytes"], tuple(event["shape"]), event["dtype"])
                node = (rank, i)
                previous.append(("pp_msg", *msg_key))
                cost = 0.
            else:
                if "launch" in event:
                    members = tuple(event["members"])
                    if len(members) != len(set(members)) or rank not in members:
                        raise ValueError("Invalid DDP participants")
                    group = ("ddp", members)
                    node = (*group, ordinal[group])
                    if ordinal[group]:
                        previous.append((*group, ordinal[group] - 1))
                    signature = (event["op"], len(members), event["nbytes"])
                    if event["launch"] in requests:
                        raise ValueError("Duplicate pending DDP handle")
                    requests[event["launch"]] = node
                    cost = native_bucket_us(event) if native_bucket_us else bucket_us(*signature)
                    signature += (event.get("dtype"), event.get("reduction"), event.get("async_op", True),
                                  tuple(event.get('bucket', ())))
                elif "token_collective" in event:
                    members = tuple(event["members"])
                    if rank not in members or len(set(members)) != len(members):
                        raise ValueError("Invalid token collective participants")
                    group = ("tokens", members)
                    node = (*group, ordinal[group])
                    signature = (event["op"], event["dtype"], event["nbytes"], event["source"])
                    cost = event["elapsed_us"]
                    if cost is None and allow_partial:
                        cost = 0.
                elif "expert_exchange" in event:
                    members = tuple(event["members"])
                    if len(members) != len(set(members)) or rank not in members:
                        raise ValueError("Invalid expert group")
                    group = ("ep", members)
                    node = (*group, ordinal[group])
                    signature = event["expert_exchange"]
                    sample = event["elapsed_us"]
                    if sample is not None and (not isfinite(sample) or sample < 0):
                        raise ValueError("Invalid expert exchange calibration")
                    cost = max(duration.get(node, 0.), sample or 0.)
                elif "peer" in event:
                    peer = event["peer"]
                    members = tuple(sorted((rank, peer)))
                    if rank == peer:
                        raise ValueError("PP exchange to same rank")
                    group = ("pp", members)
                    node = (*group, ordinal[group])
                    signature = (event["send_bytes"], event["recv_bytes"])
                    if rank > peer:
                        signature = signature[::-1]
                    if per_pair:
                        if tuple(event["members"]) != members:
                            raise ValueError("PP2 participant mapping disagrees with peer")
                        signature += (members, tuple(event["shape"]), event["dtype"])
                    cost = exchange_us(*signature)
                else:
                    raise ValueError("Unknown training stream event")
                ordinal[group] += 1
                if signatures.setdefault(node, signature) != signature:
                    raise ValueError("Rank disagreement on training communication")
                observed.setdefault(node, set()).add(rank)
            if cost is None or not isfinite(cost) or cost < 0:
                raise ValueError(f"Invalid or missing calibration for {event}")
            duration[node] = cost
            deps.setdefault(node, set()).update(previous)
            if "launch" not in event:
                tail = node
        if requests:
            raise ValueError("Unconsumed DDP communication handle")
    if pp_sent != pp_recved:
        raise ValueError("Unmatched async PP send/recv messages")
    if any(set(node[1]) != members for node, members in observed.items()):
        raise ValueError("Missing training communication participant")
    end = {}
    for node in TopologicalSorter(deps).static_order():
        end[node] = max((end[p] for p in deps[node]), default=0.) + duration[node]
    return max(end.values(), default=0.)
