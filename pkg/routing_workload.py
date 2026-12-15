"""Associate externally observed top-k decisions with their original layer and microbatch."""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from unittest.mock import patch

import torch

_microbatch = ContextVar("pipeline_microbatch")


def route_digest(ids):
    """Fingerprint actual integer routing inputs for exact calibration matching."""
    raw = ids.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy()
    return sha256(raw.tobytes()).hexdigest()


def deepep_num_sms():
    """Read the Megatron launch argument from the supplied submission, using its native default."""
    from sft_submission import dispatch_settings
    return dispatch_settings().moe_flex_dispatcher_num_sms


def rank_route_costs(profile, rank, num_sms):
    """Index native rank-local durations by the complete ordered EP8 route."""
    ops = ("dispatch_forward", "combine_forward", "combine_backward", "dispatch_backward")
    rows = profile["rows"]
    if (rows, profile["width"], profile["topk"], profile["num_sms"]) != (16384, 3072, 8, num_sms):
        raise ValueError("Unsupported native DeepEP calibration")
    costs = {}
    for cohort in profile["records"]:
        if len(cohort) != 8 or any(item.get("rank", i) != i for i, item in enumerate(cohort)):
            raise ValueError("Incomplete EP8 cohort")
        key = tuple(item["digest"] for item in cohort)
        if key in costs:
            raise ValueError("Duplicate EP8 calibration cohort")
        item = cohort[rank]
        received = item["received"]
        dims = [(rows, received), (received, rows), (rows, received), (received, rows)]
        times = item["times_us"]
        costs[key] = {(op, *shape): times[op] for op, shape in zip(ops, dims, strict=True)}
        for name in ("permute", "unpermute"):
            costs[key][name] = (times[name + "_forward"], times[name + "_backward"])
    return costs


def current_microbatch():
    return _microbatch.get()


@contextmanager
def pipeline_microbatch(index):
    token = _microbatch.set(index)
    try:
        yield
    finally:
        _microbatch.reset(token)


@contextmanager
def bind_dispatch_routes(manager, layer_number, lookup):
    native = manager.setup_metadata

    def setup(routing_map, probs):
        native(routing_map, probs)
        if not manager.token_indices.is_meta:
            raise ValueError("Recorded routing is only applicable to a shape-only replay")
        ids = lookup(layer_number, _microbatch.get())
        if (ids.device.type != "cpu" or ids.dtype != torch.int64 or ids.shape != manager.token_indices.shape
                or (ids < 0).any() or (ids >= manager.num_experts).any()):
            raise ValueError("Recorded routes do not match the dropless MoE workload")
        ordered = ids.sort(dim=-1).values
        if (ordered[:, 1:] == ordered[:, :-1]).any():
            raise ValueError("An expert was selected twice for one token")
        manager.token_indices = ids

    with patch.object(manager, "setup_metadata", setup):
        yield
