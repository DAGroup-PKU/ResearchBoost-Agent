"""Bind the archived training dispatcher to a CPU or shape-only DeepEP buffer."""
from contextlib import contextmanager
from unittest.mock import patch

import torch
from ep_reference import CompletedEvent, ReferenceBuffer


@contextmanager
def training_dispatch(group, rank_to_node, *, pause_device_work=None):
    from megatron.core.transformer.moe import fused_a2a

    buffer = ReferenceBuffer(group, rank_to_node, pause_device_work=pause_device_work)
    def get_buffer(request_group, hidden_bytes):
        if request_group is not group:
            raise ValueError("Unexpected expert parallel group")
        return buffer
    with patch.object(fused_a2a, "get_buffer", get_buffer), \
            patch.object(fused_a2a, "EventHandle", object, create=True), \
            patch.object(fused_a2a, "EventOverlap", lambda _: CompletedEvent(), create=True):
        yield fused_a2a


def routed_forward(backend, experts, x, ids, probs, group, num_experts):
    """Pack local assignments in expert order and combine routed outputs on their source ranks."""
    rx, local_ids, weights, counts, handle = backend.FusedDispatch.apply(
        x, ids, probs, num_experts, group, True, True)
    rows, lanes = torch.where(local_ids >= 0)
    order = local_ids[rows, lanes].argsort(stable=True)
    rows, lanes = rows[order].to(rx.device), lanes[order].to(weights.device)
    packed, _ = experts(rx[rows], counts, weights[rows, lanes])
    partial = torch.zeros_like(rx).index_add(0, rows, packed)
    out, _ = backend.FusedCombine.apply(partial, group, handle, True, True)
    return out


@contextmanager
def cpu_flex_dispatch(group, rank_to_node, *, topk_indices=None, record_exchange=None, calibrated_route=None, route_costs=None, capture_routes=False, pause_device_work=None):
    """Bind the archived Flex dispatcher device boundaries, retaining metadata and ordering."""
    from contextlib import ExitStack
    from types import SimpleNamespace
    from megatron.core.transformer.moe import token_dispatcher as td

    def dispatch(x, ids, probs, experts, group, async_finish, allocate_on_comm_stream):
        if ids.is_meta:
            if topk_indices is None or topk_indices.shape != ids.shape or topk_indices.device.type != "cpu":
                raise ValueError("Shape-only Flex dispatch needs concrete top-k IDs for this workload")
            ids = topk_indices
        return backend.FusedDispatch.apply(x, ids, probs, experts, group, async_finish, allocate_on_comm_stream)

    def combine(x, group, handle, async_finish, allocate_on_comm_stream):
        return backend.FusedCombine.apply(x, group, handle, async_finish, allocate_on_comm_stream)

    def multihot(ids, probs, experts):
        if probs.is_meta:
            rows, lanes = torch.where(ids >= 0)
            columns = ids[rows, lanes]
            routes = torch.zeros((len(ids), experts), dtype=torch.bool)
            routes[rows, columns] = True
            weights = probs.new_zeros(routes.shape)
            weights[rows, columns] = probs[rows, lanes]
            return routes.to(weights.device), weights
        return td._DeepepManager._indices_to_multihot(SimpleNamespace(num_local_experts=experts), ids, probs)

    def native(fn):
        def run(*args, **kwargs):
            kwargs["fused"] = False
            return fn(*args, **kwargs)
        return run

    with training_dispatch(group, rank_to_node, pause_device_work=pause_device_work) as backend, ExitStack() as stack:
        if record_exchange is not None:
            buf = backend.get_buffer(group, 0)
            def instrument(fn, name):
                def run(ctx, *args, **kwargs):
                    d0, cd0, c0 = buf.dispatch_calls, buf.cached_dispatch_calls, buf.combine_calls
                    result = fn(ctx, *args, **kwargs)
                    d_ran = buf.dispatch_calls - d0
                    cd_ran = buf.cached_dispatch_calls - cd0
                    c_ran = buf.combine_calls - c0
                    if name == "dispatch_forward":
                        if d_ran == 1 and cd_ran == 0:
                            if capture_routes or route_costs is not None:
                                from routing_workload import route_digest
                                signatures = [None] * group.size()
                                torch.distributed.all_gather_object(signatures, route_digest(args[1]), group=group)
                                ctx.handle.matches_calibration = tuple(signatures) if capture_routes else route_costs.get(tuple(signatures))
                            elif calibrated_route is not None:
                                from routing_workload import route_digest
                                matched = torch.tensor(int(route_digest(args[1]) == calibrated_route))
                                torch.distributed.all_reduce(matched, op=torch.distributed.ReduceOp.MIN, group=group)
                                ctx.handle.matches_calibration = bool(matched)
                            record_exchange("dispatch_forward", args[0].shape[0], result[0].shape[0],
                                            getattr(ctx.handle, "matches_calibration", False))
                        elif cd_ran == 1 and d_ran == 0:
                            matched = getattr(ctx.handle, "matches_calibration", False)
                            if capture_routes and isinstance(matched, tuple):
                                from routing_workload import route_digest
                                rank_in_group = torch.distributed.get_rank(group)
                                if route_digest(args[1]) != matched[rank_in_group]:
                                    raise ValueError("Cached DeepEP dispatch handle does not match current routing")
                            record_exchange("dispatch_cached", args[0].shape[0], result[0].shape[0], matched)
                        else:
                            raise ValueError(f"Unexpected DeepEP dispatch buffer calls: dispatch={d_ran}, cached={cd_ran}")
                    elif name == "combine_forward":
                        if c_ran == 1:
                            record_exchange("combine_forward", args[0].shape[0], result[0].shape[0],
                                            getattr(ctx.handle, "matches_calibration", False))
                        elif c_ran != 0:
                            raise ValueError(f"Unexpected DeepEP combine buffer calls: combine={c_ran}")
                    elif name == "combine_backward":
                        if cd_ran != 1:
                            raise ValueError(f"Unexpected DeepEP combine backward buffer calls: cached_dispatch={cd_ran}")
                        record_exchange("combine_backward", args[0].shape[0], result[0].shape[0],
                                        getattr(ctx.handle, "matches_calibration", False))
                    elif name == "dispatch_backward":
                        if c_ran != 1:
                            raise ValueError(f"Unexpected DeepEP dispatch backward buffer calls: combine={c_ran}")
                        record_exchange("dispatch_backward", args[0].shape[0], result[0].shape[0],
                                        getattr(ctx.handle, "matches_calibration", False))
                    return result
                return staticmethod(run)
            for label, cls in (("dispatch", backend.FusedDispatch), ("combine", backend.FusedCombine)):
                for phase in ("forward", "backward"):
                    stack.enter_context(patch.object(cls, phase, instrument(getattr(cls, phase), label + "_" + phase)))
        for key, val in (("fused_dispatch", dispatch), ("fused_combine", combine),
                         ("set_deepep_num_sms", lambda _: None), ("fused_indices_to_multihot", multihot),
                         ("permute", native(td.permute)), ("unpermute", native(td.unpermute))):
            stack.enter_context(patch.object(td, key, val, create=True))
        yield td.MoEFlexTokenDispatcher
