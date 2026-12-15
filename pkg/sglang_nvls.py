"""CPU-side SM90 direct-push planes for the archived TP8 boundary wrappers."""
from types import SimpleNamespace
from unittest.mock import patch


def multicast_state(x, rank):
    def marker():
        return x.new_empty((8, x.shape[1]))
    return SimpleNamespace(world_size=8, hidden_size=x.shape[1], rank=rank,
                           mc_plane_a=1, my_plane_a=2, cta_epochs_a=3, row_epochs_a=4,
                           mc_plane_b=5, my_plane_b=6, col_epochs_b=7, row_epochs_b=8,
                           sentinel_a_base=marker(), sentinel_b_base=marker())


def bind_planes(stack, state, record):
    from sglang.kernels.ops.communication import nvls_direct_ar as nvls
    def sentinel(tensor, plane):
        if tensor is None or state is None:
            return False
        base = (state.sentinel_a_base, state.sentinel_b_base)[plane]
        return (tensor.untyped_storage()._cdata == base.untyped_storage()._cdata
                and tensor.storage_offset() * tensor.element_size() == base.storage_offset() * base.element_size())

    def poll(residual, gamma, res_out, norm_out, plane, epochs, eps, write_res):
        if (plane, epochs) == (state.my_plane_a, state.row_epochs_a):
            name = "attention"
        elif (plane, epochs) == (state.my_plane_b, state.row_epochs_b):
            name = "moe"
        else:
            raise ValueError("Mismatched NVLS plane and epoch storage")
        record(("poll", name, state.rank, len(residual), write_res))

    def push_poll(partial, residual, gamma, res_out, norm_out, mc, local, epoch, eps, rank, write_res, fp32):
        if (mc, local, epoch) != (state.mc_plane_b, state.my_plane_b, state.row_epochs_b):
            raise ValueError("Unexpected MoE NVLS push/poll plane")
        record(("push_poll", "moe", rank, len(partial), write_res, fp32))

    def projection(name):
        def run(x, weight, mc, epochs, rank):
            if (mc, epochs) != (state.mc_plane_a, state.cta_epochs_a):
                raise ValueError("Unexpected projection NVLS plane")
            record((name, "attention", rank, len(x)))
        return run

    def embed(ids, weight, gamma, embed_out, norm_out, eps, int32):
        layout = [(tuple(t.shape), tuple(t.stride()), str(t.dtype)) for t in (ids, weight, gamma)]
        record(("embed_norm", "embedding", state.rank, len(ids), int32, layout, float(eps)))

    extension = SimpleNamespace(run_embed_gemma_rmsnorm=embed, run_poll_gemma_rmsnorm=poll, run_bf16_push_poll_gemma_rmsnorm=push_poll,
                                run_gemm_k1024_direct_push_zmma=projection("direct_push"),
                                run_gemm_k1024_direct_push_zmma_n64=projection("direct_push_n64"))
    stack.enter_context(patch.object(nvls, "get_nvls_direct_ar_state", return_value=state))
    stack.enter_context(patch.object(nvls, "is_nvls_plane_sentinel", sentinel))
    if hasattr(nvls, "_jit_nvls_direct_ar_tp8_h4096_module"):
        stack.enter_context(patch.object(nvls, "_jit_nvls_direct_ar_tp8_h4096_module", return_value=extension))
    from sglang.kernels.ops.communication import all_reduce_fusion
    def reduce_norm(world, hidden, cluster, out, partial, gamma, eps, residual, residual_out,
                    gemma, two_shot, vecs, early, fp32, early_v2):
        record(("all_reduce_residual_norm", "custom_ar", state.rank, len(partial),
                world, hidden, cluster, str(partial.dtype), two_shot, vecs, early, fp32, early_v2,
                float(eps), float(gemma), residual is not None and residual_out is not None and residual is not residual_out))
    stack.enter_context(patch.object(all_reduce_fusion, "_all_reduce_residual_norm_op", reduce_norm))


def validate_rank_handoffs(traces):
    """Validate peer participation and reuse of each multicast plane before pricing a decode step."""
    if len(traces) != 8:
        raise ValueError("Multicast TP8 step requires eight rank traces")
    reference = None
    for rank, events in enumerate(traces):
        pending = {}
        sequence = []
        for op, name, data in events:
            if op == "ep8_fused" and len(data) == 4 and data[3].endswith("_nvls_push"):
                plane, rows, action = "moe", data[1], "publish"
            elif op == "nvls":
                plane, worker, rows, *_ = data
                if worker != rank:
                    raise ValueError("Multicast launch recorded on the wrong rank")
                if name == "embed_norm":
                    continue
                action = "publish" if name in ("direct_push_n64", "direct_push") else name
            else:
                continue
            if action == "publish":
                if plane in pending:
                    raise ValueError("Producer reused a multicast plane before consumption")
                pending[plane] = rows
            elif action == "poll":
                if pending.pop(plane, None) != rows:
                    raise ValueError("Poll has no matching producer on its plane")
            elif action not in ("push_poll", "all_reduce_residual_norm") or plane in pending:
                raise ValueError("Unmatched multicast boundary")
            sequence.append((action, plane, rows))
        if pending:
            raise ValueError("Decode finished with an unconsumed multicast publication")
        if reference is None:
            reference = sequence
        elif sequence != reference:
            raise ValueError("TP ranks disagree on the sequence of reduction boundaries")
    return len(reference)
