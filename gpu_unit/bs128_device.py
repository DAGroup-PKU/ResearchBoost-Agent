"""Observe a fixed decode on every rank. Only the separate immutable seed sees costs."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch


class InvalidCandidateError(ValueError):
    """Real SGLang model/config rejection (maps to invalid_candidate, not coverage_gap)."""


def digest(value):
    return sha256(json.dumps(value, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _qwen_groups(tp_size, rank, dp_size=1, ep_size=None, attn_cp_size=1, group_factory=SimpleNamespace):
    """Build SGLang parallel groups matching parallel_state.initialize_model_parallel."""
    ep_size = tp_size if ep_size is None else ep_size
    if (dp_size < 1 or ep_size < 1 or attn_cp_size < 1
            or tp_size % (dp_size * attn_cp_size) or tp_size % ep_size
            or not 0 <= rank < tp_size):
        raise ValueError("Invalid Qwen rank topology")
    moe_tp_size = tp_size // ep_size
    attn_tp_size = tp_size // (dp_size * attn_cp_size)

    def contiguous(width):
        local_rank = rank % width
        start = rank - local_rank
        return group_factory(
            rank_in_group=local_rank,
            world_size=width,
            is_first_rank=local_rank == 0,
            is_last_rank=local_rank == width - 1,
            device_group=None,
            cpu_group=None,
            ranks=list(range(start, start + width)),
        )

    def strided(width, stride):
        lane = rank % stride
        ranks = list(range(lane, lane + width * stride, stride))
        local_rank = ranks.index(rank)
        return group_factory(
            rank_in_group=local_rank,
            world_size=width,
            is_first_rank=local_rank == 0,
            is_last_rank=local_rank == width - 1,
            device_group=None,
            cpu_group=None,
            ranks=ranks,
        )

    world, single = contiguous(tp_size), contiguous(1)
    moe_ep = world if ep_size == tp_size else strided(ep_size, moe_tp_size)
    moe_tp = single if moe_tp_size == 1 else contiguous(moe_tp_size)
    if attn_cp_size == 1:
        attn_cp = single
    else:
        dp_span = attn_tp_size * attn_cp_size
        dp_idx = rank // dp_span
        attn_tp_idx = rank % attn_tp_size
        cp_ranks = list(range(dp_idx * dp_span + attn_tp_idx, (dp_idx + 1) * dp_span + attn_tp_idx, attn_tp_size))
        cp_local = cp_ranks.index(rank)
        attn_cp = group_factory(
            rank_in_group=cp_local,
            world_size=attn_cp_size,
            is_first_rank=cp_local == 0,
            is_last_rank=cp_local == attn_cp_size - 1,
            device_group=None,
            cpu_group=None,
            ranks=cp_ranks,
        )
    return dict(
        world_group=world,
        tp_group=world,
        attn_tp_group=contiguous(attn_tp_size),
        moe_ep_group=moe_ep,
        pp_group=single,
        moe_tp_group=moe_tp,
        moe_dp_group=single,
        attn_cp_group=attn_cp,
    )


class _CollectiveFabric:
    """Thread-safe functional collective simulator across 16 ranks on CPU."""

    def __init__(self, timeout=15.0):
        self.timeout = timeout
        self._lock = threading.Lock()
        self._barriers = {}
        self._buffers = {}

    def _slot(self, key, size):
        with self._lock:
            entry = self._barriers.get(key)
            if entry is None:
                entry = [threading.Barrier(size, timeout=self.timeout), {}]
                self._barriers[key] = entry
            return entry

    def _exchange(self, group_ranks, op_tag, ordinal, rank, payload):
        ranks = tuple(group_ranks)
        key = (ranks, op_tag, ordinal)
        barrier, box = self._slot(key, len(ranks))
        box[rank] = payload
        barrier.wait()
        result = [box[r] for r in ranks]
        barrier.wait()
        if rank == ranks[0]:
            with self._lock:
                self._barriers.pop(key, None)
        return result

    def all_reduce(self, group_ranks, ordinal, rank, tensor):
        raw = tensor._elem if hasattr(tensor, "_elem") else tensor
        parts = self._exchange(group_ranks, "ar", ordinal, rank, raw.detach().float().clone())
        total = sum(parts).to(raw.dtype)
        raw.copy_(total)
        return tensor

    def reduce_scatter(self, group_ranks, ordinal, rank, out, inp, residual=None):
        ranks = tuple(group_ranks)
        idx = ranks.index(rank)
        raw_in = inp._elem if hasattr(inp, "_elem") else inp
        raw_out = out._elem if hasattr(out, "_elem") else out
        parts = self._exchange(ranks, "rs", ordinal, rank, raw_in.detach().float().reshape(-1).clone())
        total = sum(parts)
        chunk = total.numel() // len(ranks)
        piece = total[idx * chunk:(idx + 1) * chunk]
        if residual is not None:
            raw_res = residual._elem if hasattr(residual, "_elem") else residual
            res_flat = raw_res.detach().float().reshape(-1)
            if res_flat.numel() == piece.numel():
                piece = piece + res_flat
            else:
                piece = piece + res_flat[idx * chunk:(idx + 1) * chunk]
        raw_out.reshape(-1).copy_(piece.to(raw_out.dtype))
        return out

    def all_gather(self, group_ranks, ordinal, rank, out, inp):
        ranks = tuple(group_ranks)
        raw_in = inp._elem if hasattr(inp, "_elem") else inp
        raw_out = out._elem if hasattr(out, "_elem") else out
        parts = self._exchange(ranks, "ag", ordinal, rank, raw_in.detach().reshape(-1).clone())
        gathered = raw_in.new_empty(sum(p.numel() for p in parts))
        offset = 0
        for p in parts:
            gathered[offset:offset + p.numel()].copy_(p)
            offset += p.numel()
        raw_out.reshape(-1).copy_(gathered.to(raw_out.dtype))
        return out


def _observe_all_reduce_plan(options, shapes, *, record_executed=None):
    """Execute candidate parallel_state.initialize_model_parallel + GroupCoordinator.all_reduce.

    Runs all 16 ranks through the candidate's actual distributed code, verifies exact
    mathematical all-reduce equivalence on all 16 ranks, and records the emitted
    per-rank collective + tensor op plan.
    """
    import torch
    import torch.distributed as dist
    from sglang.srt.distributed import parallel_state as ps
    from sglang.srt.distributed.device_communicators import custom_all_reduce as car_mod
    from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as car2_mod
    from sglang.srt.distributed.device_communicators import pcie_ipc_ar as pcie_mod
    from sglang.srt.distributed.device_communicators import pymscclpp as msccl_mod
    from sglang.srt.distributed.device_communicators import pynccl as pynccl_mod
    from sglang.srt.distributed.device_communicators import torch_symm_mem as symm_mod
    from sglang.kernels.ops.communication import sp_collective as sp_mod
    from sglang.srt.runtime_context import SpawnRanks, override_platform, publish
    from sglang.srt.server_args import ServerArgs

    dp = options["dp"]
    dp_lm_head = bool(options.get("dp_lm_head", dp > 1))
    ep = options.get("ep", 16)
    attn_cp = options.get("attn_cp", 1)
    mm_dp_enc = bool(options.get("mm_enable_dp_encoder", False))
    tls = threading.local()

    def _cur_rank():
        return tls.rank

    def _cur_events():
        return tls.events

    def _next_ord(key):
        ords = tls.ordinals
        val = ords.get(key, 0)
        ords[key] = val + 1
        return val

    fabric = _CollectiveFabric()
    sp_comms_by_rank = {}  # (rank, world_size) -> tuple(ranks)
    groups_by_name = {}  # (rank, unique_name) -> GroupCoordinator

    def _dtype_str(t):
        return str(t.dtype).removeprefix("torch.")

    class CudaLikeTensor(torch.Tensor):
        """CPU-backed Tensor subclass reporting is_cuda=True and recording compute ops."""

        @staticmethod
        def __new__(cls, elem):
            return torch.Tensor._make_wrapper_subclass(
                cls, elem.size(), strides=elem.stride(), storage_offset=elem.storage_offset(),
                dtype=elem.dtype, layout=elem.layout, device=torch.device("cpu"), requires_grad=False,
            )

        def __init__(self, elem):
            self._elem = elem

        @property
        def is_cuda(self):
            return True

        @property
        def is_cpu(self):
            return False

        def __repr__(self):
            return f"CudaLikeTensor({tuple(self.shape)}, {self.dtype})"

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            kwargs = dict(kwargs or {})

            def unwrap(x):
                if isinstance(x, CudaLikeTensor):
                    return x._elem
                if isinstance(x, list):
                    return [unwrap(v) for v in x]
                if isinstance(x, tuple):
                    return tuple(unwrap(v) for v in x)
                return x

            if "device" in kwargs and isinstance(kwargs["device"], torch.device) and kwargs["device"].type == "cuda":
                kwargs["device"] = torch.device("cpu")
            elif "device" in kwargs and isinstance(kwargs["device"], str) and kwargs["device"].startswith("cuda"):
                kwargs["device"] = "cpu"

            u_args = unwrap(args)
            u_kwargs = {k: unwrap(v) for k, v in kwargs.items()}
            res = func(*u_args, **u_kwargs)

            events = getattr(tls, "events", None)
            if events is not None and func in (
                torch.ops.aten.add.Tensor,
                torch.ops.aten.add.out,
                torch.ops.aten.add_.Tensor,
            ):
                target = res if isinstance(res, torch.Tensor) else u_kwargs.get("out")
                if isinstance(target, torch.Tensor):
                    events.append(["torch_add", _cur_rank(), [int(target.nbytes), _dtype_str(target)]])

            def wrap(x):
                if isinstance(x, torch.Tensor) and not isinstance(x, CudaLikeTensor):
                    return CudaLikeTensor(x)
                if isinstance(x, list):
                    return [wrap(v) for v in x]
                if isinstance(x, tuple):
                    return tuple(wrap(v) for v in x)
                return x

            return wrap(res)

    class MockPG:
        def __init__(self, ranks, backend="gloo"):
            self.ranks = list(ranks)
            self.backend = backend

    class MockPyNccl:
        def __init__(self, group, device, *args, **kwargs):
            self.ranks = tuple(group.ranks)
            self.world_size = len(self.ranks)
            self.available = True
            self.disabled = False
            self.group = group
            self.device = device

        def change_state(self, enable=None, stream=None):
            return nullcontext()

        def all_reduce(self, tensor, *args, **kwargs):
            ord_id = _next_ord(("ar", self.ranks))
            _cur_events().append(["all_reduce", list(self.ranks), [int(tensor.nbytes), _dtype_str(tensor)]])
            return fabric.all_reduce(self.ranks, ord_id, _cur_rank(), tensor)

        def reduce_scatter(self, out, inp, *args, **kwargs):
            if out.numel() * self.world_size != inp.numel() or out.dtype != inp.dtype:
                raise ValueError("Invalid PyNccl reduce_scatter shapes")
            ord_id = _next_ord(("rs", self.ranks))
            _cur_events().append(["reduce_scatter", list(self.ranks), [int(inp.nbytes), _dtype_str(inp)]])
            return fabric.reduce_scatter(self.ranks, ord_id, _cur_rank(), out, inp)

        def all_gather(self, out, inp, *args, **kwargs):
            if out.numel() != inp.numel() * self.world_size or out.dtype != inp.dtype:
                raise ValueError("Invalid PyNccl all_gather shapes")
            ord_id = _next_ord(("ag", self.ranks))
            _cur_events().append(["all_gather", list(self.ranks), [int(out.nbytes), _dtype_str(out)]])
            return fabric.all_gather(self.ranks, ord_id, _cur_rank(), out, inp)

    class MockCustomARV2:
        def __init__(self, group, device, max_size=16 * 1024 * 1024, *, max_pull_size=None, max_push_size=2 * 1024 * 1024, max_pull_blocks=None, max_push_blocks=None, **kwargs):
            self.ranks = tuple(group.ranks)
            self.world_size = len(self.ranks)
            same_node = len({r // 8 for r in self.ranks}) == 1 and self.world_size <= 8
            # Reflect verified 2-node 8x H200 hardware: NVLS push/pull plane is available
            # intra-node (verified on 8x H200) and unavailable across RoCE nodes.
            self.disabled = not same_node
            self.has_multicast = same_node
            self.pull_enabled = max_pull_blocks != 0 and (max_pull_size is None or max_pull_size > 0)
            self.max_push_size = max_push_size
            self.max_size = max_size
            self.obj = SimpleNamespace(ranks=self.ranks, world_size=self.world_size)

        def supports_push(self, nbytes, num_blocks=33):
            return (not self.disabled) and self.has_multicast and nbytes <= self.max_push_size

        def should_custom_ar(self, inp):
            if self.disabled or not self.pull_enabled or not self.has_multicast or self.world_size != 8:
                return False
            nbytes = inp.numel() * inp.element_size()
            return nbytes % 16 == 0 and 512 * 1024 <= nbytes <= self.max_size

        def custom_all_reduce(self, inp):
            ord_id = _next_ord(("car2", self.ranks))
            _cur_events().append(["custom_ar_v2", list(self.ranks), [int(inp.nbytes), _dtype_str(inp)]])
            out = CudaLikeTensor(inp._elem.clone()) if isinstance(inp, CudaLikeTensor) else inp.clone()
            return fabric.all_reduce(self.ranks, ord_id, _cur_rank(), out)

        def close(self):
            pass

    class MockDisabledComm:
        def __init__(self, *args, **kwargs):
            self.disabled = True
            self.available = False

        def should_mscclpp_allreduce(self, *args, **kwargs):
            return False

        def should_torch_symm_mem_allreduce(self, *args, **kwargs):
            return False

    def mock_new_group(ranks=None, backend="gloo", **kwargs):
        return MockPG(list(range(16)) if ranks is None else list(ranks), backend=backend)

    def mock_dist_all_reduce(tensor, op=None, group=None, async_op=False):
        ranks = tuple(range(16)) if group is None else tuple(group.ranks)
        # Control-plane scalar flag checks (e.g., capability agreement during init)
        if not isinstance(tensor, CudaLikeTensor) and tensor.numel() == 1:
            return None
        ord_id = _next_ord(("ar", ranks))
        _cur_events().append(["all_reduce", list(ranks), [int(tensor.nbytes), _dtype_str(tensor)]])
        fabric.all_reduce(ranks, ord_id, _cur_rank(), tensor)
        return None

    def mock_dist_all_gather_into_tensor(out, inp, group=None, async_op=False):
        ranks = tuple(range(16)) if group is None else tuple(group.ranks)
        ord_id = _next_ord(("ag", ranks))
        _cur_events().append(["all_gather", list(ranks), [int(out.nbytes), _dtype_str(out)]])
        fabric.all_gather(ranks, ord_id, _cur_rank(), out, inp)
        return None

    def mock_dist_reduce_scatter_tensor(out, inp, op=None, group=None, async_op=False):
        ranks = tuple(range(16)) if group is None else tuple(group.ranks)
        ord_id = _next_ord(("rs", ranks))
        _cur_events().append(["reduce_scatter", list(ranks), [int(inp.nbytes), _dtype_str(inp)]])
        fabric.reduce_scatter(ranks, ord_id, _cur_rank(), out, inp)
        return None

    def mock_sp_register(comm):
        sp_comms_by_rank[(_cur_rank(), comm.world_size)] = tuple(comm.ranks)

    def mock_sp_rs(world_size, inp, out, residual=None, *, tuning=sp_mod.DEFAULT_TUNING):
        ranks = sp_comms_by_rank[(_cur_rank(), world_size)]
        if out.numel() * world_size != inp.numel() or inp.dtype != out.dtype:
            raise ValueError("Invalid sp_collective.reduce_scatter_res shapes")
        ord_id = _next_ord(("sp_rs", ranks))
        _cur_events().append([
            "sp_reduce_scatter_res", list(ranks),
            [int(inp.nbytes), _dtype_str(inp), int(tuning.num_blocks), int(tuning.block_size)],
        ])
        return fabric.reduce_scatter(ranks, ord_id, _cur_rank(), out, inp, residual=residual)

    def mock_sp_ag(world_size, inp, out, *, tuning=sp_mod.DEFAULT_TUNING):
        ranks = sp_comms_by_rank[(_cur_rank(), world_size)]
        if out.numel() != inp.numel() * world_size or inp.dtype != out.dtype:
            raise ValueError("Invalid sp_collective.all_gather shapes")
        ord_id = _next_ord(("sp_ag", ranks))
        _cur_events().append([
            "sp_all_gather", list(ranks),
            [int(out.nbytes), _dtype_str(out), int(tuning.num_blocks), int(tuning.block_size)],
        ])
        return fabric.all_gather(ranks, ord_id, _cur_rank(), out, inp)

    def mock_inplace_ar(tensor, group_name):
        grp = groups_by_name[(_cur_rank(), group_name)]
        ranks = tuple(grp.ranks)
        ord_id = _next_ord(("ar", ranks))
        _cur_events().append(["all_reduce", list(ranks), [int(tensor.nbytes), _dtype_str(tensor)]])
        fabric.all_reduce(ranks, ord_id, _cur_rank(), tensor)

    def mock_outplace_ar(tensor, group_name, outplace_all_reduce_method="auto"):
        grp = groups_by_name[(_cur_rank(), group_name)]
        ranks = tuple(grp.ranks)
        ca = getattr(grp, "ca_comm", None)
        use_car2 = (
            ca is not None
            and not getattr(ca, "disabled", True)
            and (
                outplace_all_reduce_method == "custom_ar"
                or (outplace_all_reduce_method == "auto" and ca.should_custom_ar(tensor))
            )
        )
        op_name = "custom_ar_v2" if use_car2 else "all_reduce"
        ord_id = _next_ord((op_name, ranks))
        _cur_events().append([op_name, list(ranks), [int(tensor.nbytes), _dtype_str(tensor)]])
        out = CudaLikeTensor(tensor._elem.clone()) if isinstance(tensor, CudaLikeTensor) else tensor.clone()
        return fabric.all_reduce(ranks, ord_id, _cur_rank(), out)

    def _reset_ps_globals():
        for attr in (
            "_TP", "_PP", "_MOE_EP", "_MOE_TP", "_MOE_DP", "_ATTN_TP", "_ATTN_CP",
            "_DCP", "_SHARED_EXPERTS_TP", "_SELF_PP", "_PDMUX_PREFILL_TP_GROUP",
            "_WORLD", "_CPU_WORLD",
        ):
            if hasattr(ps, attr):
                setattr(ps, attr, None)
        if hasattr(ps, "_groups"):
            ps._groups.clear()
        if hasattr(ps, "_group_name_counter"):
            ps._group_name_counter.clear()

    def _profile_hook(frame, event, arg):
        if event == "call" and record_executed is not None:
            fn = frame.f_code.co_filename
            if fn.startswith("/candidate/sglang/srt/"):
                module = fn.removeprefix("/candidate/")
                record_executed.setdefault(module, set()).add(frame.f_code.co_qualname)

    tp_groups = []
    attn_tp_groups = []
    with ExitStack() as stack:
        stack.enter_context(override_platform(is_cuda=True))
        stack.enter_context(patch.object(dist, "is_initialized", return_value=True))
        stack.enter_context(patch.object(dist, "get_world_size", lambda group=None: 16 if group is None else len(group.ranks)))
        stack.enter_context(patch.object(dist, "get_rank", lambda group=None: _cur_rank() if group is None else group.ranks.index(_cur_rank())))
        stack.enter_context(patch.object(dist, "get_process_group_ranks", lambda group: list(group.ranks)))
        stack.enter_context(patch.object(dist, "get_backend", lambda group=None: "gloo" if group is None else group.backend))
        stack.enter_context(patch.object(dist, "new_group", mock_new_group))
        stack.enter_context(patch.object(dist, "all_reduce", mock_dist_all_reduce))
        stack.enter_context(patch.object(dist, "all_gather_into_tensor", mock_dist_all_gather_into_tensor))
        stack.enter_context(patch.object(dist, "reduce_scatter_tensor", mock_dist_reduce_scatter_tensor))
        stack.enter_context(patch.object(dist, "barrier", lambda *a, **kw: None))
        stack.enter_context(patch.object(torch.cuda, "get_device_capability", lambda *a, **kw: (9, 0)))
        stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
        stack.enter_context(patch.object(torch.cuda, "device_count", return_value=8))
        stack.enter_context(patch.object(ps, "_group_coordinator_device", lambda local_rank: torch.device("cpu")))
        stack.enter_context(patch.object(ps, "inplace_all_reduce", mock_inplace_ar))
        stack.enter_context(patch.object(ps, "outplace_all_reduce", mock_outplace_ar))
        stack.enter_context(patch.object(pynccl_mod, "PyNcclCommunicator", MockPyNccl))
        stack.enter_context(patch.object(car2_mod, "CustomAllReduceV2", MockCustomARV2))
        stack.enter_context(patch.object(car_mod, "dispatch_custom_allreduce", lambda group, device: MockCustomARV2))
        stack.enter_context(patch.object(msccl_mod, "PyMscclppCommunicator", MockDisabledComm))
        stack.enter_context(patch.object(pcie_mod, "eligible_group", lambda **kw: False))
        stack.enter_context(patch.object(symm_mod, "TorchSymmMemCommunicator", MockDisabledComm))
        stack.enter_context(patch.object(sp_mod, "register_comm", mock_sp_register))
        stack.enter_context(patch.object(sp_mod, "reduce_scatter_res", mock_sp_rs))
        stack.enter_context(patch.object(sp_mod, "all_gather", mock_sp_ag))
        stack.enter_context(patch.object(ps.envs.SGLANG_USE_MESSAGE_QUEUE_BROADCASTER, "get", return_value=False))

        orig_register = ps._register_group

        def track_register(grp):
            orig_register(grp)
            groups_by_name[(_cur_rank(), grp.unique_name)] = grp

        stack.enter_context(patch.object(ps, "_register_group", track_register))

        # Step 1: Initialize candidate parallel groups for all 16 ranks.
        for r in range(16):
            _reset_ps_globals()
            tls.rank = r
            tls.events = []
            tls.ordinals = {}
            args = ServerArgs(
                model_path="/model", device="cpu", tp_size=16, ep_size=ep, nnodes=2,
                node_rank=r // 8, dp_size=dp, attn_cp_size=attn_cp,
                enable_dp_attention=dp > 1, enable_dp_lm_head=dp_lm_head,
                mm_enable_dp_encoder=mm_dp_enc,
                page_size=64, mamba_ssm_dtype="bfloat16",
                kv_cache_dtype="fp8_e4m3",
            )
            publish(args, role="scheduler", ranks=SpawnRanks(world_rank=r, gpu_id=r % 8))
            world_pg = MockPG(list(range(16)), backend="nccl")
            cpu_pg = MockPG(list(range(16)), backend="gloo")
            world_coord = SimpleNamespace(
                rank=r, local_rank=r % 8, world_size=16, ranks=list(range(16)),
                device_group=world_pg, cpu_group=cpu_pg,
            )
            ps._WORLD = world_coord
            from sglang.srt.runtime_context import get_parallel
            from sglang.srt.utils import common as sglang_common
            get_parallel().override_permanently(world_group=world_coord)
            with ExitStack() as cuda_ctx:
                cuda_ctx.enter_context(patch.object(sglang_common, "is_cuda", lambda: True))
                if hasattr(ps, "is_cuda"):
                    cuda_ctx.enter_context(patch.object(ps, "is_cuda", lambda: True))
                if hasattr(ps, "is_cuda_alike"):
                    cuda_ctx.enter_context(patch.object(ps, "is_cuda_alike", lambda: True))
                if r == 0 and record_executed is not None:
                    sys.setprofile(_profile_hook)
                try:
                    ps.initialize_model_parallel(backend="nccl")
                finally:
                    if r == 0 and record_executed is not None:
                        sys.setprofile(None)
            tp_groups.append(ps._TP)
            attn_tp_groups.append(ps._ATTN_TP)
        _reset_ps_globals()

        # Step 2: Execute GroupCoordinator.all_reduce concurrently on all 16 ranks
        # for each observed tensor shape and prove exact numerical equivalence.
        plan = {}
        for rows, hidden, dtype_name in sorted(set(shapes)):
            dtype = getattr(torch, dtype_name)
            base = ((torch.arange(rows * hidden, dtype=torch.float32) % 13) - 6.0).reshape(rows, hidden) * 0.0625
            inputs = [(base * (r + 1)).to(dtype) for r in range(16)]
            expected = sum(t.float() for t in inputs).to(dtype)

            def run_rank(r):
                tls.rank = r
                tls.events = []
                tls.ordinals = {}
                x = CudaLikeTensor(inputs[r].clone())
                if r == 0 and record_executed is not None:
                    sys.setprofile(_profile_hook)
                try:
                    out = tp_groups[r].all_reduce(x)
                finally:
                    if r == 0 and record_executed is not None:
                        sys.setprofile(None)
                raw = out._elem if isinstance(out, CudaLikeTensor) else out
                return raw, tls.events

            with ThreadPoolExecutor(max_workers=16) as pool:
                results = list(pool.map(run_rank, range(16)))

            for r, (actual, evs) in enumerate(results):
                if actual.shape != expected.shape or actual.dtype != expected.dtype:
                    raise ValueError(f"Candidate all_reduce changed shape/dtype on rank {r}")
                if not torch.allclose(actual.float(), expected.float(), atol=2e-2, rtol=2e-2):
                    max_err = (actual.float() - expected.float()).abs().max().item()
                    raise ValueError(f"Candidate all_reduce numerical mismatch on rank {r}: max_err={max_err:.4f}")
                if not evs:
                    raise ValueError(f"Candidate all_reduce emitted no collective events on rank {r}")

            key = f"{rows}x{hidden}:{dtype_name}"
            plan[key] = [evs for _, evs in results]

            if attn_cp > 1:
                attn_width = 16 // (dp * attn_cp)
                expected_by_group = {}
                for g_start in range(0, 16, attn_width):
                    expected_by_group[g_start] = sum(t.float() for t in inputs[g_start:g_start + attn_width]).to(dtype)

                def run_attn_rank(r):
                    tls.rank = r
                    tls.events = []
                    tls.ordinals = {}
                    x = CudaLikeTensor(inputs[r].clone())
                    if r == 0 and record_executed is not None:
                        sys.setprofile(_profile_hook)
                    try:
                        out = attn_tp_groups[r].all_reduce(x)
                    finally:
                        if r == 0 and record_executed is not None:
                            sys.setprofile(None)
                    raw = out._elem if isinstance(out, CudaLikeTensor) else out
                    return raw, tls.events

                with ThreadPoolExecutor(max_workers=16) as pool:
                    attn_results = list(pool.map(run_attn_rank, range(16)))

                for r, (actual, evs) in enumerate(attn_results):
                    exp_g = expected_by_group[(r // attn_width) * attn_width]
                    if actual.shape != exp_g.shape or actual.dtype != exp_g.dtype:
                        raise ValueError(f"Candidate attn_tp all_reduce changed shape/dtype on rank {r}")
                    if not torch.allclose(actual.float(), exp_g.float(), atol=2e-2, rtol=2e-2):
                        max_err = (actual.float() - exp_g.float()).abs().max().item()
                        raise ValueError(f"Candidate attn_tp all_reduce numerical mismatch on rank {r}: max_err={max_err:.4f}")
                    if not evs:
                        raise ValueError(f"Candidate attn_tp all_reduce emitted no collective events on rank {r}")

                plan[f"attn_tp:{key}"] = [evs for _, evs in attn_results]

    return plan


def _bs128_decode_events(
    directory,
    global_batch_size,
    router_logits,
    *,
    dp_size=1,
    dp_lm_head=None,
    ep_size=16,
    attn_cp_size=1,
    mm_enable_dp_encoder=False,
    rank=0,
    sequence_lengths=None,
    page_size=64,
    page_decode_steps=1,
    chunked_prefill_size=None,
    scheduler_recv_interval=None,
    observe_dispatch=None,
    collective_plan=None,
    override_shared_clone=None,
    override_dual_stream_swap=None,
    override_gdn_fused_in_proj=None,
    record_executed=None,
):
    """Run BS128 decode model trace with EP1-16, collective plans, and clone observation."""
    import torch
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.layers import dp_attention as dp_mod
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.models import qwen2_moe, qwen3_5
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch, ForwardMode
    from sglang.srt.runtime_context import SpawnRanks, get_parallel, override_platform, publish
    from sglang.srt.server_args import ServerArgs

    from decode_page_table import allocated_pages, page_geometry
    from sglang_decode import fused_ep_softmax
    from sglang_model_memory import build_qwen_moe
    from sglang_projection import instrument_layer
    from sglang_sampling import sample
    from sglang_streams import capture_streams

    ranks = 16
    dp_lm_head = (dp_size > 1) if dp_lm_head is None else bool(dp_lm_head)
    moe_tp_size = ranks // ep_size
    batch_size = global_batch_size // dp_size
    mamba_slots = tuple(range(1, batch_size + 1))
    mamba_pool_size = batch_size + 1
    calls = []
    clone_flags = []
    swap_flags = []

    class Group(SimpleNamespace):
        all_gather = GroupCoordinator.all_gather
        hpu_communicator = None

        def is_allocation_symmetric(self):
            return False

        def use_symmetric_memory(self, group, *, disabled):
            return nullcontext()

        def record(self, op, tensor):
            members = tuple(self.ranks)
            dtype = str(tensor.dtype).removeprefix("torch.")
            calls.append((op, members, (tensor.nbytes, dtype)))

        def all_reduce(self, tensor, *args, **kwargs):
            dtype = str(tensor.dtype).removeprefix("torch.")
            key = f"{tensor.shape[0]}x{tensor.shape[1]}:{dtype}" if tensor.ndim == 2 else None
            if collective_plan is not None and key is not None:
                if tuple(self.ranks) == tuple(range(16)) and key in collective_plan:
                    for op, target, op_args in collective_plan[key][rank]:
                        norm_target = tuple(target) if isinstance(target, list) else target
                        norm_args = tuple(op_args) if isinstance(op_args, list) else op_args
                        calls.append((op, norm_target, norm_args))
                    return tensor
                if (attn_cp_size > 1
                        and len(self.ranks) == ranks // (dp_size * attn_cp_size)
                        and f"attn_tp:{key}" in collective_plan):
                    for op, target, op_args in collective_plan[f"attn_tp:{key}"][rank]:
                        norm_target = tuple(target) if isinstance(target, list) else target
                        norm_args = tuple(op_args) if isinstance(op_args, list) else op_args
                        calls.append((op, norm_target, norm_args))
                    return tensor
            self.record("all_reduce", tensor)
            return tensor

        def reduce_scatter_tensor(self, output, source):
            assert output.numel() * self.world_size == source.numel()
            assert output.dtype == source.dtype
            self.record("reduce_scatter", source)

        def all_gather_into_tensor(self, output, source):
            assert output.numel() == source.numel() * self.world_size
            assert output.dtype == source.dtype
            self.record("all_gather", output)

    groups = _qwen_groups(ranks, rank, dp_size, ep_size=ep_size, attn_cp_size=attn_cp_size, group_factory=Group)
    lengths = torch.as_tensor(sequence_lengths, device="cpu")
    dp_rank = rank // (ranks // dp_size)
    local_lengths = lengths.narrow(0, dp_rank * batch_size, batch_size).int()
    table = allocated_pages(local_lengths.tolist(), page_size, page_decode_steps)
    page_descriptor = page_geometry(table, local_lengths.tolist(), page_size)

    extra_args = {}
    if chunked_prefill_size is not None:
        extra_args["chunked_prefill_size"] = chunked_prefill_size
    if scheduler_recv_interval is not None:
        extra_args["scheduler_recv_interval"] = scheduler_recv_interval

    def _profile_hook(frame, event, arg):
        if event == "call" and record_executed is not None:
            fn = frame.f_code.co_filename
            if fn.startswith("/candidate/sglang/srt/"):
                module = fn.removeprefix("/candidate/")
                record_executed.setdefault(module, set()).add(frame.f_code.co_qualname)

    with override_platform(is_cuda=True):
        args = ServerArgs(
            model_path=directory, device="cpu", tp_size=ranks, ep_size=ep_size,
            dp_size=dp_size, attn_cp_size=attn_cp_size,
            enable_dp_attention=dp_size > 1, enable_dp_lm_head=dp_lm_head,
            mm_enable_dp_encoder=mm_enable_dp_encoder,
            page_size=page_size, mamba_ssm_dtype="bfloat16", kv_cache_dtype="fp8_e4m3",
            **extra_args,
        )
        publish(args, role="scheduler", ranks=SpawnRanks(world_rank=rank, gpu_id=rank))
        cfg = ModelConfig.from_server_args(args)
        from sglang.srt.eplb.expert_location import set_global_expert_location_metadata
        set_global_expert_location_metadata(None, allow_overwrite=True)
        dp_mod.initialize_dp_attention(args)
        dp_mod.init_dp_gathered_buffer(cfg)
        dp_mod.get_flags().dp.buffer_device = torch.device("meta")
        with ExitStack() as constructor:
            if find_spec("sglang.kernels.ops.sampling.sharded_topk_sampler") is not None:
                from sglang.kernels.ops.sampling import sharded_topk_sampler as sampler
                from sharded_sampler import ShardedSamplerReference
                constructor.enter_context(patch.object(sampler, "_get_ext", return_value=ShardedSamplerReference))
            if hasattr(qwen2_moe, "_is_cuda"):
                constructor.enter_context(patch.object(qwen2_moe, "_is_cuda", True))
            try:
                generation = build_qwen_moe(cfg.hf_config, ranks, rank, groups=groups)
            except ValueError as exc:
                if "shards over the attention TP group" in str(exc):
                    raise InvalidCandidateError(str(exc)) from exc
                raise
        model = generation.model
        if override_gdn_fused_in_proj is True:
            with patch.object(qwen3_5, "_is_cuda", True):
                for module in model.modules():
                    if isinstance(module, qwen3_5.Qwen3_5GatedDeltaNet):
                        module.finalize_fused_in_proj()
        elif override_gdn_fused_in_proj is None:
            prepare_fn = getattr(generation, "prepare_before_cuda_graph_capture", None)
            if prepare_fn is not None:
                with patch.object(qwen3_5, "_is_cuda", True):
                    if rank == 0 and record_executed is not None:
                        sys.setprofile(_profile_hook)
                    try:
                        prepare_fn(None)
                    finally:
                        if rank == 0 and record_executed is not None:
                            sys.setprofile(None)
        gdn_fused_flags = []
        for module in model.modules():
            if isinstance(module, qwen3_5.Qwen3_5GatedDeltaNet):
                is_fused = module._fused_in_proj_weight is not None
                if is_fused:
                    qkvz_w = module.in_proj_qkvz.weight
                    ba_w = module.in_proj_ba.weight
                    if (module._fused_in_proj_weight.shape != (qkvz_w.shape[0] + ba_w.shape[0], qkvz_w.shape[1])
                            or module._fused_in_proj_qkvz_width != qkvz_w.shape[0]
                            or module._fused_in_proj_weight.dtype != torch.bfloat16):
                        raise ValueError("Invalid fused GDN in_proj weight geometry")
                gdn_fused_flags.append(is_fused)
        if gdn_fused_flags and len(set(gdn_fused_flags)) != 1:
            raise ValueError("Inconsistent GDN fused in_proj state across layers")
        gdn_fused_in_proj = bool(gdn_fused_flags and gdn_fused_flags[0])
        with get_parallel().override(**groups), torch.device("meta"), ExitStack() as stack:
            if hasattr(qwen2_moe, "_is_cuda"):
                stack.enter_context(patch.object(qwen2_moe, "_is_cuda", True))
            ids = torch.arange(batch_size)
            offsets = local_lengths.long() - 1
            write_locs = (
                table[torch.arange(batch_size, device="cpu"), offsets // page_size].long() * page_size
                + offsets % page_size
            )
            batch = ForwardBatch(
                forward_mode=ForwardMode.DECODE, capture_hidden_mode=CaptureHiddenMode.NULL,
                batch_size=batch_size, input_ids=ids, req_pool_indices=ids,
                seq_lens=local_lengths.to("meta"), out_cache_loc=write_locs,
                seq_lens_sum=int(local_lengths.sum()),
            )
            batch.dp_padding_mode = dp_mod.DpPaddingMode.MAX_LEN
            batch.global_num_tokens_cpu = [batch_size] * dp_size
            batch.global_num_tokens_gpu = torch.tensor(batch.global_num_tokens_cpu, device="cpu")
            if dp_size > 1 and not dp_lm_head:
                batch.global_num_tokens_for_logprob_cpu = [batch_size] * dp_size
                batch.global_num_tokens_for_logprob_gpu = torch.tensor(
                    batch.global_num_tokens_for_logprob_cpu, device="cpu"
                )
            stack.enter_context(patch.object(dp_mod, "memcpy_func", dp_mod.memcpy_cpu))
            batch.global_dp_buffer_len = global_batch_size
            dp_mod.set_dp_buffer_len_from_batch(batch)

            def gate(block, layer_id):
                def apply(x):
                    logits = router_logits(layer_id, len(x), block.gate.weight.shape[0])
                    if logits.shape != (len(x), block.gate.weight.shape[0]) or logits.device.type != "cpu":
                        raise ValueError("Expected CPU router logits matching the current MoE input")
                    return logits, None
                return apply

            local_slots = cfg.hf_text_config.num_experts // ep_size
            local_intermediate = cfg.hf_text_config.moe_intermediate_size // moe_tp_size

            def expert_core(layer_id, interleaved):
                def apply(dispatch_output):
                    t_ids = dispatch_output.topk_output.topk_ids
                    if observe_dispatch is not None:
                        observe_dispatch(layer_id, t_ids.tolist())
                    local = t_ids[t_ids >= 0].long()
                    counts = torch.bincount(local, minlength=local_slots)
                    histogram = counts.tolist()
                    calls.append(("moe", layer_id, histogram))
                    geometry = (
                        t_ids.shape[0], cfg.hidden_size, local_intermediate,
                        len(histogram), t_ids.shape[1],
                    )
                    calls.append(("expert_geometry", layer_id, (geometry, histogram, interleaved)))
                    return StandardCombineInput(dispatch_output.hidden_states)
                return apply

            stack.enter_context(patch("sglang.srt.layers.moe.token_dispatcher.standard.get_device", return_value="cpu"))

            def shared_gate_add(x, weight, shared, routed):
                g = torch.sigmoid(x @ weight).unsqueeze(-1)
                return routed.add_(g * shared)

            stack.enter_context(patch.object(qwen2_moe, "fused_gate_sigmoid_mul_add", shared_gate_add))
            stack.enter_context(patch("sglang.srt.models.qwen3_5.fused_sigmoid_mul",
                                      lambda value, g, inplace: value * g.sigmoid()))
            from sglang.srt.layers.moe import topk as routing
            stack.enter_context(patch.object(routing, "_is_cuda", True))
            stack.enter_context(patch.object(routing, "fused_topk", fused_ep_softmax, create=True))

            orig_clone = torch.Tensor.clone

            for i, layer in enumerate(model.layers):
                instrument_layer(stack, layer, i, calls, tuple(local_lengths.tolist()), page_descriptor, table,
                                 mamba_slots, mamba_pool_size)
                block = layer.mlp
                stack.enter_context(patch.object(block.gate, "forward", gate(block, i)))
                stack.enter_context(patch.object(block.topk, "forward", block.topk.forward_cuda))
                method = block.experts.quant_method
                from sglang.srt.layers.quantization import unquant
                with patch.object(unquant, "_is_cuda", True):
                    method._maybe_interleave_w13_for_fused_swiglu(block.experts)
                stack.enter_context(patch.object(block.experts, "run_moe_core",
                                                 expert_core(i, method.w13_swiglu_interleaved)))

                # Observe shared-expert input clone() and dual-stream swap in forward_normal_dual_stream.
                orig_dual = block.forward_normal_dual_stream

                def wrap_dual(hidden_states, *a, _orig=orig_dual, _blk=block, _lid=i, **kw):
                    cloned = [False]
                    target_id = id(hidden_states)
                    start_idx = len(calls)

                    def tracked_clone(self, *ca, **ckw):
                        if id(self) == target_id and not cloned[0]:
                            cloned[0] = True
                            if override_shared_clone is not False:
                                dt = str(self.dtype).removeprefix("torch.")
                                calls.append(("tensor_clone", _lid, (int(self.shape[0]), int(self.shape[1]), dt)))
                        return orig_clone(self, *ca, **ckw)

                    with patch.object(torch.Tensor, "clone", tracked_clone):
                        if override_dual_stream_swap == "shared_first" and _blk.shared_expert is not None:
                            use_fused_gate = bool(kw.get("use_fused_gate", a[0] if a else False))
                            current_stream = torch.cuda.current_stream()
                            _blk.alt_stream.wait_stream(current_stream)
                            with torch.cuda.stream(_blk.alt_stream):
                                shared_in = hidden_states if override_shared_clone is False else hidden_states.clone()
                                shared_output = _blk._forward_shared_experts(
                                    shared_in, apply_gate=not use_fused_gate
                                )
                            router_output = _blk._forward_router_experts(hidden_states)
                            current_stream.wait_stream(_blk.alt_stream)
                            res = (router_output, shared_output)
                        elif override_dual_stream_swap is True and _blk.shared_expert is not None:
                            use_fused_gate = bool(kw.get("use_fused_gate", a[0] if a else False))
                            current_stream = torch.cuda.current_stream()
                            _blk.alt_stream.wait_stream(current_stream)
                            router_output = _blk._forward_router_experts(hidden_states)
                            with torch.cuda.stream(_blk.alt_stream):
                                shared_in = hidden_states if override_shared_clone is False else hidden_states.clone()
                                shared_output = _blk._forward_shared_experts(
                                    shared_in, apply_gate=not use_fused_gate
                                )
                            current_stream.wait_stream(_blk.alt_stream)
                            res = (router_output, shared_output)
                        else:
                            res = _orig(hidden_states, *a, **kw)
                    if not cloned[0]:
                        is_inplace = getattr(getattr(_blk.experts, "moe_runner_config", None), "inplace", True)
                        if is_inplace:
                            raise ValueError("Unsafe clone elimination with inplace routed experts")
                    sub = calls[start_idx:]
                    moe_pos = next((idx for idx, ev in enumerate(sub) if ev[0] == "moe"), None)
                    sw_in = next((idx for idx, ev in enumerate(sub) if ev[:3] == ("stream_switch", 0, 1)), None)
                    sw_out = next((idx for idx, ev in enumerate(sub) if ev[:3] == ("stream_switch", 1, 0)), None)
                    if moe_pos is not None and sw_in is not None and moe_pos < sw_in:
                        swapped = True
                    elif moe_pos is not None and sw_out is not None and moe_pos > sw_out:
                        swapped = "shared_first"
                    else:
                        swapped = False
                    clone_flags.append(bool(cloned[0] if override_shared_clone is None else override_shared_clone))
                    swap_flags.append(swapped if override_dual_stream_swap is None else override_dual_stream_swap)
                    return res

                stack.enter_context(patch.object(block, "forward_normal_dual_stream", wrap_dual))

            with ExitStack() as capture:
                capture_streams(capture, model, calls)
                if rank == 0 and record_executed is not None:
                    sys.setprofile(_profile_hook)
                try:
                    result = model(ids, (local_lengths - 1).to(device="meta", dtype=torch.int64), batch)
                finally:
                    if rank == 0 and record_executed is not None:
                        sys.setprofile(None)
            assert result.shape == (batch_size, cfg.hidden_size)

            from torch._subclasses.fake_tensor import FakeTensorMode
            with FakeTensorMode(allow_non_fake_inputs=True), torch.device("cuda"), ExitStack() as lm_stack:
                if dp_size > 1 and not dp_lm_head:
                    # 2-node 16-GPU disables single-node MultimemAllGatherer and uses TP all_gather.
                    gatherer = getattr(generation.logits_processor, "_logits_gatherer", None)
                    if gatherer is not None:
                        gatherer._state = None
                    prev_buf_dev = dp_mod.get_flags().dp.buffer_device
                    dp_mod.get_flags().dp.buffer_device = torch.device("cuda")
                    lm_stack.callback(setattr, dp_mod.get_flags().dp, "buffer_device", prev_buf_dev)

                    def memcpy_fake(dst, src, dim, offset, sz, offset_src):
                        return dp_mod.memcpy_cpu(dst, src, dim, dp_rank * batch_size, batch_size, offset_src)

                    lm_stack.enter_context(patch.object(dp_mod, "memcpy_func", memcpy_fake))
                hidden = torch.empty(result.shape, dtype=result.dtype)
                weight = torch.empty(generation.lm_head.weight.shape, dtype=generation.lm_head.weight.dtype)
                head = SimpleNamespace(weight=weight)
                from torch.utils._python_dispatch import TorchDispatchMode

                class ObserveLMHead(TorchDispatchMode):
                    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                        if func == torch.ops.aten.mm.default:
                            x, wt = args
                            calls.append(("lm_head_mm", str(x.dtype), (x.shape[0], x.shape[1], wt.shape[1])))
                        if func in (torch.ops.aten.clone.default, torch.ops.aten._to_copy.default):
                            src = args[0]
                            if src.numel() >= batch_size * cfg.hf_text_config.vocab_size:
                                dtype = (kwargs or {}).get("dtype", src.dtype)
                                key = (*src.shape, *src.stride(), str(src.dtype), str(dtype))
                                calls.append(("logits_copy", str(func), key))
                        if func == torch.ops.aten.copy_.default:
                            dst, src = args[0], args[1]
                            if isinstance(src, torch.Tensor) and src.numel() >= batch_size * cfg.hf_text_config.vocab_size:
                                key = (*src.shape, *src.stride(), str(src.dtype), str(dst.dtype))
                                calls.append(("logits_copy", str(func), key))
                        return func(*args, **(kwargs or {}))

                with ObserveLMHead():
                    output = generation.logits_processor(ids, hidden, head, batch)
                sample(output, batch, cfg.hf_text_config.vocab_size, 1.0, 20, 0.95, calls, server=args)

    shared_clone = True if not clone_flags else any(clone_flags)
    if clone_flags and len(set(clone_flags)) != 1:
        raise ValueError("Inconsistent shared-expert clone behavior across layers")
    dual_stream_swap = False if not swap_flags else swap_flags[0]
    if swap_flags and len(set(swap_flags)) != 1:
        raise ValueError("Inconsistent dual-stream swap behavior across layers")
    return calls, shared_clone, dual_stream_swap, gdn_fused_in_proj


def observe(prompts, key, options, orders, *, record_executed=None):
    import torch

    dp = options["dp"]
    dp_lm_head = bool(options.get("dp_lm_head", dp > 1))
    ep = options.get("ep", 16)
    attn_cp = options.get("attn_cp", 1)
    mm_dp_enc = bool(options.get("mm_enable_dp_encoder", False))
    if dp not in (1, 2, 4):
        raise ValueError(f"Unsupported DP size {dp}")
    if ep not in (1, 2, 4, 8, 16):
        raise ValueError(f"Unsupported EP size {ep}")
    if attn_cp not in (1, 2) or (dp > 1 and attn_cp != 1):
        raise ValueError(f"Unsupported attn_cp_size {attn_cp} for dp={dp}")
    moe_tp = 16 // ep
    local_slots = 512 // ep
    width = 16 // dp
    attn_tp = 16 // (dp * attn_cp)
    expected_q_heads = 32 // attn_tp
    order = sum(orders, [])
    lengths = [len(prompts[i]) + 1 for i in order]
    seed = int(key[:12], 16)

    # Observe or apply collective decomposition plan for 16-rank TP all_reduce.
    trusted_mode = Path("/trusted/collectives.json").is_file()
    if trusted_mode and options.get("collective_plan") is not None:
        collective_plan = options["collective_plan"]
    else:
        shapes = [(128, 4096, "bfloat16")]
        if dp > 1:
            shapes.append((128 // dp, 4096, "bfloat16"))
        collective_plan = _observe_all_reduce_plan(options, shapes, record_executed=record_executed)

    override_shared_clone = options.get("shared_clone") if trusted_mode else None
    override_dual_stream_swap = options.get("dual_stream_swap", False) if trusted_mode else None
    override_gdn_fused_in_proj = bool(options.get("gdn_fused_in_proj", False)) if trusted_mode else None

    traces, geometries = [], []
    routes_by_lane = [[[[] for _ in range(60)] for _ in prompts] for _ in range(moe_tp)]
    shared_clone_ranks = []
    dual_swap_ranks = []
    gdn_fused_ranks = []

    def logits(layer, rows, experts):
        if (rows, experts) != (128, 512):
            raise ValueError("Expected 128 requests and 512 experts")
        gen = torch.Generator(device="cpu").manual_seed(seed + layer)
        return torch.randn(rows, experts, device="cpu", generator=gen)[order]

    for rank in range(16):
        layers = []
        owner = rank // width
        ep_rank = rank // moe_tp
        tp_lane = rank % moe_tp
        local = [len(prompts[i]) + 1 for i in orders[owner]]

        def dispatch(layer, ids):
            if len(ids) != 128 or layer != len(layers):
                raise ValueError("Missing or reordered MoE dispatch")
            layers.append(layer)
            for rid, choices in zip(order, ids, strict=True):
                if len(choices) != 10:
                    raise ValueError("Expected top-10 dispatch")
                for index, expert in enumerate(choices):
                    if expert >= 0:
                        if expert >= local_slots:
                            raise ValueError(f"Expected rank-local EP{ep} IDs")
                        routes_by_lane[tp_lane][rid][layer].append((index, ep_rank * local_slots + expert))

        trace, shared_clone, dual_stream_swap, gdn_fused_in_proj = _bs128_decode_events(
            "/model",
            128,
            logits,
            dp_size=dp,
            dp_lm_head=dp_lm_head,
            ep_size=ep,
            attn_cp_size=attn_cp,
            mm_enable_dp_encoder=mm_dp_enc,
            rank=rank,
            sequence_lengths=lengths,
            page_size=64,
            page_decode_steps=1,
            chunked_prefill_size=options["chunk"],
            scheduler_recv_interval=options["interval"],
            observe_dispatch=dispatch,
            collective_plan=collective_plan,
            override_shared_clone=override_shared_clone,
            override_dual_stream_swap=override_dual_stream_swap,
            override_gdn_fused_in_proj=override_gdn_fused_in_proj,
            record_executed=record_executed if rank == 0 else None,
        )
        shared_clone_ranks.append(shared_clone)
        dual_swap_ranks.append(dual_stream_swap)
        gdn_fused_ranks.append(gdn_fused_in_proj)
        attention = [args for op, _, args in trace if op == "attention_geometry"]
        if (layers != list(range(60)) or len(attention) != 15
                or any(tuple(a[:4]) != (128 // dp, expected_q_heads, 1, 256) or list(a[4]) != local
                       or a[5] != attention[0][5] for a in attention)
                or sum(op == "gdn_geometry" for op, _, _ in trace) != 45
                or not any(op == "sampling" for op, _, _ in trace)):
            raise ValueError("Incomplete attention, expert or sampling coverage")
        if rank % width == 0:
            geometries.append(attention[0][5])
        if geometries[owner] != attention[0][5]:
            raise ValueError("Inconsistent TP page geometry")
        traces.append(trace)

    if len(set(shared_clone_ranks)) != 1:
        raise ValueError("Ranks disagree on shared-expert clone behavior")
    if len(set(dual_swap_ranks)) != 1:
        raise ValueError("Ranks disagree on dual-stream swap behavior")
    if len(set(gdn_fused_ranks)) != 1:
        raise ValueError("Ranks disagree on GDN fused in_proj behavior")
    for lane, routes in enumerate(routes_by_lane):
        for rid, rows in enumerate(routes):
            for lid, choices in enumerate(rows):
                if sorted(i for i, _ in choices) != list(range(10)) or len(set(v for _, v in choices)) != 10:
                    raise ValueError("Lost or duplicated expert assignments")
                if lane > 0 and sorted(choices) != sorted(routes_by_lane[0][rid][lid]):
                    raise ValueError("MoE TP lanes disagree on expert assignments")

    ranks_digest = [digest(t) for t in traces]
    requests_digest = [digest((rid, prompts[rid], rows, ranks_digest)) for rid, rows in enumerate(routes_by_lane[0])]
    device_record = dict(
        ranks=ranks_digest,
        requests=requests_digest,
        orders=orders,
        page_geometry=geometries,
        ep=ep,
        shared_clone=shared_clone_ranks[0],
        collective_plan=collective_plan,
    )
    if attn_cp != 1:
        device_record["attn_cp"] = attn_cp
    if dp > 1 and not dp_lm_head:
        device_record["dp_lm_head"] = False
    if dual_swap_ranks[0]:
        device_record["dual_stream_swap"] = dual_swap_ranks[0]
    if gdn_fused_ranks[0]:
        device_record["gdn_fused_in_proj"] = True
    result = dict(device=device_record)
    if trusted_mode:
        from statistics import median as _median
        from decode_timeline import native_network_lookup, replay_profile
        from decode_costs import kernel_lookup
        from bs128_fa3 import series, provenance

        network = json.loads(Path("/trusted/collectives.json").read_bytes())
        grid = json.loads(Path("/trusted/fa3.json").read_bytes())
        if (network["dp"] != dp or grid["device"] != network["device"]
                or grid["image"] != os.environ["BS128_IMAGE_ID"]
                or grid["torch"] != str(torch.__version__)
                or grid["seed_sha256"] != os.environ["BS128_SEED_SHA256"]):
            raise ValueError("Calibration device, topology, image, seed or runtime differs")
        if dp > 1 or "orders" in grid:
            from bs128_fa3 import LEGACY_PRODUCER_SHA256
            for field, value in provenance(os.environ["BS128_WORKLOAD_SHA256"]).items():
                if field == "producer_sha256" and dp in (1, 2) and grid[field] == LEGACY_PRODUCER_SHA256:
                    continue
                if grid[field] != value:
                    raise ValueError("Grid workload or probe implementation differs")
        probe = sha256(Path("/trusted/decode_fa3.py").read_bytes()).hexdigest()
        if attn_cp == 1:
            costs = series(grid, key, list(map(len, prompts)), geometries, probe, orders)
        else:
            hier = json.loads(Path("/gpu_unit/data/decode_bs128_hier_ep8_sm90.json").read_bytes())
            attn_tp8 = hier.get("attn_tp8_bs128", {})
            cp2_grid = attn_tp8.get("fa3_grids", {}).get(key)
            if (cp2_grid is None
                    or attn_tp8.get("device") != network["device"]
                    or attn_tp8.get("torch") != str(torch.__version__)
                    or cp2_grid.get("prompts_sha256") != key
                    or cp2_grid.get("probe_sha256") != probe
                    or cp2_grid.get("orders") != orders
                    or cp2_grid.get("layout", {}).get("rows") != 128
                    or cp2_grid.get("layout", {}).get("q_heads") != expected_q_heads
                    or len(cp2_grid.get("entries", [])) != 127
                    or tuple(cp2_grid["entries"][0]["page_geometry"]) != tuple(geometries[0])):
                raise ValueError("Unmatched attn_tp8_bs128 FA3 calibration grid")
            costs = [[_median(e["samples_us"]) for e in cp2_grid["entries"]]]
        other = kernel_lookup(Path("/gpu_unit/data"))

        def kernel(op, name, args):
            # The DAG substitutes the measured rank/step entry, never a mean.
            return ("paged_fa3", 0.0) if op == "attention_geometry" else other(op, name, args)

        result["timeline"] = replay_profile(
            traces,
            data=Path("/gpu_unit/data"),
            network=native_network_lookup(network, launches=1, data=Path("/gpu_unit/data")),
            kernel=kernel,
            attention_us=[costs[r // width] for r in range(16)],
        )
    return result
