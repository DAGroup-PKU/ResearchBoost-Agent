"""Confined real-PyTorch BS8 placement collector with exact symbolic weight provenance.

Runs inside the pinned network-none, read-only CPU container when a candidate
performs real PyTorch math on router/layernorm weights (e.g. Monte Carlo routing
estimation and expert permutation) during pre-pool / graph-setup placement.
Large MoE expert matrices (w13_weight, w2_weight) remain symbolic provenance
trackers so zero multi-hundred-GB weight memory is allocated while every expert
row transfer and allocator event is recorded for trusted bs8_storage.replay_events.
"""
import __future__
from collections import Counter
from contextlib import nullcontext
import json
import math
import sys
import threading
import typing
from pathlib import Path

import torch as real_torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pkg"))
from bs8_device import port_rows
sys.path.insert(0, str(ROOT / "gpu_unit"))
from bs8_dependency import observe, WrongResult
import bs8_placement as base_p


class _BarrierMesh:
    """Thread-synchronized 8-rank collective coordinator."""

    def __init__(self, world_size=8):
        self.world_size = world_size
        self.lock = threading.Lock()
        self.barrier = threading.Barrier(world_size)
        self.slots = [None] * world_size
        self.tags = [None] * world_size
        self.aborted = None

    def exchange(self, rank, tag, value):
        with self.lock:
            if self.aborted is not None:
                raise self.aborted
            self.tags[rank] = tag
            self.slots[rank] = value
        try:
            self.barrier.wait(timeout=180)
        except Exception as exc:
            self.abort(RuntimeError("collective barrier failed"))
            raise exc
        if self.aborted is not None:
            raise self.aborted
        if any(t != self.tags[0] for t in self.tags):
            err = ValueError(f"collective mismatch: {self.tags}")
            self.abort(err)
            raise err
        result = list(self.slots)
        try:
            self.barrier.wait(timeout=180)
        except Exception as exc:
            self.abort(RuntimeError("collective barrier failed"))
            raise exc
        return result

    def abort(self, exc):
        with self.lock:
            if self.aborted is None:
                self.aborted = exc
        try:
            self.barrier.abort()
        except Exception:
            pass


def _is_symbolic_shape(shape, dtype):
    if dtype != real_torch.bfloat16:
        return False
    if len(shape) == 3 and tuple(shape[1:]) in ((2048, 4096), (4096, 1024)):
        return True
    if len(shape) == 2 and tuple(shape) in ((2048, 4096), (4096, 1024), (512, 4096)):
        return True
    return False


def _norm_device(device):
    if device is None:
        return "cpu"
    if isinstance(device, real_torch.device):
        return "cpu"
    if isinstance(device, str) and device.startswith("cuda"):
        return "cpu"
    return "cpu"


def _is_cuda_device(device, dev_str, rank):
    if device is None:
        return False
    if device == dev_str or device == rank:
        return True
    if isinstance(device, real_torch.device):
        return device.type == "cuda"
    if isinstance(device, str):
        return device.startswith("cuda")
    return False


def _compile_unrestricted_region(original, submitted, mode):
    """Verify fixed regions outside editable boundaries and compile for container exec."""
    if mode == "loader":
        owner, signature, end = (
            "UnquantizedFusedMoEMethod",
            "process_weights_after_loading",
            "    def _maybe_interleave_w13_for_fused_swiglu(",
        )
        start = original.index("    def " + signature + "(", original.index("class " + owner + "("))
        start = original.index("\n", start) + 1
        tail = original[original.index(end, start):]
        base_p.check(submitted.startswith(original[:start]) and submitted.endswith(tail), "fixed source changed")
        body = submitted[start:-len(tail)]
        return compile(
            "def run(self, layer):\n" + body + "\n        return __boundary\n",
            owner,
            "exec",
            flags=__future__.annotations.compiler_flag,
        )
    if mode == "prepare":
        owner, signature, end = (
            "Qwen3_5ForCausalLM",
            "prepare_before_cuda_graph_capture",
            "    def set_dflash_layers_to_capture(",
        )
        start = original.index("    def " + signature + "(", original.index("class " + owner + "("))
        start = original.index("\n", start) + 1
        tail = original[original.index(end, start):]
        base_p.check(submitted.startswith(original[:start]) and submitted.endswith(tail), "fixed source changed")
        body = submitted[start:-len(tail)]
        import ast
        tree = ast.parse(
            "class _Region:\n    def prepare_before_cuda_graph_capture(self, model_runner=None):\n" + body
        )
        region_cls = tree.body[0]
        boundary_ret = ast.Return(value=ast.Name(id="__boundary", ctx=ast.Load()))
        ast.copy_location(boundary_ret, region_cls.body[0])
        region_cls.body[0].body.append(boundary_ret)
        mod = ast.Module(body=region_cls.body, type_ignores=[])
        ast.fix_missing_locations(mod)
        return compile(mod, owner, "exec", flags=__future__.annotations.compiler_flag)
    if mode == "pre_pool":
        cls_pos = original.index("class ModelRunner")
        fn_pos = original.index("    def alloc_memory_pool(", cls_pos)
        start = original.index("):\n", fn_pos) + 3
        end_marker = "        self.init_kv_cache_configurator(draft_parallel_layout)"
        end_pos = original.index(end_marker, start)
        tail = original[end_pos:]
        base_p.check(
            submitted.startswith(original[:start]) and submitted.endswith(tail),
            "fixed model_runner source changed",
        )
        body = submitted[start:-len(tail)]
        return compile(
            "def run_pre_pool(self, memory_pool_config=None, *, draft_parallel_layout=None):\n"
            + body
            + "\n        return __boundary\n",
            "ModelRunner",
            "exec",
            flags=__future__.annotations.compiler_flag,
        )
    raise ValueError("unknown region mode")


def _run_rank(
    rank,
    switches,
    loader_code,
    prepare_code,
    pre_pool_code,
    helper_codes,
    server_args,
    mesh,
    gate_weights,
    ln_weights,
    consumed_helpers,
    consumed_lock,
):
    events = []
    banks = {}
    dev = f"cuda:{rank}"
    group = object()
    boundary = object()
    live_bytes = [0, 0]
    pool_sized = False
    post_pool_free_base = base_p.POST_POOL_FREE_BASE

    def emit(*event):
        base_p.check(len(events) < 200000, "too many device operations")
        events.append(event)

    class Storage:
        def __init__(self, key, shape):
            self.key = key
            self.nbytes = 2 * math.prod(shape) if type(key) is int else 0
            self.phase = 1 if pool_sized else 0
            if type(key) is int:
                live_bytes[self.phase] += self.nbytes
                emit("alloc", key, shape)

        def __del__(self):
            if type(self.key) is int:
                live_bytes[self.phase] -= self.nbytes
                emit("free", self.key)

    class Matrix:
        is_cuda = True
        dtype = real_torch.bfloat16
        device = dev

        def __init__(self, key, shape, offset=0, squeezed=False, real_tensor=None):
            self._store = key if isinstance(key, Storage) else Storage(key, shape)
            self._shape = tuple(shape)
            self._offset = offset
            self._squeezed = squeezed
            self._real = real_tensor

        @property
        def shape(self):
            return self._shape[1:] if self._squeezed else self._shape

        @property
        def ndim(self):
            return len(self.shape)

        @property
        def data(self):
            return Matrix(self._store, self._shape, self._offset, squeezed=self._squeezed, real_tensor=self._real)

        def size(self, dim=None):
            return self.shape if dim is None else self.shape[dim]

        def numel(self):
            return math.prod(self.shape)

        def element_size(self):
            return 2

        def __len__(self):
            return self.shape[0]

        def is_contiguous(self):
            return True

        def contiguous(self):
            return self

        def detach(self):
            return self.data

        def float(self):
            base_p.check(self._real is not None, "unsupported float cast on symbolic matrix")
            return self._real.float()

        def clone(self):
            out = empty_like(self)
            out.copy_(self)
            return out

        def copy_(self, source):
            base_p.check(isinstance(source, Matrix) and source.shape == self.shape
                         and source._squeezed == self._squeezed)
            emit("copy", ref(self), ref(source))
            if self._real is not None and source._real is not None:
                self._real.copy_(source._real)
            return self

        def view(self, *shape):
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = tuple(shape[0])
            if shape == self.shape:
                return self
            base_p.check(
                not self._squeezed
                and len(shape) == len(self.shape) + 1
                and all(type(d) is int and d > 0 for d in shape)
                and shape[0] * shape[1] == self.shape[0]
                and tuple(shape[2:]) == self.shape[1:],
                "unsupported matrix view",
            )
            return _Matrix4DView(self, shape[0], shape[1])

        def __getitem__(self, key):
            if isinstance(key, real_torch.Tensor):
                base_p.check(not self._squeezed)
                return self.index_select(0, key)
            if type(key) is int:
                base_p.check(not self._squeezed)
                idx = key + len(self) if key < 0 else key
                base_p.check(0 <= idx < len(self))
                sub_real = self._real[idx] if self._real is not None else None
                return Matrix(self._store, (1, *self._shape[1:]), self._offset + idx, squeezed=True, real_tensor=sub_real)
            base_p.check(type(key) is slice and not self._squeezed)
            start, stop, stride = key.indices(len(self))
            base_p.check(stride == 1 and stop > start)
            sub_real = self._real[start:stop] if self._real is not None else None
            return Matrix(self._store, (stop - start, *self._shape[1:]), self._offset + start, real_tensor=sub_real)

        def narrow(self, dim, start, length):
            base_p.check(dim == 0 and 0 <= start < start + length <= len(self))
            return self[start:start + length]

        def unsqueeze(self, dim):
            base_p.check(dim == 0 and self._squeezed)
            sub_real = self._real.unsqueeze(0) if self._real is not None else None
            return Matrix(self._store, self._shape, self._offset, squeezed=False, real_tensor=sub_real)

        def squeeze(self, dim=0):
            base_p.check(dim == 0 and not self._squeezed and self._shape[0] == 1)
            sub_real = self._real.squeeze(0) if self._real is not None else None
            return Matrix(self._store, self._shape, self._offset, squeezed=True, real_tensor=sub_real)

        def index_select(self, dim, index):
            base_p.check(dim == 0 and isinstance(index, real_torch.Tensor) and index.ndim == 1)
            values = [int(x) for x in index.detach().cpu().tolist()]
            out_real = self._real.index_select(0, index.detach().cpu().long()) if self._real is not None else None
            out = Matrix(len(events), (len(values), *self.shape[1:]), real_tensor=out_real)
            emit("select", ref(out), ref(self), values)
            return out

        def index_copy_(self, dim, index, src):
            base_p.check(dim == 0 and isinstance(index, real_torch.Tensor) and index.ndim == 1)
            values = [int(x) for x in index.detach().cpu().tolist()]
            emit("scatter", ref(self), ref(src), values)
            if self._real is not None and isinstance(src, Matrix) and src._real is not None:
                self._real.index_copy_(0, index.detach().cpu().long(), src._real)
            return self

    class _Matrix4DView:
        def __init__(self, matrix, d0, d1):
            self._matrix = matrix
            self._d0 = d0
            self._d1 = d1

        @property
        def shape(self):
            return (self._d0, self._d1, *self._matrix.shape[1:])

        @property
        def ndim(self):
            return len(self.shape)

        def __getitem__(self, key):
            if type(key) is int:
                r = key + self._d0 if key < 0 else key
                base_p.check(0 <= r < self._d0)
                start = r * self._d1
                return self._matrix[start:start + self._d1]
            base_p.check(type(key) is tuple and len(key) == 2 and type(key[0]) is int and type(key[1]) is int)
            r = key[0] + self._d0 if key[0] < 0 else key[0]
            j = key[1] + self._d1 if key[1] < 0 else key[1]
            base_p.check(0 <= r < self._d0 and 0 <= j < self._d1)
            return self._matrix[r * self._d1 + j]

    def ref(matrix):
        base_p.check(isinstance(matrix, Matrix), "foreign tensor")
        return matrix._store.key, matrix._offset, matrix._shape

    def _norm_shape(shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list, real_torch.Size)):
            shape = tuple(shape[0])
        return tuple(int(d) for d in shape)

    def empty(*shape, dtype=None, device=None, **kw):
        shape = _norm_shape(shape)
        dt = real_torch.bfloat16 if dtype is None else dtype
        if _is_cuda_device(device, dev, rank) and _is_symbolic_shape(shape, dt):
            if shape in ((2048, 4096), (4096, 1024)):
                return Matrix(len(events), (1, *shape), squeezed=True)
            return Matrix(len(events), shape)
        return real_torch.empty(shape, dtype=dt, device="cpu")

    def empty_like(tensor, **kw):
        if isinstance(tensor, Matrix):
            return empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
        return real_torch.empty_like(tensor, device="cpu")

    def zeros(*shape, dtype=None, device=None, **kw):
        shape = _norm_shape(shape)
        return real_torch.zeros(shape, dtype=dtype, device="cpu")

    def ones(*shape, dtype=None, device=None, **kw):
        shape = _norm_shape(shape)
        return real_torch.ones(shape, dtype=dtype, device="cpu")

    def full(size, fill_value, *, dtype=None, device=None, **kw):
        shape = (size,) if type(size) is int else tuple(size)
        return real_torch.full(shape, fill_value, dtype=dtype, device="cpu")

    def randn(*shape, dtype=None, device=None, generator=None, **kw):
        shape = _norm_shape(shape)
        return real_torch.randn(shape, dtype=dtype, device="cpu", generator=generator)

    def make_tensor(data, *, dtype=None, device=None, **kw):
        return real_torch.tensor(data, dtype=dtype, device="cpu")

    def make_as_tensor(data, *, dtype=None, device=None, **kw):
        return real_torch.as_tensor(data, dtype=dtype, device="cpu")

    def make_arange(*a, dtype=None, device=None, **kw):
        return real_torch.arange(*a, dtype=dtype, device="cpu")

    def make_generator(device=None):
        return real_torch.Generator(device="cpu")

    def stack(tensors, dim=0):
        tensors = list(tensors)
        if tensors and isinstance(tensors[0], Matrix):
            base_p.check(dim == 0 and all(isinstance(t, Matrix) and t._squeezed for t in tensors))
            trailing = tensors[0].shape
            out = empty((len(tensors), *trailing), dtype=real_torch.bfloat16, device=dev)
            for i, t in enumerate(tensors):
                emit("copy", ref(out[i:i + 1]), ref(t))
            return out
        return real_torch.stack(tensors, dim=dim)

    def cat(tensors, dim=0):
        tensors = list(tensors)
        if tensors and isinstance(tensors[0], Matrix):
            base_p.check(dim == 0 and all(isinstance(t, Matrix) and not t._squeezed for t in tensors))
            trailing = tensors[0].shape[1:]
            out = empty((sum(len(t) for t in tensors), *trailing), dtype=real_torch.bfloat16, device=dev)
            pos = 0
            for t in tensors:
                n = len(t)
                out[pos:pos + n].copy_(t)
                pos += n
            return out
        return real_torch.cat(tensors, dim=dim)

    def index_select(inp, dim, idx):
        if isinstance(inp, Matrix):
            return inp.index_select(dim, idx)
        return real_torch.index_select(inp, dim, idx)

    def mem_get_info(device=None):
        if pool_sized:
            free = max(0, post_pool_free_base - live_bytes[1])
        else:
            free = max(
                0,
                base_p.PRELOAD_FREE_BYTES
                - base_p.MODEL_WEIGHT_BYTES_PER_RANK
                - base_p.PRE_CAPTURE_NON_PYTORCH_BYTES
                - live_bytes[0],
            )
        return free, base_p.TOTAL_DEVICE_BYTES

    def empty_cache():
        emit("empty_cache")

    def all_gather_into_tensor(output_tensor, input_tensor, group=None, async_op=False):
        base_p.check(not async_op)
        if isinstance(output_tensor, Matrix) and isinstance(input_tensor, Matrix):
            emit("gather", ref(output_tensor), ref(input_tensor))
            return
        base_p.check(isinstance(output_tensor, real_torch.Tensor) and isinstance(input_tensor, real_torch.Tensor))
        shards = mesh.exchange(rank, ("ag", tuple(input_tensor.shape), str(input_tensor.dtype)), input_tensor.detach().clone())
        gathered = real_torch.cat([s.reshape(-1) for s in shards], dim=0).view_as(output_tensor)
        output_tensor.copy_(gathered)

    def all_gather(tensor_list, input_tensor, group=None, async_op=False):
        base_p.check(not async_op and len(tensor_list) == 8)
        if isinstance(input_tensor, Matrix):
            emit("gather_list", [ref(t) for t in tensor_list], ref(input_tensor))
            return
        shards = mesh.exchange(rank, ("agl", tuple(input_tensor.shape), str(input_tensor.dtype)), input_tensor.detach().clone())
        for dst, src in zip(tensor_list, shards, strict=True):
            dst.copy_(src)

    def all_reduce(tensor, op="sum", group=None, async_op=False):
        base_p.check(not async_op and isinstance(tensor, real_torch.Tensor))
        shards = mesh.exchange(rank, ("ar", op, tuple(tensor.shape), str(tensor.dtype)), tensor.detach().clone())
        stacked = real_torch.stack(shards, dim=0)
        if op == "min":
            reduced = stacked.min(dim=0).values
        elif op == "max":
            reduced = stacked.max(dim=0).values
        elif op == "sum":
            reduced = stacked.sum(dim=0)
        elif op == "prod":
            reduced = stacked.prod(dim=0)
        else:
            raise ValueError(f"unsupported reduce op {op}")
        tensor.copy_(reduced)

    def broadcast(tensor, src=0, group=None, async_op=False):
        base_p.check(not async_op and 0 <= src < 8)
        if isinstance(tensor, Matrix):
            emit("broadcast", ref(tensor), src)
            return
        shards = mesh.exchange(rank, ("bc", src, tuple(tensor.shape), str(tensor.dtype)), tensor.detach().clone())
        tensor.copy_(shards[src])

    def install(block, *slots):
        base_p.check(block in blocks and block not in banks and len(slots) in (0, 2))
        if slots:
            base_p.check(
                isinstance(slots[0], Matrix)
                and isinstance(slots[1], Matrix)
                and not slots[0]._squeezed
                and not slots[1]._squeezed
                and 1 <= len(slots[0]) <= 32
                and len(slots[0]) == len(slots[1])
                and slots[0].shape[1:] == (2048, 4096)
                and slots[1].shape[1:] == (4096, 1024),
                "invalid device bank shape",
            )
        banks[block] = slots

    parallel = base_p.Frozen(
        moe_ep_rank=rank,
        moe_ep_size=8,
        tp_rank=rank,
        tp_size=8,
        moe_ep_group=base_p.Frozen(device_group=group),
    )
    reduce_op = base_p.Frozen(MIN="min", MAX="max", SUM="sum", PRODUCT="prod")
    dist_mod = base_p.Frozen(
        is_initialized=lambda: True,
        all_gather_into_tensor=all_gather_into_tensor,
        all_gather=all_gather,
        all_reduce=all_reduce,
        broadcast=broadcast,
        ReduceOp=reduce_op,
        get_global_rank=lambda g, r: r,
        get_rank=lambda group=None: rank,
        get_world_size=lambda group=None: 8,
    )
    cuda_mod = base_p.Frozen(
        empty_cache=empty_cache,
        synchronize=lambda device=None: None,
        mem_get_info=mem_get_info,
        is_available=lambda: True,
    )

    class _TorchShim:
        Tensor = real_torch.Tensor
        device = str
        distributed = dist_mod
        cuda = cuda_mod
        linalg = real_torch.linalg
        bfloat16 = real_torch.bfloat16
        float32 = real_torch.float32
        float16 = real_torch.float16
        long = real_torch.long
        int64 = real_torch.int64
        int32 = real_torch.int32
        bool = real_torch.bool
        no_grad = staticmethod(nullcontext)
        Generator = staticmethod(make_generator)
        tensor = staticmethod(make_tensor)
        as_tensor = staticmethod(make_as_tensor)
        arange = staticmethod(make_arange)

        def __getattr__(self, name):
            return getattr(real_torch, name)

    torch_shim = _TorchShim()
    torch_shim.empty = empty
    torch_shim.empty_like = empty_like
    torch_shim.zeros = zeros
    torch_shim.ones = ones
    torch_shim.full = full
    torch_shim.randn = randn
    torch_shim.stack = stack
    torch_shim.cat = cat
    torch_shim.index_select = index_select
    noop = lambda *a, **kw: None
    logger = base_p.Frozen(info=noop, warning=noop, debug=noop, error=noop)
    modules = {
        "__future__": base_p.Frozen(annotations=__future__.annotations),
        "logging": base_p.Frozen(getLogger=lambda name=None: logger),
        "collections": base_p.Frozen(Counter=Counter),
        "math": math,
        "typing": typing,
        "torch": torch_shim,
        "torch.distributed": dist_mod,
        "bs8_device": base_p.Frozen(install=install, port_rows=port_rows),
        "sglang.srt.runtime_context": base_p.Frozen(
            get_parallel=lambda: parallel,
            get_exec=lambda: base_p.Frozen(
                moe=base_p.Frozen(enable_eplb=False, expert_distribution_recorder_mode=None)
            ),
            get_lora=lambda: base_p.Frozen(enable_lora=False, lora_paths=None),
        ),
        "sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe": base_p.Frozen(
            register_fused_all_reduce_comm=noop
        ),
        "sglang.srt.layers.layer_boundary.fusions.custom_all_reduce_fusion": base_p.Frozen(
            install_terminal_finalize=lambda *a, **kw: None
        ),
        "sglang.kernels.ops.communication.nvls_direct_ar": base_p.Frozen(
            init_nvls_direct_ar=lambda *a, **kw: None, _jit_nvls_direct_ar_module=noop
        ),
        "sglang.kernels.ops.attention.hopper_gdn_decode_fused": base_p.Frozen(
            prewarm_hopper_gdn_decode_fused=noop
        ),
        "sglang.kernels.ops.attention.hopper_fp8_gqa4_d256_decode": base_p.Frozen(
            prewarm_hopper_fp8_gqa4_d256_decode=noop
        ),
        "sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate": base_p.Frozen(
            prewarm_hopper_qk_rmsnorm_rope_gate_fp8_kv=noop
        ),
        "sglang.kernels.ops.gemm.hopper_bf16_smallm_gemm": base_p.Frozen(
            prewarm_hopper_bf16_lm_head_stats=noop
        ),
    }

    import builtins as py_builtins
    safe_builtins = dict(vars(py_builtins))
    loaded_helpers = {}

    def custom_import(name, globals=None, locals=None, fromlist=(), level=0):
        if not level and name in helper_codes:
            if name not in loaded_helpers:
                ns = {"__builtins__": safe_builtins, "__name__": name}
                exec(helper_codes[name], ns)
                loaded_helpers[name] = base_p.Frozen(**{k: v for k, v in ns.items() if not k.startswith("__")})
            with consumed_lock:
                consumed_helpers.add(name)
            return loaded_helpers[name]
        if not level and name in modules:
            return modules[name if fromlist else name.split(".")[0]]
        raise ValueError("unsupported import: " + name)

    safe_builtins["__import__"] = custom_import

    class GemmaRMSNorm:
        def __init__(self, weight):
            self.weight = weight

    class TopKStub:
        top_k = 10
        num_expert_group = 1

        def named_parameters(self, recurse=True):
            return []

        def named_buffers(self, recurse=True):
            return []

        def routing_inputs(self):
            return (None, None)

    class GateStub:
        bias = None

        def __init__(self, weight):
            self.weight = weight

        def named_parameters(self, recurse=True):
            return [("weight", self.weight)]

        def named_buffers(self, recurse=True):
            return []

    class Experts:
        expert_map = None

        def __init__(self, layer):
            self.layer_id = layer
            self.ep_size = 8
            self.ep_rank = rank
            self.w13_weight = Matrix(f"up{layer}", (64, 2048, 4096))
            self.w2_weight = Matrix(f"down{layer}", (64, 4096, 1024))

        def named_parameters(self, recurse=True):
            return [("w13_weight", self.w13_weight), ("w2_weight", self.w2_weight)]

        def named_buffers(self, recurse=True):
            return []

    class Block:
        enable_shared_expert_fusion = False

        def __init__(self, layer, experts, gate):
            self.layer_id = layer
            self.experts = experts
            self.gate = gate
            self.topk = TopKStub()

    class _DummyType:
        pass

    scope = {
        "__builtins__": safe_builtins,
        "__boundary": boundary,
        "torch": torch_shim,
        "os": base_p.Frozen(environ=base_p.Frozen(get=switches.get)),
        "_is_cpu": False,
        "_is_cuda": True,
        "_use_aiter": False,
        "_is_npu": False,
        "_is_hip": False,
        "_QWEN3_5_ROCM_PACKED_MODEL_TYPES": ("qwen3_5_text", "qwen3_5_moe_text"),
        "logger": logger,
        "Qwen2MoeSparseMoeBlock": Block,
        "Qwen3_5GatedDeltaNet": _DummyType,
        "GemmaRMSNorm": GemmaRMSNorm,
        "is_dp_attention_enabled": lambda: False,
        "get_moe_a2a_backend": lambda: base_p.Frozen(is_mori=lambda: False),
        "get_parallel": lambda: parallel,
        "get_bool_env_var": lambda k, default="False": switches.get(k, default) == "1",
    }

    loader_ns = scope.copy()
    exec(loader_code, loader_ns)
    load_fn = loader_ns["run"]

    prepare_ns = scope.copy()
    prepare_methods = {}
    exec(prepare_code, prepare_ns, prepare_methods)

    class Quant:
        use_deep_gemm = use_flashinfer_cutlass = w13_swiglu_interleaved = False

        def _maybe_apply_flashinfer_trtllm_bf16_block_layout(self, layer):
            pass

        def _maybe_interleave_w13_for_fused_swiglu(self, layer):
            base_p.check(switches["SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED"] == "1")
            emit("swiglu", ref(layer.w13_weight))
            self.w13_swiglu_interleaved = True

    blocks = []
    layers_wrap = []
    for layer in range(60):
        experts, quant = Experts(layer), Quant()
        load_fn(quant, experts)
        base_p.check(quant.w13_swiglu_interleaved is True, "missing interleave")
        gate_mat = Matrix(f"gate{layer}", (512, 4096), real_tensor=gate_weights[layer].clone())
        blk = Block(layer, experts, GateStub(gate_mat))
        blocks.append(blk)
        layers_wrap.append(
            base_p.Frozen(
                mlp=blk,
                post_attention_layernorm=GemmaRMSNorm(ln_weights[layer].clone()),
            )
        )

    model_cls = type("Qwen3_5ForCausalLM", (), prepare_methods)
    model = model_cls()
    model.hidden_size = 4096
    model.config = base_p.Frozen(model_type="qwen3_5_moe_text")
    model.pp_group = base_p.Frozen(is_last_rank=True)
    model.norm = None
    model.modules = lambda: ()
    model.parameters = lambda: iter((base_p.Frozen(device=dev),))
    model.layers = tuple(layers_wrap)

    class RunnerObj:
        pass

    model_runner = RunnerObj()
    model_runner.device = dev
    model_runner.is_draft_worker = False
    model_runner.model = model
    model_runner.server_args = base_p.Frozen(
        mem_fraction_static=float((server_args or {}).get("--mem-fraction-static", 0.85))
    )
    model_runner.pre_model_load_memory = base_p.PRELOAD_FREE_BYTES / float(1 << 30)
    model_runner.memory_pool_config = None

    if pre_pool_code is not None:
        pre_ns = scope.copy()
        exec(pre_pool_code, pre_ns)
        base_p.check(pre_ns["run_pre_pool"](model_runner) is boundary, "skipped pre-pool memory init")
    emit("pool")
    pool_sized = True
    post_pool_free_base = base_p.compute_post_pool_free_base(server_args, live_bytes[0])
    base_p.check(model.prepare_before_cuda_graph_capture(model_runner) is boundary, "skipped graph preparation")
    for block in blocks:
        emit(
            "bind",
            ref(block.gate.weight),
            ref(block.experts.w13_weight),
            ref(block.experts.w2_weight),
            None if block not in banks else [ref(w) for w in banks[block]],
        )
    return events


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    inputs = sys.stdin.buffer.read()
    try:
        payload = json.loads(inputs)
        if len(payload) == 5:
            loader, prepare, router, extras, env = payload
            server_args = runner_pair = None
        elif len(payload) == 6:
            loader, prepare, router, extras, env, server_args = payload
            runner_pair = None
        elif len(payload) >= 7:
            loader, prepare, router, extras, env, server_args, runner_pair = payload[:7]
        else:
            raise ValueError("invalid placement input")
        router_consumed = observe(router, extras, env, base_p.safe_name, base_p.Frozen) or set()
        loader_code = _compile_unrestricted_region(loader[0], loader[1], "loader")
        prepare_code = _compile_unrestricted_region(prepare[0], prepare[1], "prepare")
        pre_pool_code = (
            _compile_unrestricted_region(runner_pair[0], runner_pair[1], "pre_pool")
            if runner_pair is not None and runner_pair[0] != runner_pair[1]
            else None
        )
        helper_codes = {
            name: compile(new, name, "exec", flags=__future__.annotations.compiler_flag)
            for name, (prev, new) in extras.items()
            if prev is None and name not in router_consumed
        }
        pack = real_torch.load(args.weights, map_location="cpu", weights_only=True)
        gate_weights = pack["gate_weights"]
        ln_weights = pack["ln_weights"]
        real_torch.set_num_threads(8)

        mesh = _BarrierMesh(8)
        results = [None] * 8
        errors = [None] * 8
        consumed_helpers = set()
        consumed_lock = threading.Lock()

        def worker(r):
            try:
                results[r] = _run_rank(
                    r,
                    env,
                    loader_code,
                    prepare_code,
                    pre_pool_code,
                    helper_codes,
                    server_args,
                    mesh,
                    gate_weights,
                    ln_weights,
                    consumed_helpers,
                    consumed_lock,
                )
            except Exception as exc:
                errors[r] = exc
                mesh.abort(exc)

        threads = [threading.Thread(target=worker, args=(r,), daemon=True) for r in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=300)
        for err in errors:
            if err is not None:
                raise err
        if any(r is None for r in results):
            raise RuntimeError("placement thread timed out")
        base_p.check(consumed_helpers == set(helper_codes), "Unobserved added source")
        data = json.dumps({"events": results}, separators=(",", ":"))
        base_p.check(len(data) < 64 << 20, "too many placement operations")
    except Exception as exc:
        data = json.dumps(
            {"error": type(exc).__name__ + ": " + str(exc)[:256], "wrong_result": isinstance(exc, WrongResult)}
        )
    sys.stdout.buffer.write(data.encode())


if __name__ == "__main__":
    main()
