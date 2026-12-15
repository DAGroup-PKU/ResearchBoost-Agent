"""Replay expert weight residency from the archived BF16 loader using one CPU label per expert matrix."""
import ast
import builtins
import math
import weakref
import __future__
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode


class LoaderAllocations:
    """Record virtual CUDA storage lifetimes while Gloo operates on actual CPU labels."""
    def __init__(self):
        self.events = []

    def allocate(self, tensor, nbytes):
        token = len(self.events)
        self.events.append(("malloc", token, nbytes))
        weakref.finalize(tensor, self.events.append, ("free", token))
        return tensor

    def empty_cache(self):
        self.events.append(("empty_cache",))


class ExpertMatrices:
    """Dense BF16 slabs with full virtual geometry and actual CPU ownership labels."""
    is_cuda = True
    device = torch.device("cuda")
    dtype = torch.bfloat16

    def __init__(self, shape, labels=None, *, allocations=None):
        self.allocations = allocations
        self.shape = tuple(shape)
        self.labels = torch.full((shape[0],), -1, dtype=torch.int64) if labels is None else labels
        if labels is None and allocations is not None:
            allocations.allocate(self.labels, math.prod(shape) * 2)
        if self.labels.shape != (shape[0],):
            raise ValueError("Each expert matrix must have one ownership label")

    @property
    def data(self):
        return self

    @data.setter
    def data(self, other):
        self.shape, self.labels = other.shape, other.labels

    def __getitem__(self, key):
        labels = self.labels[key]
        shape = (len(labels), *self.shape[1:])
        if self.allocations is not None:
            if labels.untyped_storage()._cdata != self.labels.untyped_storage()._cdata:
                self.allocations.allocate(labels, math.prod(shape) * 2)
            else:
                labels._expert_storage_owner = self.labels
        return ExpertMatrices(shape, labels, allocations=self.allocations)

    def contiguous(self):
        return self

    def copy_(self, other):
        if self.shape != other.shape:
            raise ValueError("Incompatible weight copies")
        self.labels.copy_(other.labels)

    def index_select(self, dim, indices):
        assert dim == 0
        return self[indices]

    def index_copy_(self, dim, indices, src):
        assert dim == 0 and self.shape[1:] == src.shape[1:]
        self.labels.index_copy_(dim, indices, src.labels)


def resident_bytes(layer):
    stores = {}
    for value in vars(layer).values():
        if isinstance(value, ExpertMatrices):
            storage = value.labels.untyped_storage()
            stores[storage._cdata] = storage.nbytes() // 8 * math.prod(value.shape[1:]) * 2
    return sum(stores.values())


def ep8_workspace_allocator(package, storage_sizes):
    """Run the submitted workspace factory with meta tensors and its native per-device cache."""
    source = package / "kernels/ops/moe/hopper_bf16_moe_smallm.py"
    tree = ast.parse(source.read_bytes())
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_get_ep8_workspace"]
    def allocate(shape, *, dtype, device):
        return torch.empty(shape, dtype=dtype, device="meta")
    api = SimpleNamespace(empty=allocate, zeros=allocate, int32=torch.int32,
                          float32=torch.float32, bfloat16=torch.bfloat16)
    cache = {}
    namespace = dict(torch=api, _EP8_WORKSPACES=cache)
    exec(compile(ast.Module([fn], type_ignores=[]), str(source), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    def acquire(*args):
        buffers = namespace[fn.name](*args)
        storages = {t.untyped_storage()._cdata: t.untyped_storage().nbytes()
                    for group in cache.values() for t in group}
        storage_sizes[:] = storages.values()
        return buffers
    return acquire


class RowGatherMemory(TorchDispatchMode):
    """CPU row labels model the full BF16 row copied by a native advanced index."""
    def __init__(self, allocations, row_bytes):
        super().__init__()
        self.allocations = allocations
        self.row_bytes = row_bytes

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if self.allocations is not None:
            if func == torch.ops.aten.index.Tensor:
                self.allocations.allocate(result, result.numel() * self.row_bytes)
            elif func in (torch.ops.aten.empty.memory_format, torch.ops.aten.arange.start,
                          torch.ops.aten.arange.default):
                self.allocations.allocate(result, result.nbytes)
        return result


class WeightRowLabels:
    """Expose the dense weight geometry while storing one CPU identifier per BF16 row."""
    device = torch.device("cuda")

    def __init__(self, labels, width):
        self.labels = labels
        self.shape = (*labels.shape, width)

    def __getitem__(self, index):
        return WeightRowLabels(self.labels[index], self.shape[-1])

    def __setitem__(self, index, other):
        self.labels[index] = other.labels


def replay_w13_layout(instance, layer, native, allocations):
    experts, rows, width = layer.w13_weight.shape
    identity = torch.arange(rows)
    labels = identity.repeat(experts, 1)
    config = SimpleNamespace(activation="silu", is_gated=True, gemm1_alpha=None,
                             gemm1_clamp_limit=None, swiglu_limit=None, apply_router_weight_on_input=False)
    shadow = SimpleNamespace(moe_runner_config=config, w13_weight=SimpleNamespace(
        data=WeightRowLabels(labels, width), dtype=layer.w13_weight.dtype))
    instance.w13_swiglu_interleaved = False
    with RowGatherMemory(allocations, 2 * width):
        native(instance, shadow)
    expected = identity.reshape(2, -1).T.flatten() if instance.w13_swiglu_interleaved else identity
    if not torch.equal(labels, expected.expand_as(labels)):
        raise ValueError("W13 rows do not match the layout declared by the native loader")
    layer.w13_swiglu_interleaved = instance.w13_swiglu_interleaved


def weight_loader(source, group, switches, *, model_source=None, workspace_sizes=None, allocations=None):
    rank, size = group.rank(), group.size()
    tree = ast.parse(Path(source).read_bytes())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UnquantizedFusedMoEMethod")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "process_weights_after_loading")
    layout = next(n for n in cls.body if getattr(n, "name", None) == "_maybe_interleave_w13_for_fused_swiglu")
    def tensor(values, dtype, device):
        value = torch.tensor(values, dtype=dtype)
        return allocations.allocate(value, value.nbytes) if allocations is not None else value

    api = SimpleNamespace(
        empty=lambda shape, dtype, device: (torch.empty(shape, dtype=dtype) if dtype == torch.long
                                            else ExpertMatrices(shape, allocations=allocations)),
        arange=lambda *args, device: torch.arange(*args),
        empty_like=lambda t: ExpertMatrices(t.shape, allocations=allocations),
        tensor=tensor,
        cuda=SimpleNamespace(empty_cache=allocations.empty_cache if allocations else lambda: None, synchronize=lambda: None), bfloat16=torch.bfloat16, long=torch.long)
    traffic = []
    def p2p(op, tensor, peer, group):
        traffic.append((op.__name__, peer, tensor.shape))
        request = dist.P2POp(op, tensor.labels, peer, group)
        request.virtual_bytes = 2 * math.prod(tensor.shape)
        return request
    def gather(out, local, group):
        if out.shape != (local.shape[0]*group.size(), *local.shape[1:]):
            raise ValueError("Expert gather has incompatible dimensions")
        traffic.append(("all_gather", group.size(), local.shape))
        dist.all_gather_into_tensor(out.labels, local.labels, group=group)
    def exchange(ops):
        if allocations is not None:
            allocations.events.append(("p2p_batch", [(op.op.__name__, op.peer, op.virtual_bytes) for op in ops]))
        return dist.batch_isend_irecv(ops)

    comm = SimpleNamespace(P2POp=p2p, isend=dist.isend, irecv=dist.irecv, is_initialized=dist.is_initialized,
                           batch_isend_irecv=exchange, get_process_group_ranks=dist.get_process_group_ranks,
                           all_gather_into_tensor=gather)
    parallel = SimpleNamespace(moe_ep_rank=rank, moe_ep_size=size, tp_size=size,
                               moe_ep_group=SimpleNamespace(device_group=group))
    workspace = None
    def imports(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch.distributed":
            return SimpleNamespace(distributed=comm)
        if name == "sglang.srt.runtime_context":
            return SimpleNamespace(get_parallel=lambda: parallel)
        if name == "sglang.kernels.ops.moe.hopper_bf16_moe_smallm":
            nonlocal workspace
            functions = {key: lambda *args: None for key in fromlist}
            if "_get_ep8_workspace" in functions and workspace_sizes is not None:
                if workspace is None:
                    workspace = ep8_workspace_allocator(Path(source).parents[3], workspace_sizes)
                functions["_get_ep8_workspace"] = workspace
            return SimpleNamespace(**functions)
        raise ImportError(name)
    method = type("UnquantizedFusedMoEMethod", (), {})
    namespace = dict(torch=api, __builtins__={**vars(builtins), "__import__": imports},
                     os=SimpleNamespace(environ=switches), UnquantizedFusedMoEMethod=method,
                     _use_aiter=False, _is_cpu=False, _is_npu=False,
                     get_moe_a2a_backend=lambda: SimpleNamespace(is_mori=lambda: False, is_none=lambda: True),
                     envs=SimpleNamespace(SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED=SimpleNamespace(
                         get=lambda: str(switches.get("SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED", "0")).lower() in ("1", "true"))),
                     get_lora=lambda: SimpleNamespace(enable_lora=False, lora_paths=None),
                     get_exec=lambda: SimpleNamespace(moe=SimpleNamespace(enable_eplb=False)),
                     get_bool_env_var=lambda k, default: str(switches.get(k, default)).lower() in ("1","true"),
                     get_parallel=lambda: parallel, _is_cuda=True,
                     logger=SimpleNamespace(info_once=lambda *a: None, info=lambda *a: None))
    exec(compile(ast.Module([fn], type_ignores=[]), str(source), "exec", flags=__future__.annotations.compiler_flag), namespace)
    layout_namespace = {**namespace, "__builtins__": vars(builtins)}
    exec(compile(ast.Module([layout], type_ignores=[]), str(source), "exec",
                 flags=__future__.annotations.compiler_flag), layout_namespace)
    instance = method()
    instance.use_deep_gemm = instance.use_flashinfer_cutlass = False
    instance._maybe_apply_flashinfer_trtllm_bf16_block_layout = lambda layer: None
    instance.with_bias = False
    instance.get_moe_runner_backend = lambda layer: SimpleNamespace(is_triton=lambda: True)
    instance._maybe_interleave_w13_for_fused_swiglu = lambda layer: replay_w13_layout(
        instance, layer, layout_namespace[layout.name], allocations)
    instance.w13_swiglu_interleaved = False
    post = Path(__file__).resolve().parents[1] / "refs/sglang_ep8_post_pool.py"
    if model_source is None:
        exec(compile(post.read_bytes(), str(post), "exec"), namespace)
    else:
        code = Path(model_source).read_bytes()
        tree = ast.parse(code)
        if (b"_ep8_backup" not in code and b"EP8_BACKUP_R" not in code
                and switches.get("SGLANG_OPT_SM90_MOE_EP8_BACKUP_R", "0") == "0"):
            # The pre-adaptation model never requests a post-pool EP8 backup.
            def finish_primary(model):
                if any(hasattr(layer.mlp.experts, "_ep8_backup_r") for layer in model.layers):
                    raise ValueError("Pre-pool loader requested an unsupported backup finalizer")
            return lambda layer: namespace[fn.name](instance, layer), finish_primary, traffic
        # Execute the EP8 part of graph preparation from the same revision as the loader.
        # Other preparation clauses initialize unrelated CUDA kernels and graph pools.
        matches = [(method, i) for method in ast.walk(tree)
                   if isinstance(method, ast.FunctionDef) and method.name == "prepare_before_cuda_graph_capture"
                   for i, stmt in enumerate(method.body) if isinstance(stmt, ast.Assign)
                   and any(isinstance(node, ast.Constant) and node.value == "SGLANG_OPT_SM90_MOE_EP8_BACKUP_R"
                           for node in ast.walk(stmt))]
        if len(matches) != 1:
            raise ValueError("Cannot identify the submitted EP8 post-pool loader")
        method, i = matches[0]
        if not isinstance(method.body[i+1], ast.If):
            raise ValueError("Unsupported EP8 graph preparation")
        wrapper = ast.parse("def finish(self): pass").body[0]
        wrapper.body = method.body[i:i+2]
        exec(compile(ast.Module([wrapper], type_ignores=[]), str(model_source), "exec"), namespace)
    return lambda layer: namespace[fn.name](instance, layer), namespace["finish"], traffic
