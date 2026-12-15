"""Isolated native load/prepare executor. No workload, timing or labels."""
import __future__
import ast
from collections import Counter
from contextlib import nullcontext
import ctypes as c
import json
import math
import os
import resource
import sys
import typing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'pkg'))
from bs8_device import port_rows
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bs8_dependency import observe, WrongResult


def confine():
    resource.setrlimit(resource.RLIMIT_CPU, (15, 16))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.platform == 'darwin':
        lib = c.CDLL('/usr/lib/libsandbox.dylib')
        profile = b'(version 1)(deny default)(allow sysctl-read)(allow file-write-data (literal "/dev/null"))'
        if lib.sandbox_init(profile, 0, None):
            raise RuntimeError('sandbox_init failed')
        return
    if not sys.platform.startswith('linux'):
        raise RuntimeError('unsupported sandbox OS')
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    # Single-threaded, input already consumed. No open, sockets, exec, fork,
    # ptrace, signals to other processes, or filesystem metadata syscalls.
    machine = os.uname().machine
    if machine == 'x86_64':
        arch = 0xc000003e
        allow = (1, 3, 9, 10, 11, 12, 13, 14, 15, 25, 28, 60, 202, 228, 231)
    elif machine == 'aarch64':
        arch = 0xc00000b7
        allow = (64, 57, 222, 226, 215, 214, 134, 135, 139, 216, 233, 93, 98, 113, 94)
    else:
        raise RuntimeError('unsupported sandbox architecture')

    class Filter(c.Structure):
        _fields_ = [('code', c.c_ushort), ('jt', c.c_ubyte), ('jf', c.c_ubyte), ('k', c.c_uint)]

    class Program(c.Structure):
        _fields_ = [('len', c.c_ushort), ('filter', c.POINTER(Filter))]

    rules = [(32, 0, 0, 4), (21, 1, 0, arch), (6, 0, 0, 0), (32, 0, 0, 0)]
    for nr in allow:
        rules.extend([(21, 0, 1, nr), (6, 0, 0, 0x7fff0000)])
    rules.append((6, 0, 0, 0x50001))  # EPERM
    arr = (Filter * len(rules))(*(Filter(*rule) for rule in rules))
    prog = Program(len(arr), arr)
    libc = c.CDLL(None)
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, c.byref(prog), 0, 0):
        raise RuntimeError('seccomp failed')


def check(condition, message='unsupported device operation'):
    if not condition:
        raise ValueError(message)


def safe_name(name):
    check(type(name) is str and '__' not in name and not name.startswith(
        ('gi_', 'cr_', 'ag_', 'f_', 'tb_', 'co_')) and name not in
        ('format', 'format_map', 'mro'), 'reflection not supported')
    return name


FIXED_MODEL_FIELDS = frozenset({
    'hidden_size', 'config', 'pp_group', 'norm', 'modules', 'parameters', 'layers',
})


def _validate_ast(nodes, skip_name=None):
    for root in nodes:
        for n in ast.walk(root):
            if isinstance(n, ast.Attribute):
                safe_name(n.attr)
            if isinstance(n, ast.Name) and n is not skip_name and n.id != '__name__':
                check(type(n.id) is str and '__' not in n.id
                      and n.id not in ('format', 'format_map', 'mro'), 'reflection not supported')
            if isinstance(n, ast.FunctionDef):
                safe_name(n.name)
            if isinstance(n, ast.ImportFrom):
                for alias in n.names:
                    safe_name(alias.name)
            if isinstance(n, (ast.Global, ast.Nonlocal, ast.ClassDef,
                              ast.Match, ast.TryStar, ast.Yield, ast.YieldFrom,
                              ast.AsyncFunctionDef)):
                raise ValueError('unsupported Python capability')


def region(pair, loader):
    # Pin the rest of the module, not the placement algorithm.
    original, submitted = pair
    owner, signature, end = (
        ('UnquantizedFusedMoEMethod', 'process_weights_after_loading',
         '    def _maybe_interleave_w13_for_fused_swiglu(') if loader else
        ('Qwen3_5ForCausalLM', 'prepare_before_cuda_graph_capture',
         '    def set_dflash_layers_to_capture('))
    start = original.index('    def ' + signature + '(', original.index('class ' + owner + '('))
    start = original.index('\n', start) + 1
    tail = original[original.index(end, start):]
    check(submitted.startswith(original[:start]) and submitted.endswith(tail), 'fixed source changed')
    compile(submitted, owner, 'exec', dont_inherit=True)
    body = submitted[start:-len(tail)]
    if loader:
        tree = ast.parse('def run(self, layer):\n' + body + '\n        return __boundary\n')
        check(len(tree.body) == 1, 'outside editable region')
        _validate_ast(tree.body, skip_name=tree.body[0].body[-1].value)
        return compile(tree, owner, 'exec', flags=__future__.annotations.compiler_flag)
    tree = ast.parse(
        'class _Region:\n    def prepare_before_cuda_graph_capture(self, model_runner=None):\n' + body
    )
    check(len(tree.body) == 1 and isinstance(tree.body[0], ast.ClassDef), 'outside editable region')
    region_cls = tree.body[0]
    check(len(region_cls.body) >= 1
          and all(isinstance(fn, ast.FunctionDef) for fn in region_cls.body)
          and region_cls.body[0].name == 'prepare_before_cuda_graph_capture',
          'outside editable region')
    seen_names = set()
    for fn in region_cls.body:
        safe_name(fn.name)
        check(fn.name not in seen_names, 'duplicate helper method')
        check(fn.name not in FIXED_MODEL_FIELDS, 'fixed runtime field')
        check(not fn.decorator_list or (
            len(fn.decorator_list) == 1
            and isinstance(fn.decorator_list[0], ast.Name)
            and fn.decorator_list[0].id == 'staticmethod'
        ), 'unsupported decorator')
        seen_names.add(fn.name)
    boundary_name = ast.Name(id='__boundary', ctx=ast.Load())
    boundary_ret = ast.Return(value=boundary_name)
    ast.copy_location(boundary_ret, region_cls.body[0])
    region_cls.body[0].body.append(boundary_ret)
    _validate_ast(region_cls.body, skip_name=boundary_name)
    mod = ast.Module(body=region_cls.body, type_ignores=[])
    ast.fix_missing_locations(mod)
    return compile(mod, owner, 'exec', flags=__future__.annotations.compiler_flag)


def pre_pool_region(pair):
    if pair is None:
        return None
    original, submitted = pair
    if original == submitted:
        return None
    cls_pos = original.index('class ModelRunner')
    fn_pos = original.index('    def alloc_memory_pool(', cls_pos)
    start = original.index('):\n', fn_pos) + 3
    end_marker = '        self.init_kv_cache_configurator(draft_parallel_layout)'
    end_pos = original.index(end_marker, start)
    tail = original[end_pos:]
    check(submitted.startswith(original[:start]) and submitted.endswith(tail),
          'fixed model_runner source changed')
    compile(submitted, 'ModelRunner', 'exec', dont_inherit=True)
    body = submitted[start:-len(tail)]
    tree = ast.parse(
        'def run_pre_pool(self, memory_pool_config=None, *, draft_parallel_layout=None):\n'
        + body + '\n        return __boundary\n'
    )
    check(len(tree.body) == 1, 'outside editable pre-pool region')
    _validate_ast(tree.body, skip_name=tree.body[0].body[-1].value)
    return compile(tree, 'ModelRunner', 'exec', flags=__future__.annotations.compiler_flag)


def compile_helper_module(source, name):
    tree = ast.parse(source)
    _validate_ast(tree.body)
    return compile(tree, name, 'exec', flags=__future__.annotations.compiler_flag)


class Frozen:
    def __init__(self, **fields):
        vars(self).update(fields)

    def __setattr__(self, name, value):
        raise ValueError('fixed runtime field')

    __delattr__ = __setattr__


TOTAL_DEVICE_BYTES = 150_121_283_584
PRELOAD_FREE_BYTES = 148_177_616_896
MODEL_WEIGHT_BYTES_PER_RANK = 99_200_000_000
# Pre-capture non-PyTorch CUDA/NCCL overhead already resident when
# torch.cuda.mem_get_info() is queried inside prepare_before_cuda_graph_capture()
# (BEFORE CUDA graph capture). Calibrated to real 8xH200 j394/j395 (~2.4 GiB
# pre-capture overhead -> ~18.30 GiB default / ~29.55 GiB with --max-total-tokens
# 262144), while bs8_allocator.POST_POOL_NON_PYTORCH_BYTES (8.0 GiB) enforces the
# full post-capture headroom required for SGLang's prefill + decode CUDA graphs.
PRE_CAPTURE_NON_PYTORCH_BYTES = 2_576_980_378
POST_POOL_NON_PYTORCH_BYTES = PRE_CAPTURE_NON_PYTORCH_BYTES
POST_POOL_FREE_BASE = int(0.15 * PRELOAD_FREE_BYTES) - PRE_CAPTURE_NON_PYTORCH_BYTES
KV_CELL_BYTES = 7_680
MAMBA_BYTES_PER_SLOT = 12_211_712
POOL_SIZING_KEYS = (
    '--mem-fraction-static',
    '--max-total-tokens',
    '--max-mamba-cache-size',
    '--mamba-full-memory-ratio',
)


def compute_post_pool_free_base(server_args, pre_pool_live_bytes=0):
    if not server_args or not any(k in server_args for k in POOL_SIZING_KEYS):
        return POST_POOL_FREE_BASE
    mem_frac = float(server_args.get('--mem-fraction-static', 0.85))
    mamba_ratio = float(server_args.get('--mamba-full-memory-ratio', 0.9))
    page_size = int(server_args.get('--page-size', 64))
    avail = max(0, PRELOAD_FREE_BYTES - MODEL_WEIGHT_BYTES_PER_RANK - pre_pool_live_bytes)
    budget = max(0, avail - int((1.0 - mem_frac) * PRELOAD_FREE_BYTES))
    if '--max-mamba-cache-size' in server_args:
        mamba_slots = int(server_args['--max-mamba-cache-size'])
    else:
        mamba_slots = int((budget * mamba_ratio / (1.0 + mamba_ratio)) // MAMBA_BYTES_PER_SLOT)
    mamba_bytes = min(budget, max(0, mamba_slots) * MAMBA_BYTES_PER_SLOT)
    kv_tokens = ((budget - mamba_bytes) // KV_CELL_BYTES // page_size) * page_size
    if '--max-total-tokens' in server_args:
        cap_tokens = (int(server_args['--max-total-tokens']) // page_size) * page_size
        kv_tokens = min(kv_tokens, cap_tokens)
    actual_pool_bytes = mamba_bytes + kv_tokens * KV_CELL_BYTES
    return max(0, avail - actual_pool_bytes - POST_POOL_NON_PYTORCH_BYTES)


class _CollectivePause(BaseException):
    __slots__ = ('seq', 'tag', 'payload')

    def __init__(self, seq, tag, payload):
        self.seq = seq
        self.tag = tag
        self.payload = payload


def run(rank, switches, loader, prepare, collectives=(), server_args=None,
        pre_pool=None, helper_code=None, consumed_helpers=None, gate_norms=None):
    events, banks = [], {}
    dev = f'cuda:{rank}'
    group, bf16, fp32, long, int32, boundary = object(), object(), object(), object(), object(), object()
    live_bytes = [0, 0]
    pool_sized = False
    post_pool_free_base = POST_POOL_FREE_BASE
    coll_seq = 0

    def emit(*event):
        check(len(events) < 50000, 'too many device operations')
        events.append(event)

    def sync_collective(tag, payload):
        nonlocal coll_seq
        seq = coll_seq
        coll_seq += 1
        if seq < len(collectives):
            expected_tag, result = collectives[seq]
            check(tag == expected_tag, 'collective mismatch')
            return result
        check(seq < 256, 'too many host collectives')
        raise _CollectivePause(seq, tag, payload)

    class Storage:
        def __init__(self, key, shape):
            self.key = key
            self.nbytes = 2 * math.prod(shape) if type(key) is int else 0
            self.phase = 1 if pool_sized else 0
            if type(key) is int:
                live_bytes[self.phase] += self.nbytes
                emit('alloc', key, shape)

        def __del__(self):
            if type(self.key) is int:
                live_bytes[self.phase] -= self.nbytes
                emit('free', self.key)

    class Tensor:
        __slots__ = ()

    class Matrix(Tensor):
        __slots__ = ('__store', '__offset', '__shape', '__squeezed')
        is_cuda, dtype, device = True, bf16, dev

        def __init__(self, key, shape, offset=0, squeezed=False):
            self.__store = key if type(key) is Storage else Storage(key, shape)
            self.__shape, self.__offset, self.__squeezed = tuple(shape), offset, squeezed

        @property
        def shape(self):
            return self.__shape[1:] if self.__squeezed else self.__shape

        @property
        def ndim(self):
            return len(self.shape)

        def view(self, *shape):
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = tuple(shape[0])
            if shape == self.shape:
                return self
            check(not self.__squeezed and len(shape) == len(self.shape) + 1
                  and all(type(d) is int and d > 0 for d in shape)
                  and shape[0] * shape[1] == self.shape[0]
                  and tuple(shape[2:]) == self.shape[1:],
                  'unsupported matrix view')
            return _Matrix4DView(self, shape[0], shape[1])

        @property
        def data(self):
            return Matrix(self.__store, self.__shape, self.__offset, squeezed=self.__squeezed)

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
            key = self.__store.key
            check(type(key) is str and key.startswith('gate') and not self.__squeezed
                  and self.__offset == 0 and self.__shape == (512, 4096),
                  'unsupported float cast on matrix')
            layer_idx = int(key[4:])
            if gate_norms is not None and 0 <= layer_idx < len(gate_norms):
                norms = [float(x) for x in gate_norms[layer_idx]]
            else:
                norms = [1.0] * 512
            return _GateFloatView(norms, self.__shape)

        def clone(self):
            return empty_like(self).copy_(self)

        def copy_(self, source):
            check(type(source) is Matrix and source.shape == self.shape
                  and source._Matrix__squeezed == self._Matrix__squeezed)
            emit('copy', ref(self), ref(source))
            return self

        def __getitem__(self, key):
            if type(key) is Index:
                check(not self.__squeezed)
                return self.index_select(0, key)
            if type(key) is int:
                check(not self.__squeezed)
                idx = key + len(self) if key < 0 else key
                check(0 <= idx < len(self))
                return Matrix(self.__store, (1, *self.__shape[1:]), self.__offset + idx, squeezed=True)
            check(type(key) is slice and not self.__squeezed)
            start, stop, stride = key.indices(len(self))
            check(stride == 1 and stop > start)
            return Matrix(self.__store, (stop-start, *self.__shape[1:]), self.__offset + start)

        def narrow(self, dim, start, length):
            check(dim == 0 and 0 <= start < start + length <= len(self))
            return self[start:start+length]

        def unsqueeze(self, dim):
            check(dim == 0 and self.__squeezed)
            return Matrix(self.__store, self.__shape, self.__offset, squeezed=False)

        def squeeze(self, dim=0):
            check(dim == 0 and not self.__squeezed and self.__shape[0] == 1)
            return Matrix(self.__store, self.__shape, self.__offset, squeezed=True)

        def index_select(self, dim, index):
            check(dim == 0 and type(index) is Index and index.device == dev
                  and index.dtype is long and len(index.shape) == 1)
            values = index._Index__read()
            out = empty((len(values), *self.shape[1:]), dtype=bf16, device=dev)
            emit('select', ref(out), ref(self), values)
            return out

        def index_copy_(self, dim, index, src):
            check(dim == 0 and type(index) is Index and index.device == dev
                  and index.dtype is long and len(index.shape) == 1)
            emit('scatter', ref(self), ref(src), index._Index__read())
            return self

    class _GateFloatView(Tensor):
        __slots__ = ('__norms', '__shape')

        def __init__(self, norms, shape):
            self.__norms = tuple(norms)
            self.__shape = tuple(shape)

        @property
        def shape(self):
            return self.__shape

        @property
        def ndim(self):
            return len(self.__shape)

        def detach(self):
            return self

        def float(self):
            return self

        def _row_norms(self):
            return list(self.__norms)

    class _FloatVec(Tensor):
        __slots__ = ('__values', '__shape', '__device')

        def __init__(self, values, shape, device='cpu'):
            self.__values = [float(x) for x in values]
            self.__shape = tuple(shape)
            self.__device = device

        def _read(self):
            return tuple(self.__values)

        def _write(self, values):
            check(len(values) == len(self.__values), 'different transfer extents')
            self.__values[:] = [float(x) for x in values]

        @property
        def shape(self):
            return self.__shape

        @property
        def ndim(self):
            return len(self.__shape)

        @property
        def device(self):
            return self.__device

        @property
        def dtype(self):
            return fp32

        def numel(self):
            return len(self.__values)

        def detach(self):
            return self

        def cpu(self):
            return _FloatVec(self.__values, self.__shape, device='cpu')

        def float(self):
            return self

        def item(self):
            check(len(self.__values) == 1)
            return float(self.__values[0])

        def tolist(self):
            if len(self.__shape) == 0:
                return float(self.__values[0])
            if len(self.__shape) == 1:
                return list(self.__values)
            r, c = self.__shape
            return [list(self.__values[i * c:(i + 1) * c]) for i in range(r)]

        def pow(self, exponent):
            check(type(exponent) in (int, float))
            return _FloatVec([x ** exponent for x in self.__values], self.__shape, device=self.__device)

        def view(self, *shape):
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = tuple(shape[0])
            n = len(self.__values)
            neg = [i for i, d in enumerate(shape) if d == -1]
            check(len(neg) <= 1 and all(type(d) is int and (d > 0 or d == -1) for d in shape))
            if neg:
                known = math.prod(d for d in shape if d != -1)
                check(known > 0 and n % known == 0)
                shape = tuple(n // known if d == -1 else d for d in shape)
            check(math.prod(shape) == n and len(shape) <= 2)
            return _FloatVec(self.__values, shape, device=self.__device)

        reshape = view

        def topk(self, k, dim=-1, largest=True, sorted=True):
            check(type(k) is int and k > 0)
            if len(self.__shape) == 1:
                check(dim in (0, -1) and k <= self.__shape[0])
                order = list(range(self.__shape[0]))
                order.sort(key=lambda idx: (-self.__values[idx] if largest else self.__values[idx], idx))
                top_idx = order[:k]
                top_vals = [self.__values[i] for i in top_idx]
                return Frozen(values=_FloatVec(top_vals, (k,), device=self.__device),
                              indices=Index(top_idx, device=self.__device))
            check(len(self.__shape) == 2 and dim in (1, -1))
            r, c = self.__shape
            check(k <= c)
            vals_out, idx_out = [], []
            for i in range(r):
                row = self.__values[i * c:(i + 1) * c]
                order = list(range(c))
                order.sort(key=lambda j: (-row[j] if largest else row[j], j))
                top_idx = order[:k]
                vals_out.extend(row[j] for j in top_idx)
                idx_out.append(top_idx)
            return Frozen(values=_FloatVec(vals_out, (r, k), device=self.__device),
                          indices=Index(idx_out, device=self.__device))

        def mean(self, dim=None):
            if dim is None:
                return _FloatVec([sum(self.__values) / len(self.__values)], (), device=self.__device)
            if dim < 0:
                dim += len(self.__shape)
            s = self.sum(dim=dim)
            denom = self.__shape[dim]
            return _FloatVec([x / denom for x in s._FloatVec__values], s.shape, device=self.__device)

        def std(self, dim=None, unbiased=True):
            check(dim is None and len(self.__values) > 0)
            m = sum(self.__values) / len(self.__values)
            denom = (len(self.__values) - 1) if (unbiased and len(self.__values) > 1) else len(self.__values)
            var = sum((x - m) ** 2 for x in self.__values) / denom
            return _FloatVec([math.sqrt(var)], (), device=self.__device)

        def sum(self, dim=None):
            if dim is None:
                return _FloatVec([sum(self.__values)], (), device=self.__device)
            if dim < 0:
                dim += len(self.__shape)
            check(len(self.__shape) == 2 and dim in (0, 1))
            r, c = self.__shape
            if dim == 1:
                return _FloatVec([sum(self.__values[i * c:(i + 1) * c]) for i in range(r)], (r,), device=self.__device)
            return _FloatVec([sum(self.__values[i * c + j] for i in range(r)) for j in range(c)], (c,), device=self.__device)

        def max(self, dim=None):
            check(dim is None and len(self.__values) > 0)
            return _FloatVec([max(self.__values)], (), device=self.__device)

        def min(self, dim=None):
            check(dim is None and len(self.__values) > 0)
            return _FloatVec([min(self.__values)], (), device=self.__device)

    def make_tensor(data, *, device='cpu', dtype=None):
        if dtype is fp32:
            check(device in (dev, 'cpu'))
            if isinstance(data, _FloatVec):
                return _FloatVec(data._read(), data.shape, device=device)
            if type(data) in (int, float):
                return _FloatVec([float(data)], (), device=device)
            seq = list(data)
            check(0 < len(seq) <= 4096)
            if isinstance(seq[0], (list, tuple)):
                rows = [list(r) for r in seq]
                cols = len(rows[0])
                check(cols > 0 and all(len(r) == cols for r in rows))
                flat = [float(x) for r in rows for x in r]
                return _FloatVec(flat, (len(rows), cols), device=device)
            return _FloatVec([float(x) for x in seq], (len(seq),), device=device)
        return Index(data, device=device, dtype=long if dtype is None else dtype)

    def vector_norm(tensor, ord=2, dim=None, keepdim=False):
        check(isinstance(tensor, _GateFloatView) and ord in (2, 2.0, None)
              and dim in (1, -1) and not keepdim, 'unsupported vector_norm')
        norms = tensor._row_norms()
        return _FloatVec(norms, (len(norms),))

    class _Matrix4DView(Tensor):
        __slots__ = ('__matrix', '__d0', '__d1')

        def __init__(self, matrix, d0, d1):
            self.__matrix = matrix
            self.__d0 = d0
            self.__d1 = d1

        @property
        def shape(self):
            return (self.__d0, self.__d1, *self.__matrix.shape[1:])

        @property
        def ndim(self):
            return len(self.shape)

        def __getitem__(self, key):
            if type(key) is int:
                r = key + self.__d0 if key < 0 else key
                check(0 <= r < self.__d0)
                start = r * self.__d1
                return self.__matrix[start:start + self.__d1]
            check(type(key) is tuple and len(key) == 2 and type(key[0]) is int and type(key[1]) is int)
            r = key[0] + self.__d0 if key[0] < 0 else key[0]
            j = key[1] + self.__d1 if key[1] < 0 else key[1]
            check(0 <= r < self.__d0 and 0 <= j < self.__d1)
            return self.__matrix[r * self.__d1 + j]

    def ref(matrix):
        check(type(matrix) is Matrix, 'foreign tensor')
        return matrix._Matrix__store.key, matrix._Matrix__offset, matrix._Matrix__shape

    def _normalize_shape(shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return shape

    def empty(*shape, dtype=bf16, device=None):
        shape = _normalize_shape(shape)
        check(device == dev and dtype in (bf16, long, int32))
        if dtype is bf16:
            check(len(shape) in (2, 3) and all(type(i) is int and 0 < i <= 4096 for i in shape))
            if shape in ((2048, 4096), (4096, 1024)):
                return Matrix(len(events), (1, *shape), squeezed=True)
            return Matrix(len(events), shape)
        check(1 <= len(shape) <= 2 and all(type(i) is int and 0 < i <= 4096 for i in shape)
              and math.prod(shape) <= 4096)
        return Index._Index__from_parts([None] * math.prod(shape), shape, dtype, device, alloc=True)

    def _make_filled_index(shape, fill_value, dtype=long, device=None):
        shape = _normalize_shape(shape)
        target_dev = 'cpu' if device is None else device
        target_dtype = long if dtype is None else dtype
        check(type(fill_value) in (int, bool))
        check(target_dev in (dev, 'cpu') and target_dtype in (long, int32))
        check(0 <= len(shape) <= 2 and all(type(i) is int and 0 < i <= 4096 for i in shape)
              and math.prod(shape) <= 4096)
        return Index._Index__from_parts(
            [int(fill_value)] * math.prod(shape),
            shape,
            target_dtype,
            target_dev,
            alloc=(target_dev == dev),
        )

    def zeros(*shape, dtype=long, device=None):
        return _make_filled_index(shape, 0, dtype=dtype, device=device)

    def ones(*shape, dtype=long, device=None):
        return _make_filled_index(shape, 1, dtype=dtype, device=device)

    def full(size, fill_value, *, dtype=long, device=None):
        shape = (size,) if type(size) is int else tuple(size)
        return _make_filled_index(shape, fill_value, dtype=dtype, device=device)

    def empty_like(tensor):
        check(isinstance(tensor, Tensor))
        return empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)

    class Index(Tensor):
        __slots__ = ('__values', '__shape', '__dtype', '__device', '__key')

        def __init__(self, data, *, device='cpu', dtype=long):
            if type(data) is Index:
                vals = list(data._Index__read())
                shape = data._Index__shape
            elif type(data) in (int, bool):
                vals = [int(data)]
                shape = ()
            else:
                seq = list(data)
                check(len(seq) > 0)
                if isinstance(seq[0], (list, tuple, range)):
                    rows = [list(r) for r in seq]
                    cols = len(rows[0])
                    check(cols > 0 and all(len(r) == cols for r in rows))
                    shape = (len(rows), cols)
                    vals = [x for r in rows for x in r]
                else:
                    shape = (len(seq),)
                    vals = seq
                check(all(type(i) in (int, bool) for i in vals))
                vals = [int(i) for i in vals]
            check(device in (dev, 'cpu') and dtype in (long, int32) and 0 < len(vals) <= 4096)
            self.__values = vals
            self.__shape = tuple(shape)
            self.__dtype = dtype
            self.__device = device
            if device == dev:
                words = 4 if dtype is long else 2
                self.__key = Storage(len(events), (len(vals), words))
                emit('indices', len(vals))
            else:
                self.__key = None

        @classmethod
        def __from_parts(cls, values, shape, dtype, device, *, alloc=False, key=None):
            obj = cls.__new__(cls)
            obj.__values = values
            obj.__shape = tuple(shape)
            obj.__dtype = dtype
            obj.__device = device
            if alloc and device == dev:
                words = 4 if dtype is long else 2
                obj.__key = Storage(len(events), (len(values), words))
            else:
                obj.__key = key
            return obj

        def __read(self):
            check(None not in self.__values, 'uninitialized tensor')
            return tuple(self.__values)

        def __write(self, values):
            check(len(values) == len(self.__values), 'different transfer extents')
            self.__values[:] = values

        def __dtype_name(self):
            return 'int64' if self.__dtype is long else 'int32'

        @property
        def shape(self):
            return self.__shape

        @property
        def ndim(self):
            return len(self.__shape)

        @property
        def dtype(self):
            return self.__dtype

        @property
        def device(self):
            return self.__device

        @property
        def is_cuda(self):
            return self.__device == dev

        @property
        def data(self):
            return self.detach()

        def size(self, dim=None):
            return self.__shape if dim is None else self.__shape[dim]

        def numel(self):
            return len(self.__values)

        def element_size(self):
            return 8 if self.__dtype is long else 4

        def __len__(self):
            check(len(self.__shape) >= 1)
            return self.__shape[0]

        def is_contiguous(self):
            return True

        def contiguous(self):
            return self

        def detach(self):
            return Index._Index__from_parts(self.__values, self.__shape, self.__dtype, self.__device, key=self.__key)

        def cpu(self):
            return Index._Index__from_parts(list(self.__read()), self.__shape, self.__dtype, 'cpu')

        def reshape(self, *shape):
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = tuple(shape[0])
            n = len(self.__values)
            neg = [i for i, d in enumerate(shape) if d == -1]
            check(len(neg) <= 1 and all(type(d) is int and (d > 0 or d == -1) for d in shape))
            if neg:
                known = math.prod(d for d in shape if d != -1)
                check(known > 0 and n % known == 0)
                shape = tuple(n // known if d == -1 else d for d in shape)
            check(math.prod(shape) == n and len(shape) <= 2)
            return Index._Index__from_parts(self.__values, shape, self.__dtype, self.__device, key=self.__key)

        def item(self):
            vals = self.__read()
            check(len(vals) == 1)
            return vals[0]

        def tolist(self):
            vals = self.__read()
            if len(self.__shape) == 0:
                return vals[0]
            if len(self.__shape) == 1:
                return list(vals)
            rows, cols = self.__shape
            return [list(vals[r * cols:(r + 1) * cols]) for r in range(rows)]

        def clone(self):
            return Index._Index__from_parts(list(self.__read()), self.__shape, self.__dtype, self.__device,
                                            alloc=(self.__device == dev))

        def copy_(self, source):
            check(type(source) is Index and source.shape == self.shape)
            self.__write(source._Index__read())
            return self

        def fill_(self, value):
            check(type(value) in (int, bool))
            self.__values[:] = [int(value)] * len(self.__values)
            return self

        def zero_(self):
            return self.fill_(0)

        def __int__(self):
            return int(self.item())

        def __bool__(self):
            return bool(self.item())

        def __getitem__(self, key):
            ndim = len(self.__shape)
            if ndim == 0:
                check(key == ())
                return Index._Index__from_parts([self.__values[0]], (), self.__dtype, self.__device, key=self.__key)
            if ndim == 1:
                n = self.__shape[0]
                if type(key) is int:
                    idx = key + n if key < 0 else key
                    check(0 <= idx < n)
                    return Index._Index__from_parts([self.__values[idx]], (), self.__dtype, self.__device, key=self.__key)
                check(type(key) is slice)
                vals = self.__values[key]
                check(len(vals) > 0)
                return Index._Index__from_parts(list(vals), (len(vals),), self.__dtype, self.__device, key=self.__key)
            rows, cols = self.__shape
            if type(key) is int:
                r = key + rows if key < 0 else key
                check(0 <= r < rows)
                return Index._Index__from_parts(
                    list(self.__values[r * cols:(r + 1) * cols]),
                    (cols,),
                    self.__dtype,
                    self.__device,
                    key=self.__key,
                )
            if type(key) is slice:
                r_idxs = list(range(*key.indices(rows)))
                check(len(r_idxs) > 0)
                vals = [self.__values[r * cols + c] for r in r_idxs for c in range(cols)]
                return Index._Index__from_parts(vals, (len(r_idxs), cols), self.__dtype, self.__device, key=self.__key)
            check(type(key) is tuple and len(key) == 2)
            k0, k1 = key
            if type(k0) is int:
                r = k0 + rows if k0 < 0 else k0
                check(0 <= r < rows)
                r_idxs = [r]
            else:
                check(type(k0) is slice)
                r_idxs = list(range(*k0.indices(rows)))
                check(len(r_idxs) > 0)
            if type(k1) is int:
                c = k1 + cols if k1 < 0 else k1
                check(0 <= c < cols)
                c_idxs = [c]
            else:
                check(type(k1) is slice)
                c_idxs = list(range(*k1.indices(cols)))
                check(len(c_idxs) > 0)
            vals = [self.__values[r * cols + c] for r in r_idxs for c in c_idxs]
            if type(k0) is int and type(k1) is int:
                out_shape = ()
            elif type(k0) is int:
                out_shape = (len(c_idxs),)
            elif type(k1) is int:
                out_shape = (len(r_idxs),)
            else:
                out_shape = (len(r_idxs), len(c_idxs))
            return Index._Index__from_parts(vals, out_shape, self.__dtype, self.__device, key=self.__key)

        def __setitem__(self, key, value):
            def _extract_values(count):
                if type(value) in (int, bool):
                    return [int(value)] * count
                if type(value) is Index:
                    raw = value._Index__read()
                    if len(raw) == 1 and len(value.shape) == 0:
                        return [raw[0]] * count
                    check(len(raw) == count)
                    return list(raw)
                if isinstance(value, (list, tuple)):
                    if value and isinstance(value[0], (list, tuple)):
                        flat = [x for row in value for x in row]
                    else:
                        flat = list(value)
                    check(len(flat) == count and all(type(x) in (int, bool) for x in flat))
                    return [int(x) for x in flat]
                check(False)

            ndim = len(self.__shape)
            if ndim == 0:
                check(key == ())
                self.__values[0] = _extract_values(1)[0]
                return
            if ndim == 1:
                n = self.__shape[0]
                if type(key) is int:
                    idx = key + n if key < 0 else key
                    check(0 <= idx < n)
                    self.__values[idx] = _extract_values(1)[0]
                    return
                check(type(key) is slice)
                indices = list(range(*key.indices(n)))
                vals = _extract_values(len(indices))
                for idx, val in zip(indices, vals, strict=True):
                    self.__values[idx] = val
                return
            rows, cols = self.__shape
            if type(key) in (int, slice):
                k0, k1 = key, slice(None)
            else:
                check(type(key) is tuple and len(key) == 2)
                k0, k1 = key
            if type(k0) is int:
                r = k0 + rows if k0 < 0 else k0
                check(0 <= r < rows)
                r_idxs = [r]
            else:
                check(type(k0) is slice)
                r_idxs = list(range(*k0.indices(rows)))
            if type(k1) is int:
                c = k1 + cols if k1 < 0 else k1
                check(0 <= c < cols)
                c_idxs = [c]
            else:
                check(type(k1) is slice)
                c_idxs = list(range(*k1.indices(cols)))
            vals = _extract_values(len(r_idxs) * len(c_idxs))
            pos = 0
            for r in r_idxs:
                base = r * cols
                for c in c_idxs:
                    self.__values[base + c] = vals[pos]
                    pos += 1

    original_group = group

    def gather(output_tensor, input_tensor, group=None, async_op=False):
        check((group is None or group is original_group) and not async_op)
        if type(output_tensor) is Matrix and type(input_tensor) is Matrix:
            emit('gather', ref(output_tensor), ref(input_tensor))
            return
        check(type(output_tensor) is Index and type(input_tensor) is Index
              and output_tensor.device == dev and input_tensor.device == dev
              and output_tensor.dtype is input_tensor.dtype
              and output_tensor.numel() == 8 * input_tensor.numel())
        vals = input_tensor._Index__read()
        tag = ('all_gather', input_tensor.shape, input_tensor._Index__dtype_name())
        output_tensor._Index__write(sync_collective(tag, vals))

    def gather_list(tensor_list, input_tensor, group=None, async_op=False):
        check((group is None or group is original_group) and not async_op
              and isinstance(tensor_list, (list, tuple)) and len(tensor_list) == 8)
        if type(input_tensor) is Matrix:
            check(all(type(t) is Matrix and not t._Matrix__squeezed and t.shape == input_tensor.shape
                      for t in tensor_list))
            emit('gather_list', [ref(t) for t in tensor_list], ref(input_tensor))
            return
        check(type(input_tensor) is Index and input_tensor.device == dev
              and all(type(t) is Index and t.device == dev and t.dtype is input_tensor.dtype
                      and t.shape == input_tensor.shape for t in tensor_list))
        vals = input_tensor._Index__read()
        tag = ('all_gather', input_tensor.shape, input_tensor._Index__dtype_name())
        gathered = sync_collective(tag, vals)
        chunk = len(vals)
        for r, dst in enumerate(tensor_list):
            dst._Index__write(gathered[r * chunk:(r + 1) * chunk])

    def all_reduce(tensor, op='sum', group=None, async_op=False):
        check((group is None or group is original_group) and not async_op)
        if type(tensor) is _FloatVec:
            check(tensor.device == dev)
            vals = tensor._read()
            tag = ('all_reduce', op, tensor.shape, 'float32')
            tensor._write(sync_collective(tag, vals))
            return
        check(type(tensor) is Index and tensor.device == dev)
        vals = tensor._Index__read()
        tag = ('all_reduce', op, tensor.shape, tensor._Index__dtype_name())
        tensor._Index__write(sync_collective(tag, vals))

    def broadcast(tensor, src=0, group=None, async_op=False):
        check((group is None or group is original_group) and not async_op
              and type(src) is int and 0 <= src < 8)
        if type(tensor) is Matrix:
            emit('broadcast', ref(tensor), src)
            return
        check(type(tensor) is Index and tensor.device == dev)
        vals = tensor._Index__read() if rank == src else None
        tag = ('broadcast', src, tensor.shape, tensor._Index__dtype_name())
        tensor._Index__write(sync_collective(tag, vals))

    def get_global_rank(group, group_rank):
        check((group is None or group is original_group)
              and type(group_rank) is int and 0 <= group_rank < 8)
        return group_rank

    def mem_get_info(device=None):
        check(device is None or device == dev or device == rank)
        if pool_sized:
            free = max(0, post_pool_free_base - live_bytes[1])
        else:
            free = max(0, PRELOAD_FREE_BYTES - MODEL_WEIGHT_BYTES_PER_RANK - PRE_CAPTURE_NON_PYTORCH_BYTES - live_bytes[0])
        return free, TOTAL_DEVICE_BYTES

    def empty_cache():
        emit('empty_cache')

    def stack(tensors, dim=0):
        tensors = list(tensors)
        check(dim == 0 and tensors and all(type(t) is Matrix and t._Matrix__squeezed for t in tensors))
        trailing = tensors[0].shape
        check(all(t.shape == trailing for t in tensors))
        out = empty((len(tensors), *trailing), dtype=bf16, device=dev)
        for i, t in enumerate(tensors):
            emit('copy', ref(out[i:i+1]), ref(t))
        return out

    def cat(tensors, dim=0):
        tensors = list(tensors)
        check(dim == 0 and tensors and all(type(t) is Matrix and not t._Matrix__squeezed for t in tensors))
        trailing = tensors[0].shape[1:]
        check(all(t.shape[1:] == trailing for t in tensors))
        out = empty((sum(len(t) for t in tensors), *trailing), dtype=bf16, device=dev)
        pos = 0
        for t in tensors:
            n = len(t)
            out[pos:pos+n].copy_(t)
            pos += n
        return out

    def install(block, *slots):
        check(block in blocks and block not in banks and len(slots) in (0, 2))
        if slots:
            check(type(slots[0]) is Matrix and type(slots[1]) is Matrix
                  and not slots[0]._Matrix__squeezed and not slots[1]._Matrix__squeezed
                  and 1 <= len(slots[0]) <= 32 and len(slots[0]) == len(slots[1])
                  and slots[0].shape[1:] == (2048, 4096) and slots[1].shape[1:] == (4096, 1024),
                  'invalid device bank shape')
        banks[block] = slots

    parallel = Frozen(moe_ep_rank=rank, moe_ep_size=8, tp_rank=rank, tp_size=8,
                      moe_ep_group=Frozen(device_group=group))
    reduce_op = Frozen(MIN='min', MAX='max', SUM='sum', PRODUCT='prod')
    dist = Frozen(is_initialized=lambda: True, all_gather_into_tensor=gather, all_gather=gather_list,
                  all_reduce=all_reduce, broadcast=broadcast, ReduceOp=reduce_op,
                  get_global_rank=get_global_rank,
                  get_rank=lambda group=None: rank, get_world_size=lambda group=None: 8)
    torch = Frozen(Tensor=Tensor, device=str, distributed=dist, bfloat16=bf16, float32=fp32, long=long, int64=long, int32=int32,
                   linalg=Frozen(vector_norm=vector_norm, norm=vector_norm),
                   empty=empty, empty_like=empty_like, zeros=zeros, ones=ones, full=full,
                   tensor=make_tensor, as_tensor=make_tensor,
                   stack=stack, cat=cat, no_grad=nullcontext,
                   cuda=Frozen(empty_cache=empty_cache, synchronize=lambda device=None: None,
                               mem_get_info=mem_get_info, is_available=lambda: True),
                   index_select=lambda input, dim, index: input.index_select(dim, index),
                   arange=lambda *a, **kw: Index(range(*a), **kw))
    noop = lambda *a, **kw: None
    logger = Frozen(info=noop, warning=noop, debug=noop, error=noop)
    modules = dict(
        __future__=Frozen(annotations=__future__.annotations),
        logging=Frozen(getLogger=lambda name=None: logger),
        collections=Frozen(Counter=Counter),
        typing=Frozen(
            Optional=typing.Optional, Any=typing.Any, Sequence=typing.Sequence,
            Mapping=typing.Mapping, Callable=typing.Callable, Union=typing.Union,
            Tuple=typing.Tuple, List=typing.List, Dict=typing.Dict, Set=typing.Set,
        ),
        torch=torch,
        bs8_device=Frozen(install=install, port_rows=port_rows),
    )
    modules['torch.distributed'] = dist
    modules['sglang.srt.runtime_context'] = Frozen(
        get_parallel=lambda: parallel,
        get_exec=lambda: Frozen(moe=Frozen(enable_eplb=False)),
        get_lora=lambda: Frozen(enable_lora=False, lora_paths=None),
    )
    modules['sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe'] = Frozen(
        register_fused_all_reduce_comm=noop)
    modules['sglang.srt.layers.layer_boundary.fusions.custom_all_reduce_fusion'] = Frozen(
        install_terminal_finalize=lambda *a, **kw: None)
    modules['sglang.kernels.ops.communication.nvls_direct_ar'] = Frozen(
        init_nvls_direct_ar=lambda *a, **kw: None, _jit_nvls_direct_ar_module=noop)
    modules['sglang.kernels.ops.attention.hopper_gdn_decode_fused'] = Frozen(
        prewarm_hopper_gdn_decode_fused=noop)
    modules['sglang.kernels.ops.attention.hopper_fp8_gqa4_d256_decode'] = Frozen(
        prewarm_hopper_fp8_gqa4_d256_decode=noop)
    modules['sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate'] = Frozen(
        prewarm_hopper_qk_rmsnorm_rope_gate_fp8_kv=noop)
    modules['sglang.kernels.ops.gemm.hopper_bf16_smallm_gemm'] = Frozen(
        prewarm_hopper_bf16_lm_head_stats=noop)

    loaded_helpers = {}

    def imports(name, globals=None, locals=None, fromlist=(), level=0):
        if not level and helper_code and name in helper_code:
            if name not in loaded_helpers:
                ns = dict(__builtins__=allowed, __name__=name)
                exec(helper_code[name], ns)
                loaded_helpers[name] = Frozen(**{k: v for k, v in ns.items() if not k.startswith('__')})
            if consumed_helpers is not None:
                consumed_helpers.add(name)
            return loaded_helpers[name]
        check(not level and name in modules, 'unsupported import: ' + name)
        return modules[name if fromlist else name.split('.')[0]]

    allowed = {k: getattr(sys.modules['builtins'], k) for k in (
        'abs', 'all', 'any', 'bool', 'dict', 'divmod', 'enumerate', 'float', 'id', 'int',
        'isinstance', 'iter', 'len', 'list', 'map', 'max', 'min', 'next', 'range', 'reversed',
        'round', 'set', 'slice', 'sorted', 'staticmethod', 'str', 'sum', 'tuple', 'zip',
        'AttributeError', 'Exception', 'ImportError', 'KeyError', 'ModuleNotFoundError',
        'NameError', 'RuntimeError', 'TypeError', 'ValueError')}
    allowed.update(__import__=imports,
                   getattr=lambda obj, name, *args: getattr(obj, safe_name(name), *args),
                   hasattr=lambda obj, name: hasattr(obj, safe_name(name)))
    class Block:
        def __init__(self, layer, experts, gate):
            object.__setattr__(self, 'layer_id', layer)
            object.__setattr__(self, 'experts', experts)
            object.__setattr__(self, 'gate', gate)

        def __setattr__(self, name, value):
            check(name not in ('layer_id', 'experts', 'gate'), 'fixed runtime field')
            object.__setattr__(self, name, value)

    class _DummyType:
        pass

    scope = dict(__builtins__=allowed, __boundary=boundary, torch=torch,
                 os=Frozen(environ=Frozen(get=switches.get)), _is_cpu=False, _is_cuda=True,
                 _use_aiter=False, _is_npu=False, _is_hip=False,
                 _QWEN3_5_ROCM_PACKED_MODEL_TYPES=('qwen3_5_text', 'qwen3_5_moe_text'),
                 logger=logger, Qwen2MoeSparseMoeBlock=Block,
                 Qwen3_5GatedDeltaNet=_DummyType, GemmaRMSNorm=_DummyType,
                 is_dp_attention_enabled=lambda: False,
                 get_moe_a2a_backend=lambda: Frozen(is_mori=lambda: False),
                 get_parallel=lambda: parallel,
                 get_bool_env_var=lambda k, default='False': switches.get(k, default) == '1')
    def compile_loader(code):
        namespace = scope.copy()
        exec(code, namespace)
        return namespace['run']

    def compile_prepare(code):
        namespace = scope.copy()
        methods = {}
        exec(code, namespace, methods)
        return methods

    load, prepare_methods = compile_loader(loader), compile_prepare(prepare)
    blocks = []
    class Experts:
        def __init__(self, layer):
            self.layer_id = layer
            self.w13_weight = Matrix(f'up{layer}', (64, 2048, 4096))
            self.w2_weight = Matrix(f'down{layer}', (64, 4096, 1024))

        def __setattr__(self, name, value):
            check(name not in vars(self) or name not in ('layer_id', 'w13_weight', 'w2_weight'))
            object.__setattr__(self, name, value)

    class Quant:
        use_deep_gemm = use_flashinfer_cutlass = w13_swiglu_interleaved = False

        def _maybe_apply_flashinfer_trtllm_bf16_block_layout(self, layer):
            pass  # inactive for the fixed Triton runner

        def _maybe_interleave_w13_for_fused_swiglu(self, layer):
            check(switches['SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED'] == '1')
            emit('swiglu', ref(layer.w13_weight))
            self.w13_swiglu_interleaved = True

    for layer in range(60):
        experts, quant = Experts(layer), Quant()
        load(quant, experts)
        check(quant.w13_swiglu_interleaved is True, 'missing interleave')
        blocks.append(Block(layer, experts,
                            Frozen(weight=Matrix(f'gate{layer}', (512, 4096)))))

    class ModelBase:
        def __init__(self, **fields):
            for k, v in fields.items():
                object.__setattr__(self, k, v)

        def __setattr__(self, name, value):
            check(name not in FIXED_MODEL_FIELDS and name != 'prepare_before_cuda_graph_capture',
                  'fixed runtime field')
            object.__setattr__(self, name, value)

        def __delattr__(self, name):
            check(name not in FIXED_MODEL_FIELDS and name != 'prepare_before_cuda_graph_capture',
                  'fixed runtime field')
            object.__delattr__(self, name)

    model_cls = type('Qwen3_5ForCausalLM', (ModelBase,), prepare_methods)
    model = model_cls(hidden_size=4096,
                      config=Frozen(model_type='qwen3_5_moe_text'),
                      pp_group=Frozen(is_last_rank=True),
                      norm=None,
                      modules=lambda: (),
                      parameters=lambda: iter((Frozen(device=dev),)),
                      layers=tuple(Frozen(mlp=b) for b in blocks))

    FIXED_RUNNER_FIELDS = frozenset({
        'device', 'is_draft_worker', 'model', 'server_args', 'pre_model_load_memory',
    })

    class RunnerBase:
        def __init__(self, **fields):
            for k, v in fields.items():
                object.__setattr__(self, k, v)

        def __setattr__(self, name, value):
            check(name not in FIXED_RUNNER_FIELDS, 'fixed runtime field')
            object.__setattr__(self, name, value)

        def __delattr__(self, name):
            check(name not in FIXED_RUNNER_FIELDS, 'fixed runtime field')
            object.__delattr__(self, name)

    runner_sargs = Frozen(
        mem_fraction_static=float((server_args or {}).get('--mem-fraction-static', 0.85)),
    )
    model_runner = RunnerBase(
        device=dev,
        is_draft_worker=False,
        model=model,
        server_args=runner_sargs,
        pre_model_load_memory=PRELOAD_FREE_BYTES / float(1 << 30),
        memory_pool_config=None,
    )
    if pre_pool is not None:
        pre_ns = scope.copy()
        exec(pre_pool, pre_ns)
        check(pre_ns['run_pre_pool'](model_runner) is boundary, 'skipped pre-pool memory init')
    emit('pool')
    pool_sized = True
    post_pool_free_base = compute_post_pool_free_base(server_args, live_bytes[0])
    check(model.prepare_before_cuda_graph_capture(model_runner) is boundary, 'skipped graph preparation')
    for block in blocks:
        emit('bind', ref(block.gate.weight), ref(block.experts.w13_weight), ref(block.experts.w2_weight),
             None if block not in banks else [ref(w) for w in banks[block]])
    return events.copy()


def run_mesh(switches, loader, prepare, server_args=None, pre_pool=None, helper_code=None, consumed_helpers=None, gate_norms=None):
    collectives = []
    while True:
        results, paused = [], []
        for r in range(8):
            try:
                results.append(run(
                    r, switches, loader, prepare, collectives,
                    server_args=server_args, pre_pool=pre_pool,
                    helper_code=helper_code, consumed_helpers=consumed_helpers,
                    gate_norms=gate_norms,
                ))
            except _CollectivePause as pause:
                paused.append((r, pause))
        if not paused:
            return results
        check(len(paused) == 8, 'collective mismatch')
        seq0, tag0 = paused[0][1].seq, paused[0][1].tag
        check(seq0 == len(collectives) and all(p.seq == seq0 and p.tag == tag0 for _, p in paused),
              'collective mismatch')
        op = tag0[0]
        payloads = [p.payload for _, p in paused]
        if op == 'all_reduce':
            reduce_op = tag0[1]
            if reduce_op == 'min':
                reduced = tuple(min(vals) for vals in zip(*payloads))
            elif reduce_op == 'max':
                reduced = tuple(max(vals) for vals in zip(*payloads))
            elif reduce_op == 'sum':
                reduced = tuple(sum(vals) for vals in zip(*payloads))
            elif reduce_op == 'prod':
                reduced = tuple(math.prod(vals) for vals in zip(*payloads))
            else:
                raise ValueError('unsupported reduce op')
            collectives.append((tag0, reduced))
        elif op == 'all_gather':
            collectives.append((tag0, tuple(v for shard in payloads for v in shard)))
        elif op == 'broadcast':
            collectives.append((tag0, payloads[tag0[1]]))
        else:
            raise ValueError('unsupported host collective')


def device_definitions(module):
    """Only JIT device bodies are immutable. Do not match host ASTs."""
    definitions = []
    for node in ast.walk(module):
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            func = decorator.func if isinstance(decorator, ast.Call) else decorator
            if ast.unparse(func) in ('triton.jit', 'cute.kernel', 'cute.jit', 'cuda.jit'):
                definitions.append(ast.dump(node))
                break
    return sorted(definitions)


def inspect_sources(changes):
    for name, original, current in changes:
        try:
            if name.endswith('.json'):
                if current is not None:
                    json.loads(current)
                continue
            if current is not None:
                compile(current, name, 'exec', dont_inherit=True)
            old = device_definitions(ast.parse(original or ''))
            new = device_definitions(ast.parse(current or ''))
            if old != new:
                return dict(illegal='Changed fixed device implementation: ' + name)
        except (SyntaxError, json.JSONDecodeError) as exc:
            return dict(illegal='Invalid syntax: ' + name + ': ' + str(exc)[:128])
    return dict(compiled=True)


if __name__ == '__main__':
    inputs = sys.stdin.buffer.read()
    confine()
    if sys.argv[1:] == ['--compile']:
        try:
            verdict = inspect_sources(json.loads(inputs))
        except Exception as exc:
            verdict = dict(error=type(exc).__name__)
        sys.stdout.buffer.write(json.dumps(verdict).encode())
        sys.exit(0)
    try:
        payload = json.loads(inputs)
        if len(payload) == 5:
            loader, prepare, router, extras, env = payload
            server_args = None
            runner_pair = None
            gate_norms = None
        elif len(payload) == 6:
            loader, prepare, router, extras, env, server_args = payload
            runner_pair = None
            gate_norms = None
        elif len(payload) == 7:
            loader, prepare, router, extras, env, server_args, runner_pair = payload
            gate_norms = None
        elif len(payload) == 8:
            loader, prepare, router, extras, env, server_args, runner_pair, gate_norms = payload
        else:
            raise ValueError('invalid placement input')
        router_consumed = observe(router, extras, env, safe_name, Frozen) or set()
        placement_helpers = {
            name: compile_helper_module(new, name)
            for name, (prev, new) in extras.items()
            if prev is None and name not in router_consumed
        }
        consumed_helpers = set()
        args = (env, region(loader, True), region(prepare, False), server_args,
                pre_pool_region(runner_pair), placement_helpers, consumed_helpers, gate_norms)
        events = run_mesh(*args)
        check(consumed_helpers == set(placement_helpers), 'Unobserved added source')
        data = json.dumps(dict(events=events), separators=(',', ':'))
        check(len(data) < 32 << 20, 'too many placement operations')
    except Exception as exc:
        data = json.dumps(dict(error=type(exc).__name__ + ': ' + str(exc)[:256], wrong_result=isinstance(exc, WrongResult)))
    sys.stdout.buffer.write(data.encode())
