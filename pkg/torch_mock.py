"""torch_mock: Transparent PyTorch / CUDA / NCCL / PCIe / Disk primitive mock layer.

Lets real runnable PyTorch GPU programs execute unchanged in two modes:
  1. Real GPU / CPU mode (standard PyTorch + torch.distributed)
  2. Mocked Emulation mode (routed transparently into emu_cpp / emu.py + calibrated
     H100/H800 hardware profiles + PyTorch CUDACachingAllocator + BufferHazardError).

Intercepted primitives:
  - Tensor allocation & lifetime: torch.empty / zeros / ones / randn / full / *_like -> emu.alloc / emu.free
  - Memory stats & cache: torch.cuda.memory_allocated / max_memory_allocated / memory_reserved /
    max_memory_reserved / empty_cache / reset_peak_memory_stats / OutOfMemoryError
  - Compute kernels: torch.matmul / @ / torch.mm / torch.bmm / F.linear /
    F.scaled_dot_product_attention / F.silu / F.gelu / F.rms_norm / F.layer_norm /
    elementwise ops / MockTensor.backward()
  - Streams, Events & CUDA Graphs: torch.cuda.Stream, torch.cuda.stream, torch.cuda.Event,
    torch.cuda.synchronize, torch.cuda.CUDAGraph, torch.cuda.graph
  - PCIe DMA: tensor.to("cuda"/"cpu", non_blocking=...), tensor.copy_(src, non_blocking=...), pin_memory()
  - Disk / SSD IO: os.pread / os.pwrite on registered checkpoint fds + background_worker()
  - NCCL Distributed: dist.get_rank / get_world_size / new_group / barrier / all_reduce /
    all_gather_into_tensor / reduce_scatter_tensor / all_to_all_single /
    isend / irecv / P2POp / batch_isend_irecv
"""
from __future__ import annotations

import contextlib
import math
import mmap
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as _dist
import torch.nn.functional as _F

import gpu
import net

# Calibrated H200 SXM roofline constants (fitted directly on gpu_unit/raw/calib_m1.json)
HBM_GEMM_BW_B_PER_US = 4.0e6     # 4.0 TB/s achieved HBM3e weight-read bandwidth on H200 (calib_m1.json)
HBM_GEMV_BW_B_PER_US = 4.0e6     # 4.0 TB/s achieved HBM3e decode weight-read bandwidth on H200
HBM_ELEM_BW_B_PER_US = 1.98e6    # 1.98 TB/s achieved elementwise R+W bandwidth (calib silu8M=18.4us, silu32M=69.3us)
HBM_BW_B_PER_US = HBM_ELEM_BW_B_PER_US
BF16_FLOPS_PER_US = 900e6        # 900 TFLOPS achieved cuBLAS BF16 Tensor Core throughput (calib gemm4096/8192/4096x8k)
FP32_FLOPS_PER_US = 67e6         # 67 TFLOPS achieved FP32/TF32 throughput
SDPA_FLOPS_PER_US = 594.5e6      # 594.5 TFLOPS achieved PyTorch SDPA throughput (calib sdpa2048=79.9us, sdpa4096=253.3us)
SDPA_FIXED_US = 22.1             # calibrated SDPA fixed kernel setup overhead (us)
EAGER_HOST_US = 8.0              # calibrated PyTorch CUDA eager launch host overhead (us)
GRAPH_REPLAY_HOST_US = 0.25      # CUDA graph replay per-kernel amortized host overhead (us)
GRAPH_CAPTURE_US = 8500.0        # CUDA graph capture host stall (us)
BASE_KERNEL_FLOOR_US = 1.5       # minimum GPU kernel launch/epilogue floor (us)

_DTYPE_BYTES = {
    torch.float64: 8,
    torch.float32: 4,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.int64: 8,
    torch.int32: 4,
    torch.int16: 2,
    torch.int8: 1,
    torch.uint8: 1,
    torch.bool: 1,
}
if hasattr(torch, "float8_e4m3fn"):
    _DTYPE_BYTES[torch.float8_e4m3fn] = 1
if hasattr(torch, "float8_e5m2"):
    _DTYPE_BYTES[torch.float8_e5m2] = 1


def _elem_size(dtype) -> int:
    if dtype is None:
        return 4
    return _DTYPE_BYTES.get(dtype, 4)


def _prod(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _is_cuda_device(dev) -> bool:
    if dev is None:
        return False
    if isinstance(dev, torch.device):
        return dev.type == "cuda"
    if isinstance(dev, int):
        return True
    return str(dev).startswith("cuda")


# Active mock state (global patch ref + per-thread rank state)
_ACTIVE_EMU = None
_ACTIVE_CFG = {}
_MOCK_TLS = threading.local()
_ORIG = {}
_PATCH_LOCK = threading.Lock()
_MOCK_FDS = {}
_NEXT_MOCK_FD = 900000


def is_mock_active() -> bool:
    return _ACTIVE_EMU is not None and getattr(_ACTIVE_EMU._tls, "rank", None) is not None


def _get_tls():
    st = getattr(_MOCK_TLS, "state", None)
    if st is None:
        st = {
            "in_graph_capture": False,
            "captured_ops": None,
            "graph_pool": None,
            "in_graph_replay": False,
            "skip_graph_buf_check": False,
            "tape": [],
        }
        _MOCK_TLS.state = st
    return st


def _host_overhead(default_us=EAGER_HOST_US) -> float:
    st = _get_tls()
    if st["in_graph_replay"]:
        return GRAPH_REPLAY_HOST_US
    return float(default_us)


def _buf_use_safe(emu, handle, mode):
    if handle is None:
        return
    if _get_tls().get("skip_graph_buf_check", False):
        return
    emu.buf_use(handle, mode)


def _record_or_run(fn):
    st = _get_tls()
    if st["in_graph_capture"] and st["captured_ops"] is not None:
        st["captured_ops"].append(fn)
        return
    fn()


def _gemm_us(m: int, k: int, n: int, elem_bytes: int = 2) -> tuple[float, int]:
    """Calibrated H200 cuBLAS GEMM duration (us) and CTA grid hint (fitted on calib_m1.json)."""
    if m <= 0 or k <= 0 or n <= 0:
        return 0.0, 128
    flops = 2.0 * float(m) * float(k) * float(n)
    rw_bytes = float(m * k + k * n + m * n) * float(elem_bytes)
    tflops = BF16_FLOPS_PER_US if elem_bytes <= 2 else FP32_FLOPS_PER_US
    t_compute = flops / tflops
    bw = HBM_GEMV_BW_B_PER_US if m <= 8 else HBM_GEMM_BW_B_PER_US
    t_mem = rw_bytes / bw
    us = max(t_compute, t_mem) + BASE_KERNEL_FLOOR_US
    # Short GEMMs on H100/H200 use cuBLAS Stream-K persistent 132-CTA grid
    ctas = 132 if (us < 35.0 and m * n <= 1024 * 4096) else 128
    return us, ctas


def _sdpa_fwd_us(b: int, h: int, h_kv: int, sq: int, skv: int, d: int, elem_bytes: int = 2, is_causal: bool = True) -> float:
    """Calibrated PyTorch SDPA forward timing (fitted on calib_m1 sdpa2048/sdpa4096 + HBM KV decode roofline)."""
    if b <= 0 or h <= 0 or sq <= 0 or skv <= 0 or d <= 0:
        return 0.0
    if sq <= 4:
        # Decode / speculative verify: cuDNN 9 native GQA KV scan at HBM bandwidth + 14 us dispatch/setup floor
        kv_bytes = 2.0 * float(b) * float(h_kv) * float(skv) * float(d) * float(elem_bytes)
        q_flops = 4.0 * float(b) * float(h) * float(sq) * float(skv) * float(d)
        return max(kv_bytes / HBM_GEMV_BW_B_PER_US, q_flops / SDPA_FLOPS_PER_US) + 14.0
    # Prefill / training: calibrated causal/full SDPA FLOPs + fixed kernel overhead
    eff_pairs = (float(sq) * float(2 * skv - sq + 1) * 0.5) if is_causal else (float(sq) * float(skv))
    flops = 4.0 * float(b) * float(h) * eff_pairs * float(d)
    t_comp = flops / SDPA_FLOPS_PER_US
    kv_bytes = 2.0 * float(b) * (float(h) * float(sq) + float(h_kv) * float(skv)) * float(d) * float(elem_bytes)
    t_mem = kv_bytes / HBM_GEMM_BW_B_PER_US
    return max(t_comp, t_mem) + SDPA_FIXED_US


def _sdpa_bwd_us(b: int, h: int, sq: int, skv: int, d: int) -> float:
    if b <= 0 or h <= 0 or sq <= 0 or skv <= 0:
        return 0.0
    fwd = _sdpa_fwd_us(b, h, h, sq, skv, d, is_causal=True)
    # FlashAttention backward does ~2.5x FLOPs of forward
    return max(SDPA_FIXED_US, 2.5 * (fwd - SDPA_FIXED_US) + SDPA_FIXED_US)


def _elem_us(rw_bytes: float) -> float:
    if rw_bytes <= 0:
        return 0.0
    return float(rw_bytes) / HBM_ELEM_BW_B_PER_US + BASE_KERNEL_FLOOR_US


class MockTensor:
    """Lightweight CUDA/Host tensor stand-in carrying exact shape, dtype, nbytes, and emu BufferHandle.

    Has zero reference cycles so CPython refcounting releases GPU memory deterministically on `del` / scope exit.
    """

    __slots__ = (
        "shape", "dtype", "device", "requires_grad", "pinned",
        "_handle", "_emu", "_owner_rank", "_is_view", "_base", "_nbytes", "_name",
    )

    def __init__(self, shape, dtype=torch.bfloat16, device="cuda", requires_grad=False,
                 pinned=False, handle=None, is_view=False, base=None, name="tensor"):
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.requires_grad = bool(requires_grad)
        self.pinned = bool(pinned)
        self._nbytes = _prod(self.shape) * _elem_size(dtype)
        self._name = name
        self._is_view = bool(is_view)
        self._base = base
        self._emu = _ACTIVE_EMU
        self._owner_rank = getattr(_ACTIVE_EMU._tls, "rank", None) if _ACTIVE_EMU is not None else None
        if handle is not None:
            self._handle = handle
        elif self.device.type == "cuda" and not is_view and self._emu is not None and self._owner_rank is not None:
            self._handle = self._emu.alloc(self._nbytes, name)
            st = _get_tls()
            if st["in_graph_capture"] and st["graph_pool"] is not None:
                st["graph_pool"].append(self)
        else:
            self._handle = None

    def numel(self) -> int:
        return _prod(self.shape)

    def element_size(self) -> int:
        return _elem_size(self.dtype)

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def dim(self) -> int:
        return len(self.shape)

    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    def free_(self):
        h = self._handle
        if h is not None and not self._is_view and self._emu is not None:
            self._handle = None
            cur_rk = getattr(self._emu._tls, "rank", None)
            if cur_rk is self._owner_rank and not getattr(h, "freed", False):
                self._emu.free(h)

    def __del__(self):
        try:
            self.free_()
        except Exception:
            pass

    def _view_with_shape(self, new_shape) -> "MockTensor":
        root = self._base if self._base is not None else self
        return MockTensor(new_shape, self.dtype, self.device, self.requires_grad,
                          pinned=self.pinned, handle=self._handle, is_view=True, base=root, name=self._name)

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        shape = list(shape)
        if -1 in shape:
            idx = shape.index(-1)
            known = _prod(s for s in shape if s != -1)
            shape[idx] = self.numel() // max(1, known)
        return self._view_with_shape(tuple(shape))

    reshape = view

    def transpose(self, d0: int, d1: int):
        sh = list(self.shape)
        sh[d0], sh[d1] = sh[d1], sh[d0]
        return self._view_with_shape(tuple(sh))

    @property
    def T(self):
        return self._view_with_shape(tuple(reversed(self.shape)))

    def contiguous(self):
        return self

    def detach(self):
        root = self._base if self._base is not None else self
        return MockTensor(self.shape, self.dtype, self.device, False,
                          pinned=self.pinned, handle=self._handle, is_view=True, base=root, name=self._name)

    def requires_grad_(self, mode: bool = True):
        self.requires_grad = bool(mode)
        return self

    def pin_memory(self):
        if self.device.type == "cuda":
            return self
        return MockTensor(self.shape, self.dtype, "cpu", False, pinned=True, is_view=True, name=self._name)

    def __getitem__(self, item):
        # Compute sliced shape cleanly for 1D/2D/3D slicing
        if not isinstance(item, tuple):
            item = (item,)
        new_sh = []
        dim = 0
        for it in item:
            if it is Ellipsis:
                rem = len(self.shape) - (len(item) - 1)
                new_sh.extend(self.shape[dim : dim + rem])
                dim += rem
            elif isinstance(it, slice):
                start, stop, step = it.indices(self.shape[dim])
                new_sh.append(max(0, (stop - start + (step - 1 if step > 0 else step + 1)) // step))
                dim += 1
            elif isinstance(it, int):
                dim += 1
            else:
                new_sh.append(self.shape[dim])
                dim += 1
        new_sh.extend(self.shape[dim:])
        return self._view_with_shape(tuple(new_sh))

    def to(self, device=None, dtype=None, non_blocking: bool = False):
        if isinstance(device, torch.dtype):
            dtype, device = device, None
        tgt_dev = self.device if device is None else (device if isinstance(device, torch.device) else torch.device(device))
        tgt_dt = self.dtype if dtype is None else dtype
        if tgt_dev.type == self.device.type and tgt_dt == self.dtype:
            return self
        out = MockTensor(self.shape, tgt_dt, tgt_dev, self.requires_grad,
                         pinned=(tgt_dev.type == "cpu"), name=self._name)
        out.copy_(self, non_blocking=non_blocking)
        return out

    def cpu(self):
        return self.to("cpu")

    def cuda(self, device=None, non_blocking: bool = False):
        return self.to("cuda", non_blocking=non_blocking)

    def copy_(self, src, non_blocking: bool = False):
        emu = _ACTIVE_EMU
        if emu is None:
            return self
        src_is_cuda = isinstance(src, MockTensor) and src.device.type == "cuda"
        dst_is_cuda = self.device.type == "cuda"
        nb = self.nbytes

        def _do():
            if not src_is_cuda and dst_is_cuda:
                emu.h2d(nb)
                if self._handle is not None:
                    emu.buf_use(self._handle, "write")
            elif src_is_cuda and not dst_is_cuda:
                emu.d2h(nb)
                if isinstance(src, MockTensor) and src._handle is not None:
                    emu.buf_use(src._handle, "read")
            elif src_is_cuda and dst_is_cuda:
                emu.kernel("d2d_copy", _elem_us(2.0 * nb), {"bytes": nb}, host_us=_host_overhead(4.0), grid="fine")
                if isinstance(src, MockTensor) and src._handle is not None:
                    emu.buf_use(src._handle, "read")
                if self._handle is not None:
                    emu.buf_use(self._handle, "write")
            if not non_blocking:
                emu.cuda.synchronize()

        _record_or_run(_do)
        return self

    def zero_(self):
        if self.device.type == "cuda" and _ACTIVE_EMU is not None:
            nb = self.nbytes
            h = self._handle
            def _do():
                _ACTIVE_EMU.kernel("zero_", _elem_us(nb), {"bytes": nb}, host_us=_host_overhead(3.0), grid="fine")
                if h is not None:
                    _ACTIVE_EMU.buf_use(h, "write")
            _record_or_run(_do)
        return self

    def fill_(self, val):
        return self.zero_()

    def add_(self, other, alpha=1.0):
        return _run_elem("add_", self, other, inplace=True)

    def mul_(self, other):
        return _run_elem("mul_", self, other, inplace=True)

    def __add__(self, other):
        return _run_elem("add", self, other, inplace=False)

    def __radd__(self, other):
        return _run_elem("add", self, other, inplace=False)

    def __sub__(self, other):
        return _run_elem("sub", self, other, inplace=False)

    def __mul__(self, other):
        return _run_elem("mul", self, other, inplace=False)

    def __rmul__(self, other):
        return _run_elem("mul", self, other, inplace=False)

    def __matmul__(self, other):
        return _mock_matmul(self, other)

    def sum(self, dim=None, keepdim=False):
        out_sh = () if dim is None else tuple(s for i, s in enumerate(self.shape) if i != (dim % self.ndim))
        out = MockTensor(out_sh, self.dtype, self.device, self.requires_grad, name="sum")
        if self.device.type == "cuda" and _ACTIVE_EMU is not None:
            nb = self.nbytes
            h_in = self._handle
            def _do():
                _ACTIVE_EMU.kernel("reduce_sum", _elem_us(nb), {"bytes": nb}, host_us=_host_overhead(4.0), grid="fine")
                if h_in is not None:
                    _ACTIVE_EMU.buf_use(h_in, "read")
            _record_or_run(_do)
        return out

    def mean(self, dim=None, keepdim=False):
        return self.sum(dim=dim, keepdim=keepdim)

    def item(self) -> float:
        if self.device.type == "cuda" and _ACTIVE_EMU is not None:
            _ACTIVE_EMU.cuda.synchronize()
        return 0.0

    def backward(self):
        """Replay recorded forward autograd ops in reverse order with calibrated backward GPU timings."""
        emu = _ACTIVE_EMU
        if emu is None:
            return
        st = _get_tls()
        tape = st["tape"]
        st["tape"] = []
        grad_allocs = {}
        for entry in reversed(tape):
            kind = entry[0]
            if kind == "matmul":
                _, m, k, n, eb = entry[:5]
                w_ref = entry[6] if len(entry) > 6 else None
                if w_ref is not None and w_ref.requires_grad and id(w_ref) not in grad_allocs:
                    grad_allocs[id(w_ref)] = MockTensor(w_ref.shape, w_ref.dtype, w_ref.device, False, name="grad")
                us_dx, c1 = _gemm_us(m, n, k, eb)
                us_dw, c2 = _gemm_us(k, m, n, eb)
                emu.kernel("gemm_bwd_dx", us_dx, {"m": m, "k": n, "n": k}, host_us=_host_overhead(), grid="static", ctas=c1)
                emu.kernel("gemm_bwd_dw", us_dw, {"m": k, "k": m, "n": n}, host_us=_host_overhead(), grid="static", ctas=c2)
                if w_ref is not None and w_ref.requires_grad:
                    # Parameter gradient accumulation (grad += dW) reads & writes weight-sized tensor
                    emu.kernel("grad_accum", _elem_us(2.0 * w_ref.nbytes), {"bytes": w_ref.nbytes}, host_us=_host_overhead(3.0), grid="fine")
            elif kind == "sdpa":
                _, b, h, sq, skv, d = entry[:6]
                us = _sdpa_bwd_us(b, h, sq, skv, d)
                emu.kernel("sdpa_bwd", us, {"b": b, "sq": sq, "skv": skv}, host_us=_host_overhead(), grid="dynamic")
            elif kind == "elem":
                _, name, rw_bytes = entry[:3]
                # Backward elementwise (silu_bwd / mul_bwd) reads saved inputs + grad_out and writes grad_in(s)
                bwd_rw = rw_bytes * (1.7 if name == "mul" else 1.5)
                emu.kernel(f"{name}_bwd", _elem_us(bwd_rw), {"bytes": int(bwd_rw)}, host_us=_host_overhead(4.0), grid="fine")
        del tape, grad_allocs

    def __repr__(self):
        return f"MockTensor(shape={self.shape}, dtype={self.dtype}, device={self.device})"


def _run_elem(name: str, a: MockTensor, other, inplace: bool = False) -> MockTensor:
    emu = _ACTIVE_EMU
    req_grad = torch.is_grad_enabled() and (a.requires_grad or (isinstance(other, MockTensor) and other.requires_grad))
    out = a if inplace else MockTensor(a.shape, a.dtype, a.device, req_grad, name=name)
    if a.device.type == "cuda" and emu is not None:
        rw = (2.0 if not isinstance(other, MockTensor) else 3.0) * a.nbytes
        ha = a._handle
        hb = other._handle if isinstance(other, MockTensor) else None
        ho = out._handle

        def _do():
            emu.kernel(name, _elem_us(rw), {"bytes": int(a.nbytes)}, host_us=_host_overhead(4.0), grid="fine")
            _buf_use_safe(emu, ha, "read")
            _buf_use_safe(emu, hb, "read")
            _buf_use_safe(emu, ho, "write")
            if req_grad and not inplace:
                _get_tls()["tape"].append(("elem", name, rw, a, out))

        _record_or_run(_do)
    return out


def _mock_matmul(a, b):
    if not isinstance(a, MockTensor) and not isinstance(b, MockTensor):
        return _ORIG["matmul"](a, b)
    if not isinstance(a, MockTensor) or not isinstance(b, MockTensor):
        raise TypeError(f"Mixed real and MockTensor in matmul: {type(a)} @ {type(b)}")
    # Resolve M, K, N and output shape for 2D / 3D batched matmul
    if a.ndim == 2 and b.ndim == 2:
        m, k = a.shape
        k2, n = b.shape
        assert k == k2, f"matmul shape mismatch: {a.shape} @ {b.shape}"
        out_sh = (m, n)
        batch = 1
    elif a.ndim >= 2 and b.ndim == 2:
        m = _prod(a.shape[:-1])
        k = a.shape[-1]
        k2, n = b.shape
        assert k == k2, f"matmul shape mismatch: {a.shape} @ {b.shape}"
        out_sh = a.shape[:-1] + (n,)
        batch = 1
    else:
        batch = _prod(a.shape[:-2])
        m, k = a.shape[-2], a.shape[-1]
        k2, n = b.shape[-2], b.shape[-1]
        assert k == k2, f"bmm shape mismatch: {a.shape} @ {b.shape}"
        out_sh = a.shape[:-2] + (m, n)
    req_grad = torch.is_grad_enabled() and (a.requires_grad or b.requires_grad)
    out = MockTensor(out_sh, a.dtype, a.device, req_grad, name="matmul")
    emu = _ACTIVE_EMU
    if a.device.type == "cuda" and emu is not None:
        eb = a.element_size()
        us, ctas = _gemm_us(batch * m, k, n, eb)
        ha, hb, ho = a._handle, b._handle, out._handle

        def _do():
            emu.kernel("gemm", us, {"m": batch * m, "k": k, "n": n}, host_us=_host_overhead(), grid="static", ctas=ctas)
            _buf_use_safe(emu, ha, "read")
            _buf_use_safe(emu, hb, "read")
            _buf_use_safe(emu, ho, "write")
            if req_grad:
                # Retain input activation `a` on autograd tape until backward() (matches PyTorch saved-tensor HBM!)
                _get_tls()["tape"].append(("matmul", batch * m, k, n, eb, a, b))

        _record_or_run(_do)
    return out


def _mock_linear(x, weight, bias=None):
    if not isinstance(x, MockTensor) and not isinstance(weight, MockTensor):
        return _ORIG["linear"](x, weight, bias)
    out = _mock_matmul(x, weight.T)
    if bias is not None:
        out = _run_elem("bias_add", out, bias, inplace=True)
    return out


def _mock_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    if not isinstance(q, MockTensor):
        return _ORIG["sdpa"](q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                             is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
    # Expected shape: (B, H, Sq, D) and (B, Hkv, Skv, D)
    b, h, sq, d = q.shape
    _, h_kv, skv, _ = k.shape
    req_grad = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
    out = MockTensor((b, h, sq, d), q.dtype, q.device, req_grad, name="sdpa")
    emu = _ACTIVE_EMU
    if q.device.type == "cuda" and emu is not None:
        us = _sdpa_fwd_us(b, h, h_kv, sq, skv, d, q.element_size(), is_causal=is_causal)
        hq, hk, hv, ho = q._handle, k._handle, v._handle, out._handle

        def _do():
            emu.kernel("sdpa_fwd", us, {"b": b, "h": h, "sq": sq, "skv": skv}, host_us=_host_overhead(), grid="dynamic")
            for hh in (hq, hk, hv):
                _buf_use_safe(emu, hh, "read")
            _buf_use_safe(emu, ho, "write")
            if req_grad:
                _get_tls()["tape"].append(("sdpa", b, h, sq, skv, d, q, k, v, out))

        _record_or_run(_do)
    return out


def _mock_silu(x, inplace=False):
    if not isinstance(x, MockTensor):
        return _ORIG["silu"](x, inplace=inplace)
    return _run_elem("silu", x, 0.0, inplace=inplace)


def _mock_gelu(x, approximate="none"):
    if not isinstance(x, MockTensor):
        return _ORIG["gelu"](x, approximate=approximate)
    return _run_elem("gelu", x, 0.0, inplace=False)


def _mock_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    if not isinstance(x, MockTensor):
        return _ORIG["layer_norm"](x, normalized_shape, weight=weight, bias=bias, eps=eps)
    return _run_elem("layer_norm", x, 0.0, inplace=False)


def _mock_rms_norm(x, normalized_shape, weight=None, eps=None):
    if not isinstance(x, MockTensor):
        return _ORIG["rms_norm"](x, normalized_shape, weight=weight, eps=eps)
    return _run_elem("rms_norm", x, 0.0, inplace=False)


# ------------------------------------------------------------------ Tensor constructors
def _make_ctor(orig_name):
    def _ctor(*args, **kwargs):
        dev = kwargs.get("device", None)
        if not _is_cuda_device(dev) and not kwargs.get("pin_memory", False):
            return _ORIG[orig_name](*args, **kwargs)
        if len(args) == 1 and isinstance(args[0], (tuple, list, torch.Size)):
            shape = tuple(args[0])
        elif orig_name == "full":
            shape = tuple(args[0]) if isinstance(args[0], (tuple, list, torch.Size)) else (int(args[0]),)
        else:
            shape = tuple(int(a) for a in args)
        dtype = kwargs.get("dtype", torch.float32)
        req_grad = kwargs.get("requires_grad", False)
        pinned = bool(kwargs.get("pin_memory", False))
        device_str = "cuda" if _is_cuda_device(dev) else "cpu"
        return MockTensor(shape, dtype=dtype, device=device_str, requires_grad=req_grad,
                          pinned=pinned, name=orig_name)
    return _ctor


def _make_like_ctor(orig_name):
    def _like(inp, **kwargs):
        if not isinstance(inp, MockTensor):
            return _ORIG[orig_name](inp, **kwargs)
        dev = kwargs.get("device", inp.device)
        dtype = kwargs.get("dtype", inp.dtype)
        req_grad = kwargs.get("requires_grad", False)
        return MockTensor(inp.shape, dtype=dtype, device=dev, requires_grad=req_grad, name=orig_name)
    return _like


# ------------------------------------------------------------------ CUDA Stream / Event / Graph
class MockStream:
    def __init__(self, device=None, priority=0, _emu_stream=None):
        self._s = _emu_stream if _emu_stream is not None else _ACTIVE_EMU.cuda.Stream()
        self.name = self._s.name if hasattr(self._s, "name") else str(self._s)

    def wait_stream(self, other):
        if isinstance(other, MockStream):
            self._s.wait_stream(other._s)
        else:
            self._s.wait_stream(other)

    def wait_event(self, event):
        with _ACTIVE_EMU.cuda.stream(self._s):
            event.wait()

    def record_event(self, event=None):
        ev = event if event is not None else MockEvent()
        with _ACTIVE_EMU.cuda.stream(self._s):
            ev.record()
        return ev

    def synchronize(self):
        ev = self.record_event()
        ev.synchronize()


class MockEvent:
    def __init__(self, enable_timing=False, blocking=False, interprocess=False):
        self._ev = _ACTIVE_EMU.cuda.Event()

    def record(self, stream=None):
        if stream is not None:
            with _ACTIVE_EMU.cuda.stream(stream._s if isinstance(stream, MockStream) else stream):
                self._ev.record()
        else:
            self._ev.record()

    def wait(self, stream=None):
        if stream is not None:
            with _ACTIVE_EMU.cuda.stream(stream._s if isinstance(stream, MockStream) else stream):
                self._ev.wait()
        else:
            self._ev.wait()

    def synchronize(self):
        self._ev.synchronize()

    def elapsed_time(self, end_event) -> float:
        return float(self._ev.elapsed_time(end_event._ev))


class MockCUDAGraph:
    """Models real CUDA graph capture cost (host stall) and low-overhead graph replay."""

    def __init__(self):
        self._ops = []
        self._pool = []
        self._replayed = False

    def capture_begin(self):
        st = _get_tls()
        st["in_graph_capture"] = True
        st["captured_ops"] = []
        st["graph_pool"] = []
        self._ops = st["captured_ops"]
        self._pool = st["graph_pool"]
        self._replayed = False

    def capture_end(self):
        st = _get_tls()
        st["in_graph_capture"] = False
        st["captured_ops"] = None
        st["graph_pool"] = None
        if _ACTIVE_EMU is not None:
            _ACTIVE_EMU.host_work(GRAPH_CAPTURE_US)
            _ACTIVE_EMU.cuda.synchronize()

    def replay(self):
        st = _get_tls()
        prev_r = st["in_graph_replay"]
        prev_s = st.get("skip_graph_buf_check", False)
        st["in_graph_replay"] = True
        st["skip_graph_buf_check"] = self._replayed
        try:
            for fn in self._ops:
                fn()
            self._replayed = True
        finally:
            st["in_graph_replay"] = prev_r
            st["skip_graph_buf_check"] = prev_s


@contextlib.contextmanager
def _mock_cuda_graph(cuda_graph: MockCUDAGraph, pool=None, stream=None):
    cuda_graph.capture_begin()
    try:
        if stream is not None:
            with _mock_cuda_stream(stream):
                yield
        else:
            yield
    finally:
        cuda_graph.capture_end()


@contextlib.contextmanager
def _mock_cuda_stream(stream):
    if stream is None:
        yield
        return
    s = stream._s if isinstance(stream, MockStream) else stream
    with _ACTIVE_EMU.cuda.stream(s):
        yield


def _mock_current_stream(device=None):
    me = _ACTIVE_EMU._me()
    cur = me.cur
    # Lightweight wrapper around current stream name
    class _CurWrap:
        def __init__(self, nm):
            self.name = nm
        def wait_stream(self, other):
            o = other.name if hasattr(other, "name") else str(other)
            if hasattr(me.streams, "__getitem__"):
                me.streams[self.name] = max(me.streams[self.name], me.streams[o])
    return MockStream(_emu_stream=_CurWrap(cur))


# ------------------------------------------------------------------ torch.distributed Mock
class MockProcessGroup:
    def __init__(self, ranks):
        self.ranks = list(ranks)


class MockWork:
    def __init__(self, inner, post_fn=None):
        self._inner = inner
        self._post_fn = post_fn

    def wait(self):
        if self._inner is not None:
            self._inner.wait()
        if self._post_fn is not None:
            self._post_fn()
            self._post_fn = None


class MockP2POp:
    def __init__(self, op, tensor, peer, group=None, tag=0):
        self.op = op
        self.tensor = tensor
        self.peer = int(peer)
        self.group = group
        self.tag = tag


def _group_ranks(group):
    if group is None:
        return None
    if isinstance(group, MockProcessGroup):
        return group.ranks
    return list(group)


def _dist_get_rank(group=None):
    r = _ACTIVE_EMU.rank()
    if group is None:
        return r
    return _group_ranks(group).index(r)


def _dist_get_world_size(group=None):
    if group is None:
        return _ACTIVE_EMU.world_size()
    return len(_group_ranks(group))


def _dist_new_group(ranks=None, **kwargs):
    if ranks is None:
        ranks = list(range(_ACTIVE_EMU.world_size()))
    return MockProcessGroup(ranks)


def _dist_all_reduce(tensor, op=None, group=None, async_op=False):
    nb = tensor.nbytes
    grp = _group_ranks(group)
    h = tensor._handle if isinstance(tensor, MockTensor) else None
    dummy = np.zeros(1, dtype=np.float32)
    w = _ACTIVE_EMU.dist.all_reduce(dummy, nbytes=nb, group=grp, async_op=async_op)
    if h is not None:
        _ACTIVE_EMU.buf_use(h, "write")
    return MockWork(w) if async_op else None


def _dist_all_gather_into_tensor(output_tensor, input_tensor, group=None, async_op=False):
    nb = output_tensor.nbytes
    grp = _group_ranks(group)
    dummy = np.zeros(1, dtype=np.float32)
    out_dummy = np.zeros(_dist_get_world_size(group), dtype=np.float32)
    w = _ACTIVE_EMU.dist.all_gather(dummy, nbytes=nb, group=grp, async_op=async_op, out=out_dummy)
    if isinstance(input_tensor, MockTensor) and input_tensor._handle is not None:
        _ACTIVE_EMU.buf_use(input_tensor._handle, "read")
    if isinstance(output_tensor, MockTensor) and output_tensor._handle is not None:
        _ACTIVE_EMU.buf_use(output_tensor._handle, "write")
    return MockWork(w) if async_op else None


def _dist_reduce_scatter_tensor(output_tensor, input_tensor, op=None, group=None, async_op=False):
    nb = input_tensor.nbytes
    grp = _group_ranks(group)
    dummy = np.zeros(_dist_get_world_size(group), dtype=np.float32)
    out_dummy = np.zeros(1, dtype=np.float32)
    w = _ACTIVE_EMU.dist.reduce_scatter(dummy, nbytes=nb, group=grp, async_op=async_op, out=out_dummy)
    if isinstance(input_tensor, MockTensor) and input_tensor._handle is not None:
        _ACTIVE_EMU.buf_use(input_tensor._handle, "read")
    if isinstance(output_tensor, MockTensor) and output_tensor._handle is not None:
        _ACTIVE_EMU.buf_use(output_tensor._handle, "write")
    return MockWork(w) if async_op else None


def _dist_all_to_all_single(output, input, output_split_sizes=None, input_split_sizes=None, group=None, async_op=False):
    ranks = list(range(_ACTIVE_EMU.world_size())) if group is None else _group_ranks(group)
    size = len(ranks)
    def split_rows(tensor, splits):
        rows = tensor.shape[0]
        if splits is None or len(splits) == 0:
            if rows % size:
                raise ValueError("Equal splits require a divisible first dimension")
            return [rows // size] * size
        if len(splits) != size or min(splits) < 0 or sum(splits) != rows:
            raise ValueError("Invalid communicator-local split sizes")
        return list(splits)

    sends = split_rows(input, input_split_sizes)
    receives = split_rows(output, output_split_sizes)
    output_row_bytes = math.prod(output.shape[1:]) * output.element_size()
    row_bytes = math.prod(input.shape[1:]) * input.element_size()
    work = _ACTIVE_EMU.dist.all_to_all(
        [0] * size, [rows * row_bytes for rows in sends],
        name="all_to_all_single", group=ranks, async_op=async_op,
        recv_nbytes=[rows * output_row_bytes for rows in receives],
    )
    if isinstance(input, MockTensor) and input._handle is not None:
        _ACTIVE_EMU.buf_use(input._handle, "read")
    if isinstance(output, MockTensor) and output._handle is not None:
        _ACTIVE_EMU.buf_use(output._handle, "write")
    return MockWork(work) if async_op else None


def _dist_isend(tensor, dst, group=None, tag=0):
    nb = tensor.nbytes
    h = tensor._handle if isinstance(tensor, MockTensor) else None
    w = _ACTIVE_EMU.dist.isend(np.zeros(1, dtype=np.float32), int(dst), nbytes=nb)
    if h is not None:
        _ACTIVE_EMU.buf_use(h, "read")
    return MockWork(w)


def _dist_irecv(tensor, src, group=None, tag=0):
    nb = tensor.nbytes
    h = tensor._handle if isinstance(tensor, MockTensor) else None
    w = _ACTIVE_EMU.dist.irecv(np.zeros(1, dtype=np.float32), int(src), nbytes=nb)
    def _post():
        if h is not None:
            _ACTIVE_EMU.buf_use(h, "write")
    return MockWork(w, post_fn=_post)


def _dist_batch_isend_irecv(p2p_op_list):
    reqs = []
    for op in p2p_op_list:
        if op.op is _dist.isend or op.op is _dist_isend:
            reqs.append(_dist_isend(op.tensor, op.peer, op.group, op.tag))
        elif op.op is _dist.irecv or op.op is _dist_irecv:
            reqs.append(_dist_irecv(op.tensor, op.peer, op.group, op.tag))
        else:
            raise ValueError(f"Unsupported P2POp: {op.op}")
    return reqs


def _dist_barrier(group=None, async_op=False, device_ids=None):
    work = _ACTIVE_EMU.dist.barrier(group=_group_ranks(group), async_op=async_op)
    return MockWork(work) if async_op else None


# ------------------------------------------------------------------ Disk / SSD IO & Worker helpers
def open_ckpt(path: str, mode: str = "r", direct: bool = False):
    """Open a checkpoint file. In mock mode returns a virtual fd intercepted by os.pread/pwrite."""
    global _NEXT_MOCK_FD
    if _ACTIVE_EMU is not None:
        with _PATCH_LOCK:
            fd = _NEXT_MOCK_FD
            _NEXT_MOCK_FD += 1
            _MOCK_FDS[fd] = path
        return fd
    flags = os.O_RDONLY if "r" in mode else (os.O_RDWR | os.O_CREAT)
    if direct and hasattr(os, "O_DIRECT"):
        flags |= os.O_DIRECT
    return os.open(path, flags, 0o644)


_DIRECT_MMAP_CACHE = {}


def pread_direct(fd: int, nbytes: int, offset: int = 0) -> bytes:
    """Page-aligned O_DIRECT disk read on Linux GPUs (reuses pre-faulted mmap buffer); intercepts to emu.disk_read in mock mode."""
    if fd in _MOCK_FDS and _ACTIVE_EMU is not None:
        return _mock_pread(fd, nbytes, offset)
    if hasattr(os, "O_DIRECT") and hasattr(os, "preadv"):
        aligned = ((int(nbytes) + 4095) // 4096) * 4096
        buf = _DIRECT_MMAP_CACHE.get(aligned)
        if buf is None:
            buf = mmap.mmap(-1, aligned)
            # Pre-fault once outside timed hot path
            buf.seek(0)
            for pos in range(0, aligned, 4096):
                buf[pos] = 0
            _DIRECT_MMAP_CACHE[aligned] = buf
        os.preadv(fd, [buf], offset)
        return b""
    return os.pread(fd, int(nbytes), offset)


def close_ckpt(fd: int):
    if fd in _MOCK_FDS:
        _MOCK_FDS.pop(fd, None)
        return
    os.close(fd)


def _mock_pread(fd: int, nbytes: int, offset: int):
    if fd in _MOCK_FDS and _ACTIVE_EMU is not None:
        node_size = _ACTIVE_CFG.get("node_size", 4)
        node_nvme_bw = _ACTIVE_CFG.get("node_nvme_bw", None)
        if node_nvme_bw is not None:
            r = _ACTIVE_EMU.rank()
            nid = r // node_size
            _ACTIVE_EMU.shared_transfer("disk_read", float(nbytes), 0.0, node_nvme_bw, [(f"node{nid}_nvme", node_nvme_bw)])
        else:
            _ACTIVE_EMU.disk_read(float(nbytes))
        return b""
    return _ORIG["pread"](fd, nbytes, offset)


def _mock_pwrite(fd: int, data: bytes, offset: int):
    if fd in _MOCK_FDS and _ACTIVE_EMU is not None:
        nb = len(data) if isinstance(data, (bytes, bytearray, memoryview)) else int(data)
        _ACTIVE_EMU.disk_write(float(nb))
        return nb
    return _ORIG["pwrite"](fd, data, offset)


class BackgroundWorker:
    """Portable background I/O worker: wraps emu.Worker() in mock mode, ThreadPoolExecutor(1) in real mode."""

    def __init__(self):
        self._is_mock = is_mock_active()
        if self._is_mock:
            self._w = _ACTIVE_EMU.Worker()
            self._pool = None
            self._futs = []
        else:
            self._w = None
            self._pool = ThreadPoolExecutor(max_workers=1)
            self._futs = []

    def submit(self, fn, *args, **kwargs):
        if self._is_mock:
            with self._w:
                return fn(*args, **kwargs)
        fut = self._pool.submit(fn, *args, **kwargs)
        self._futs.append(fut)
        return fut

    def join(self):
        if self._is_mock:
            self._w.join()
        else:
            for f in self._futs:
                f.result()
            self._futs.clear()

    def close(self):
        self.join()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def __del__(self):
        try:
            if self._pool is not None:
                self._pool.shutdown(wait=False)
                self._pool = None
        except Exception:
            pass


# ------------------------------------------------------------------ Context Manager & Launcher
def _a2a_rail_us(S, node_size=4, lat_us=None):
    """2-stage rail-forwarded All-to-All (NIC rail RDMA + NVLink fan-out), matching rollout_eplb v6."""
    S = np.asarray(S, dtype=np.float64)
    r_n = len(S)
    b_nic = 25000.0
    s_rail = np.zeros((r_n, r_n), dtype=np.float64)
    s_intra = np.zeros((r_n, r_n), dtype=np.float64)
    for src in range(r_n):
        sn = src // node_size
        for dst in range(r_n):
            val = S[src, dst]
            if val <= 0.0:
                continue
            dn = dst // node_size
            if sn == dn:
                s_intra[src, dst] += val
            else:
                rail_dst = dn * node_size + (src % node_size)
                s_rail[src, rail_dst] += val
                if rail_dst != dst:
                    s_intra[rail_dst, dst] += val
    nic_out = s_rail.sum(axis=1) / b_nic
    nic_in = s_rail.sum(axis=0) / b_nic
    t_nic = np.maximum(nic_out, nic_in)
    has_xnode = float(s_rail.sum()) > 1e-6
    t_nic_lat = 30.7 if has_xnode else 0.0
    t_intra = np.zeros(r_n, dtype=np.float64)
    for n_id in range(r_n // node_size):
        sl = slice(n_id * node_size, (n_id + 1) * node_size)
        sub = s_intra[sl, sl]
        if float(sub.sum()) > 1e-6:
            t_intra[sl] = np.asarray(gpu.a2a_us(sub, lat_us=lat_us), dtype=np.float64)
    return (t_nic + t_nic_lat + t_intra).tolist()


def _local_device_count():
    return min(_ACTIVE_CFG["node_size"], _ACTIVE_EMU.world_size())


def _current_device():
    return _get_tls().get("device", _ACTIVE_EMU.rank() % _local_device_count())


def _set_device(device):
    ordinal = device if isinstance(device, int) else torch.device(device).index
    if ordinal is None or not 0 <= ordinal < _local_device_count():
        raise ValueError(f"Invalid local CUDA device: {device}")
    _get_tls()["device"] = ordinal


@contextlib.contextmanager
def patch(emu_mod=None, node_size: int = 4, node_nvme_bw: float | None = None):
    """Monkey-patch PyTorch / CUDA / NCCL / os.pread primitives to route into `emu_mod`."""
    global _ACTIVE_EMU, _ACTIVE_CFG
    if emu_mod is None:
        import emu_cpp as emu_mod
    with _PATCH_LOCK:
        _ORIG.clear()
        _ACTIVE_EMU = emu_mod
        _ACTIVE_CFG = {"node_size": node_size, "node_nvme_bw": node_nvme_bw}

        # Save originals
        _ORIG["empty"] = torch.empty
        _ORIG["zeros"] = torch.zeros
        _ORIG["ones"] = torch.ones
        _ORIG["randn"] = torch.randn
        _ORIG["full"] = torch.full
        _ORIG["empty_like"] = torch.empty_like
        _ORIG["zeros_like"] = torch.zeros_like
        _ORIG["matmul"] = torch.matmul
        _ORIG["mm"] = torch.mm
        _ORIG["bmm"] = torch.bmm
        _ORIG["linear"] = _F.linear
        _ORIG["sdpa"] = _F.scaled_dot_product_attention
        _ORIG["silu"] = _F.silu
        _ORIG["gelu"] = _F.gelu
        _ORIG["layer_norm"] = _F.layer_norm
        _ORIG["rms_norm"] = getattr(_F, "rms_norm", None)

        _ORIG["cuda_is_available"] = torch.cuda.is_available
        _ORIG["cuda_device_count"] = torch.cuda.device_count
        _ORIG["cuda_set_device"] = torch.cuda.set_device
        _ORIG["cuda_current_device"] = torch.cuda.current_device
        _ORIG["cuda_Stream"] = torch.cuda.Stream
        _ORIG["cuda_stream"] = torch.cuda.stream
        _ORIG["cuda_current_stream"] = torch.cuda.current_stream
        _ORIG["cuda_Event"] = torch.cuda.Event
        _ORIG["cuda_synchronize"] = torch.cuda.synchronize
        _ORIG["cuda_CUDAGraph"] = torch.cuda.CUDAGraph
        _ORIG["cuda_graph"] = torch.cuda.graph
        _ORIG["cuda_memory_allocated"] = torch.cuda.memory_allocated
        _ORIG["cuda_max_memory_allocated"] = torch.cuda.max_memory_allocated
        _ORIG["cuda_memory_reserved"] = torch.cuda.memory_reserved
        _ORIG["cuda_max_memory_reserved"] = torch.cuda.max_memory_reserved
        _ORIG["cuda_empty_cache"] = torch.cuda.empty_cache
        _ORIG["cuda_reset_peak_memory_stats"] = torch.cuda.reset_peak_memory_stats
        _ORIG["cuda_OOM"] = torch.cuda.OutOfMemoryError

        _ORIG["dist_is_initialized"] = _dist.is_initialized
        _ORIG["dist_get_rank"] = _dist.get_rank
        _ORIG["dist_get_world_size"] = _dist.get_world_size
        _ORIG["dist_new_group"] = _dist.new_group
        _ORIG["dist_all_reduce"] = _dist.all_reduce
        _ORIG["dist_all_gather_into_tensor"] = _dist.all_gather_into_tensor
        _ORIG["dist_reduce_scatter_tensor"] = _dist.reduce_scatter_tensor
        _ORIG["dist_all_to_all_single"] = _dist.all_to_all_single
        _ORIG["dist_isend"] = _dist.isend
        _ORIG["dist_irecv"] = _dist.irecv
        _ORIG["dist_P2POp"] = _dist.P2POp
        _ORIG["dist_batch_isend_irecv"] = _dist.batch_isend_irecv
        _ORIG["dist_barrier"] = _dist.barrier

        _ORIG["pread"] = os.pread
        _ORIG["pwrite"] = os.pwrite

        # Install mocks
        torch.empty = _make_ctor("empty")
        torch.zeros = _make_ctor("zeros")
        torch.ones = _make_ctor("ones")
        torch.randn = _make_ctor("randn")
        torch.full = _make_ctor("full")
        torch.empty_like = _make_like_ctor("empty_like")
        torch.zeros_like = _make_like_ctor("zeros_like")
        torch.matmul = _mock_matmul
        torch.mm = _mock_matmul
        torch.bmm = _mock_matmul
        _F.linear = _mock_linear
        _F.scaled_dot_product_attention = _mock_sdpa
        _F.silu = _mock_silu
        _F.gelu = _mock_gelu
        _F.layer_norm = _mock_layer_norm
        if _ORIG["rms_norm"] is not None:
            _F.rms_norm = _mock_rms_norm

        torch.cuda.is_available = lambda: True
        torch.cuda.device_count = _local_device_count
        torch.cuda.set_device = _set_device
        torch.cuda.current_device = _current_device
        torch.cuda.Stream = MockStream
        torch.cuda.stream = _mock_cuda_stream
        torch.cuda.current_stream = _mock_current_stream
        torch.cuda.Event = MockEvent
        torch.cuda.synchronize = lambda device=None: _ACTIVE_EMU.cuda.synchronize()
        torch.cuda.CUDAGraph = MockCUDAGraph
        torch.cuda.graph = _mock_cuda_graph
        torch.cuda.memory_allocated = lambda device=None: _ACTIVE_EMU.cuda.memory_allocated()
        torch.cuda.max_memory_allocated = lambda device=None: _ACTIVE_EMU.cuda.max_memory_allocated()
        torch.cuda.memory_reserved = lambda device=None: _ACTIVE_EMU.cuda.memory_reserved()
        torch.cuda.max_memory_reserved = lambda device=None: _ACTIVE_EMU.cuda.max_memory_reserved()
        torch.cuda.empty_cache = lambda: _ACTIVE_EMU.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats = lambda device=None: _ACTIVE_EMU.cuda.reset_peak_memory_stats()
        torch.cuda.OutOfMemoryError = emu_mod.OutOfMemoryError

        _dist.is_initialized = lambda: True
        _dist.get_rank = _dist_get_rank
        _dist.get_world_size = _dist_get_world_size
        _dist.new_group = _dist_new_group
        _dist.all_reduce = _dist_all_reduce
        _dist.all_gather_into_tensor = _dist_all_gather_into_tensor
        _dist.reduce_scatter_tensor = _dist_reduce_scatter_tensor
        _dist.all_to_all_single = _dist_all_to_all_single
        _dist.isend = _dist_isend
        _dist.irecv = _dist_irecv
        _dist.P2POp = MockP2POp
        _dist.batch_isend_irecv = _dist_batch_isend_irecv
        _dist.barrier = _dist_barrier

        os.pread = _mock_pread
        os.pwrite = _mock_pwrite

    try:
        yield emu_mod
    finally:
        with _PATCH_LOCK:
            torch.empty = _ORIG["empty"]
            torch.zeros = _ORIG["zeros"]
            torch.ones = _ORIG["ones"]
            torch.randn = _ORIG["randn"]
            torch.full = _ORIG["full"]
            torch.empty_like = _ORIG["empty_like"]
            torch.zeros_like = _ORIG["zeros_like"]
            torch.matmul = _ORIG["matmul"]
            torch.mm = _ORIG["mm"]
            torch.bmm = _ORIG["bmm"]
            _F.linear = _ORIG["linear"]
            _F.scaled_dot_product_attention = _ORIG["sdpa"]
            _F.silu = _ORIG["silu"]
            _F.gelu = _ORIG["gelu"]
            _F.layer_norm = _ORIG["layer_norm"]
            if _ORIG["rms_norm"] is not None:
                _F.rms_norm = _ORIG["rms_norm"]

            torch.cuda.is_available = _ORIG["cuda_is_available"]
            torch.cuda.device_count = _ORIG["cuda_device_count"]
            torch.cuda.set_device = _ORIG["cuda_set_device"]
            torch.cuda.current_device = _ORIG["cuda_current_device"]
            torch.cuda.Stream = _ORIG["cuda_Stream"]
            torch.cuda.stream = _ORIG["cuda_stream"]
            torch.cuda.current_stream = _ORIG["cuda_current_stream"]
            torch.cuda.Event = _ORIG["cuda_Event"]
            torch.cuda.synchronize = _ORIG["cuda_synchronize"]
            torch.cuda.CUDAGraph = _ORIG["cuda_CUDAGraph"]
            torch.cuda.graph = _ORIG["cuda_graph"]
            torch.cuda.memory_allocated = _ORIG["cuda_memory_allocated"]
            torch.cuda.max_memory_allocated = _ORIG["cuda_max_memory_allocated"]
            torch.cuda.memory_reserved = _ORIG["cuda_memory_reserved"]
            torch.cuda.max_memory_reserved = _ORIG["cuda_max_memory_reserved"]
            torch.cuda.empty_cache = _ORIG["cuda_empty_cache"]
            torch.cuda.reset_peak_memory_stats = _ORIG["cuda_reset_peak_memory_stats"]
            torch.cuda.OutOfMemoryError = _ORIG["cuda_OOM"]

            _dist.is_initialized = _ORIG["dist_is_initialized"]
            _dist.get_rank = _ORIG["dist_get_rank"]
            _dist.get_world_size = _ORIG["dist_get_world_size"]
            _dist.new_group = _ORIG["dist_new_group"]
            _dist.all_reduce = _ORIG["dist_all_reduce"]
            _dist.all_gather_into_tensor = _ORIG["dist_all_gather_into_tensor"]
            _dist.reduce_scatter_tensor = _ORIG["dist_reduce_scatter_tensor"]
            _dist.all_to_all_single = _ORIG["dist_all_to_all_single"]
            _dist.isend = _ORIG["dist_isend"]
            _dist.irecv = _ORIG["dist_irecv"]
            _dist.P2POp = _ORIG["dist_P2POp"]
            _dist.batch_isend_irecv = _ORIG["dist_batch_isend_irecv"]
            _dist.barrier = _ORIG["dist_barrier"]

            os.pread = _ORIG["pread"]
            os.pwrite = _ORIG["pwrite"]

            _MOCK_FDS.clear()
            _ACTIVE_EMU = None
            _ACTIVE_CFG = {}


def launch(fn, world_size: int = 8, node_size: int = 4, capacity: int | None = 140 * 2**30,
           seed: int = 0, emu_mod=None, numa: str = "local", disk_procs: int = 4,
           a2a_mode: str = "rail", node_nvme_bw: float | None = None):
    """Run a standard PyTorch multi-GPU entry function `fn()` across `world_size` virtual GPUs via torch_mock."""
    if emu_mod is None:
        import emu_cpp as emu_mod
    net_us, net_cost = net.make(node_size)
    io_cfg = gpu.io_config(disk_procs=disk_procs, pcie_gpus=node_size, numa=numa)
    if a2a_mode == "rail":
        a2a_fn = lambda S, lat=None: _a2a_rail_us(S, node_size=node_size, lat_us=lat)
    elif a2a_mode == "xnode":
        a2a_fn = lambda S, lat=None: gpu.a2a_xnode_us(S, node_size=node_size, lat_us=lat)
    else:
        a2a_fn = gpu.a2a_us

    def _wrapped():
        _MOCK_TLS.state = {
            "in_graph_capture": False,
            "captured_ops": None,
            "graph_pool": None,
            "in_graph_replay": False,
            "skip_graph_buf_check": False,
            "tape": [],
        }
        return fn()

    with patch(emu_mod=emu_mod, node_size=node_size, node_nvme_bw=node_nvme_bw):
        return emu_mod.run(
            _wrapped,
            world_size=world_size,
            comm_us=gpu.comm_us,
            capacity=capacity,
            seed=seed,
            a2a_us=a2a_fn,
            net_us=net_us,
            net_cost=net_cost,
            io=io_cfg,
        )
