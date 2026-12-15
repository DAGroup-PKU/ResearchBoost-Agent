"""General virtual CUDA stream/event and pinned-host offload shim for pure-CPU containers.

Supports both:
- meta_mode=True (shape-only mesh replay): meta tensors offloaded via
  `torch.empty_like(t, device='cpu', pin_memory=True)` become lightweight
  zero-RAM `_VirtualHostTensor` wrappers on CPU (not charged to GPU MemTracker,
  tracked in `peak_host_pinned_bytes`), and `.cuda(non_blocking=True)` allocates
  a real `meta` tensor so `MemTracker` charges the true prefetched GPU VRAM.
  Concrete CPU tensors (such as routing indices) stay real CPU tensors so
  exact integer routing is preserved.
- meta_mode=False (real CPU numerical replay): `pin_memory=True` is stripped
  and `.cuda(non_blocking=True)` returns a CPU clone, executing 100% real
  numerical arithmetic on CPU.
"""
from contextlib import ExitStack, contextmanager, nullcontext
from unittest.mock import patch
import weakref

import torch
from torch.overrides import TorchFunctionMode


def _is_cuda_device(dev):
    if isinstance(dev, torch.device):
        return dev.type == "cuda"
    if isinstance(dev, str):
        return dev == "cuda" or dev.startswith("cuda:")
    return False


class _VirtualEvent:
    def __init__(self, enable_timing=False, blocking=False, interprocess=False):
        self.enable_timing = enable_timing
        self.blocking = blocking
        self.interprocess = interprocess
        self._recorded = False

    def record(self, stream=None):
        self._recorded = True

    def wait(self, stream=None):
        return None

    def synchronize(self):
        return None

    def query(self):
        return True

    def elapsed_time(self, end_event):
        return 0.0


class _VirtualStream:
    def __init__(self, device=None, priority=0):
        self.device = torch.device("cuda", 0) if device is None else device
        self.priority = priority

    def wait_stream(self, stream):
        return None

    def wait_event(self, event):
        return None

    def record_event(self, event=None):
        ev = _VirtualEvent() if event is None else event
        ev.record(self)
        return ev

    def synchronize(self):
        return None

    def query(self):
        return True


class _VirtualHostTensor(torch.Tensor):
    """Zero-RAM CPU pinned-memory placeholder for a meta-backed device tensor."""

    @staticmethod
    def __new__(cls, shape, strides, dtype, ctx):
        obj = torch.Tensor._make_wrapper_subclass(
            cls,
            shape,
            strides=strides,
            dtype=dtype,
            device="cpu",
            requires_grad=False,
        )
        obj._vctx = ctx
        obj._vnbytes = obj.numel() * obj.element_size()
        ctx._alloc_host(obj._vnbytes)
        weakref.finalize(obj, ctx._free_host, obj._vnbytes)
        return obj

    def is_pinned(self, device=None):
        return True

    def record_stream(self, stream):
        return None

    def detach(self):
        return self

    def copy_(self, src, non_blocking=False):
        if not isinstance(src, torch.Tensor):
            raise TypeError(f"Expected Tensor in copy_, got {type(src).__name__}")
        if tuple(src.shape) != tuple(self.shape) or src.dtype != self.dtype:
            raise ValueError(
                f"Virtual D2H shape/dtype mismatch: src=({tuple(src.shape)}, {src.dtype}) "
                f"vs dst=({tuple(self.shape)}, {self.dtype})"
            )
        self._vctx.record_d2h(src, self._vnbytes)
        return self

    def cuda(self, device=None, non_blocking=False, memory_format=torch.preserve_format):
        self._vctx.h2d_bytes += self._vnbytes
        with self._vctx.pause_device_work():
            return torch.empty(self.shape, dtype=self.dtype, device="meta")

    def to(self, *args, **kwargs):
        target = kwargs.get("device")
        if target is None and args:
            first = args[0]
            if isinstance(first, (torch.device, str)):
                target = first
            elif isinstance(first, torch.Tensor):
                target = first.device
        if _is_cuda_device(target) or (
            isinstance(target, torch.device) and target.type == "meta"
        ) or target == "meta":
            return self.cuda(non_blocking=kwargs.get("non_blocking", False))
        raise NotImplementedError(f"Unsupported .to({args}, {kwargs}) on virtual pinned host tensor")

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.detach.default:
            return args[0]
        if func is torch.ops.aten.copy_.default:
            return args[0].copy_(args[1], non_blocking=kwargs.get("non_blocking", False))
        if func is torch.ops.aten._to_copy.default:
            target = kwargs.get("device")
            if _is_cuda_device(target) or (
                isinstance(target, torch.device) and target.type == "meta"
            ):
                return args[0].cuda()
        raise NotImplementedError(f"Unsupported op {func} on virtual pinned host tensor")


class VirtualCudaContext:
    def __init__(self, *, meta_mode=True, pause_device_work=None):
        self.meta_mode = meta_mode
        self._pause_device_work = pause_device_work
        self.default_stream = _VirtualStream()
        self._stream_stack = [self.default_stream]
        self.live_host_pinned_bytes = 0
        self.peak_host_pinned_bytes = 0
        self.d2h_bytes = 0
        self.h2d_bytes = 0
        self.offloaded_storages = {}

    def pause_device_work(self):
        if self._pause_device_work is None:
            return nullcontext()
        return self._pause_device_work()

    def current_stream(self, device=None):
        return self._stream_stack[-1]

    @contextmanager
    def stream_guard(self, stream):
        if stream is None:
            yield
            return
        self._stream_stack.append(stream)
        try:
            yield
        finally:
            self._stream_stack.pop()

    def _alloc_host(self, nbytes):
        self.live_host_pinned_bytes += nbytes
        if self.live_host_pinned_bytes > self.peak_host_pinned_bytes:
            self.peak_host_pinned_bytes = self.live_host_pinned_bytes

    def _free_host(self, nbytes):
        self.live_host_pinned_bytes = max(0, self.live_host_pinned_bytes - nbytes)

    def record_d2h(self, src, nbytes):
        self.d2h_bytes += nbytes
        if src.is_meta:
            cdata = src.untyped_storage()._cdata
            self.offloaded_storages[cdata] = weakref.ref(
                src, lambda _ref, _c=cdata: self.offloaded_storages.pop(_c, None)
            )

    def consume_offloaded_clone(self, tensor):
        if not tensor.is_meta:
            return False
        cdata = tensor.untyped_storage()._cdata
        return self.offloaded_storages.pop(cdata, None) is not None

    def reset_stats(self):
        self.d2h_bytes = 0
        self.h2d_bytes = 0
        self.peak_host_pinned_bytes = self.live_host_pinned_bytes


class _VirtualOffloadMode(TorchFunctionMode):
    """Intercept pinned CPU allocations without breaking torch.device('meta') composition."""

    def __init__(self, ctx, *, meta_mode=True):
        super().__init__()
        self.ctx = ctx
        self.meta_mode = meta_mode

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if kwargs.get("pin_memory", False):
            if func in (torch.empty_like, torch.zeros_like) and args:
                inp = args[0]
                dev = kwargs.get("device")
                is_cpu = dev is None or (isinstance(dev, str) and dev == "cpu") or (
                    isinstance(dev, torch.device) and dev.type == "cpu"
                )
                if is_cpu:
                    if self.meta_mode and isinstance(inp, torch.Tensor) and inp.is_meta:
                        dtype = kwargs.get("dtype") or inp.dtype
                        return _VirtualHostTensor(tuple(inp.shape), tuple(inp.stride()), dtype, self.ctx)
                    clean = dict(kwargs, pin_memory=False)
                    out = func(*args, **clean)
                    self.ctx._alloc_host(out.nbytes)
                    weakref.finalize(out, self.ctx._free_host, out.nbytes)
                    return out
            elif func is torch.empty:
                clean = dict(kwargs, pin_memory=False)
                out = func(*args, **clean)
                self.ctx._alloc_host(out.nbytes)
                weakref.finalize(out, self.ctx._free_host, out.nbytes)
                return out
        return func(*args, **kwargs)


@contextmanager
def virtual_cuda_stream(*, meta_mode=True, pause_device_work=None):
    """Patch CUDA stream/event/pin_memory/cuda() APIs for pure-CPU execution."""
    ctx = VirtualCudaContext(meta_mode=meta_mode, pause_device_work=pause_device_work)

    orig_tensor_to = torch.Tensor.to
    orig_record_stream = torch.Tensor.record_stream

    def patched_tensor_cuda(self, device=None, non_blocking=False, memory_format=torch.preserve_format):
        if isinstance(self, _VirtualHostTensor):
            return self.cuda(device=device, non_blocking=non_blocking, memory_format=memory_format)
        if self.is_meta:
            return self
        ctx.h2d_bytes += self.nbytes
        return self.clone(memory_format=memory_format)

    def patched_tensor_to(self, *args, **kwargs):
        if isinstance(self, _VirtualHostTensor):
            return self.to(*args, **kwargs)
        dev = kwargs.get("device")
        if dev is not None and _is_cuda_device(dev):
            new_kwargs = dict(kwargs, device="meta" if self.is_meta else "cpu")
            return orig_tensor_to(self, *args, **new_kwargs)
        if args and _is_cuda_device(args[0]):
            new_args = ("meta" if self.is_meta else "cpu", *args[1:])
            return orig_tensor_to(self, *new_args, **kwargs)
        return orig_tensor_to(self, *args, **kwargs)

    def patched_record_stream(self, stream):
        if isinstance(stream, _VirtualStream):
            return None
        return orig_record_stream(self, stream)

    with ExitStack() as stack:
        stack.enter_context(_VirtualOffloadMode(ctx, meta_mode=meta_mode))
        stack.enter_context(patch.object(torch.cuda, "Stream", _VirtualStream))
        stack.enter_context(patch.object(torch.cuda, "Event", _VirtualEvent))
        stack.enter_context(patch.object(torch.cuda, "current_stream", ctx.current_stream))
        stack.enter_context(patch.object(torch.cuda, "stream", ctx.stream_guard))
        stack.enter_context(patch.object(torch.cuda, "synchronize", lambda device=None: None))
        stack.enter_context(patch.object(torch.Tensor, "cuda", patched_tensor_cuda))
        stack.enter_context(patch.object(torch.Tensor, "to", patched_tensor_to))
        stack.enter_context(patch.object(torch.Tensor, "record_stream", patched_record_stream))
        yield ctx
