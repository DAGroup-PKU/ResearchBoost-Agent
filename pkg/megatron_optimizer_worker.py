"""Run Megatron's original HybridDeviceOptimizer on shape-only device tensors."""
from contextlib import ExitStack, contextmanager
import importlib.util
import os
from pathlib import Path
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class CopyObserver(TorchDispatchMode):
    """Record logical copy sizes and track host page-locking under FakeTensorMode."""
    def __init__(self, observe, include_parameter_casts=False, observe_staging=None):
        super().__init__()
        self.include_parameter_casts = include_parameter_casts
        self.observe = observe
        self.observe_staging = observe_staging
        self.pinned_storages = set()

    def is_pinned_tensor(self, tensor):
        if tensor is None or tensor.device.type != "cpu":
            return False
        return tensor.untyped_storage()._cdata in self.pinned_storages

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func == torch.ops.aten._pin_memory.default:
            # FakeTensor models storage shape but cannot page-lock host memory.
            # Return a distinct storage so later unpinned clones do not inherit pinning.
            result = args[0].clone()
            self.pinned_storages.add(result.untyped_storage()._cdata)
            return result
        if func == torch.ops.aten.is_pinned.default:
            return self.is_pinned_tensor(args[0])
        if func == torch.ops.aten.copy_.default:
            target, source = args[:2]
            nonblocking = args[2] if len(args) > 2 else kwargs.get("non_blocking", False)
            if (self.observe_staging and nonblocking and source.device.type != target.device.type
                    and source.dtype != target.dtype):
                gpu, host = (source, target) if source.is_cuda else (target, source)
                self.observe_staging(gpu.device, host.nbytes)
            gpu_cast = (self.include_parameter_casts and target.is_cuda and source.is_cuda
                        and target.dtype == torch.bfloat16 and source.dtype == torch.float32)
            if target.device.type != source.device.type or gpu_cast:
                self.observe(source, target)
        elif func == torch.ops.aten._foreach_copy_.default:
            targets, sources = args[:2]
            for target, source in zip(targets, sources):
                gpu_cast = (self.include_parameter_casts and target.is_cuda and source.is_cuda
                            and target.dtype == torch.bfloat16 and source.dtype == torch.float32)
                if target.device.type != source.device.type or gpu_cast:
                    self.observe(source, target)
        pin_requested = bool(kwargs.get("pin_memory"))
        result = func(*args, **kwargs)
        if pin_requested and isinstance(result, torch.Tensor) and result.device.type == "cpu":
            self.pinned_storages.add(result.untyped_storage()._cdata)
        if self.include_parameter_casts and func == torch.ops.aten._to_copy.default:
            source = args[0]
            if source.is_cuda and result.is_cuda and source.dtype == torch.bfloat16 and result.dtype == torch.float32:
                self.observe(source, result)
        return result


class Streams:
    """CUDA stream/event dependencies expressed on virtual microsecond clocks."""
    def __init__(self, trace=None):
        self.trace = trace
        self.streams = []
        self.active = self.Stream()
        self.host_us = 0.0

    def Stream(self, *args, **kwargs):
        stream = Stream(self)
        if self.trace is not None:
            self.trace.append(("stream", stream.index))
        self.streams.append(stream)
        return stream

    def synchronized_us(self):
        return max(self.host_us, *(stream.ready_us for stream in self.streams))

    def current_stream(self, device=None):
        return self.active

    def synchronize(self, device=None):
        for s in self.streams:
            s.synchronize()

    def is_available(self):
        return True

    def device_count(self):
        # Match real Slime/Ray MegatronTrainRayActor isolation where CUDA_VISIBLE_DEVICES
        # exposes 1 GPU per actor while 8 actors share the host CPUs.
        return 1

    def current_device(self):
        return 0

    @contextmanager
    def stream(self, stream):
        previous = self.active
        self.active = stream
        try:
            yield
        finally:
            self.active = previous


class Stream:
    def __init__(self, streams):
        self.streams = streams
        self.index = len(streams.streams)
        self.ready_us = 0.0

    def submit(self, duration_us, host_us=0):
        self.ready_us = max(self.ready_us, self.streams.host_us) + duration_us
        self.streams.host_us += host_us

    def wait_stream(self, other):
        if self.streams.trace is not None:
            self.streams.trace.append(("wait_stream", self.index, other.index))
        self.ready_us = max(self.ready_us, other.ready_us)

    def wait_event(self, event):
        event.wait(self)

    def synchronize(self):
        self.record_event().synchronize()

    def record_event(self):
        trace = self.streams.trace
        if trace is not None:
            event = len(trace)
            trace.append(("record", event, self.index))
        timestamp = max(self.ready_us, self.streams.host_us)
        def synchronize():
            if trace is not None:
                trace.append(("synchronize", event))
            self.streams.host_us = max(self.streams.host_us, timestamp)
        def wait(stream):
            if trace is not None:
                trace.append(("wait", event, stream.index))
            stream.ready_us = max(stream.ready_us, timestamp)
        return SimpleNamespace(synchronize=synchronize, wait=wait)


def load_hybrid_optimizer(path, streams):
    resolved = Path(os.path.abspath(str(path)))
    if resolved.parent.parts[-4:] == ("megatron", "core", "optimizer", "cpu_offloading"):
        parents = [
            ("megatron", resolved.parents[3]),
            ("megatron.core", resolved.parents[2]),
            ("megatron.core.optimizer", resolved.parents[1]),
        ]
        package_name = "megatron.core.optimizer.cpu_offloading"
    else:
        parents = []
        package_name = "_archived_megatron_cpu_offloading"

    for parent_name, parent_dir in parents:
        if parent_name not in sys.modules:
            pkg = types.ModuleType(parent_name)
            pkg.__path__ = [str(parent_dir)]
            pkg.__package__ = parent_name
            sys.modules[parent_name] = pkg

    # Evict cached cpu_offloading submodules so reloading between candidate trees never leaks stale helpers.
    prefix = package_name + "."
    for key in [k for k in sys.modules if k == package_name or k.startswith(prefix)]:
        del sys.modules[key]

    pkg = types.ModuleType(package_name)
    pkg.__path__ = [str(resolved.parent)]
    pkg.__package__ = package_name
    init_file = resolved.parent / "__init__.py"
    if init_file.is_file():
        pkg.__file__ = str(init_file)
    sys.modules[package_name] = pkg
    if parents:
        setattr(sys.modules[parents[-1][0]], package_name.rsplit(".", 1)[-1], pkg)

    module_name = f"{package_name}.{resolved.stem}"
    spec = importlib.util.spec_from_file_location(module_name, str(resolved))
    module = importlib.util.module_from_spec(spec)
    module.__package__ = package_name
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    observed_threads = []

    class WorkerTorch:
        cuda = streams

        def set_num_threads(self, n):
            observed_threads.append(int(n))

        def __getattr__(self, name):
            return getattr(torch, name)
    module.torch = WorkerTorch()
    module._observed_cpu_threads = observed_threads
    return module.HybridDeviceOptimizer


def infer_streamed_depth(trace):
    """Infer pipeline slot depth from D2H event record/wait spacing in a streamed optimizer trace."""
    last_h2d_fp32_idx = -1
    for idx, row in enumerate(trace):
        if row[0] == "launch" and row[2] == "h2d_fp32":
            last_h2d_fp32_idx = idx
    if last_h2d_fp32_idx < 0:
        return 0
    stream_has_d2h = {}
    d2h_batches_recorded = 0
    d2h_event_index = {}
    observed_depths = []
    for idx, row in enumerate(trace):
        op = row[0]
        if op == "launch" and row[2] == "d2h_fp32":
            stream_has_d2h[row[1]] = True
        elif op == "record":
            event, stream = row[1], row[2]
            if stream_has_d2h.get(stream):
                d2h_event_index[event] = d2h_batches_recorded
                d2h_batches_recorded += 1
                stream_has_d2h[stream] = False
        elif op in ("wait", "synchronize") and idx < last_h2d_fp32_idx:
            event = row[1]
            if event in d2h_event_index:
                observed_depths.append(d2h_batches_recorded - d2h_event_index[event])
    if observed_depths:
        return max(observed_depths)
    return max(1, d2h_batches_recorded)


def timed_adamw(streams, device, cost_us, host_cost_us=None):
    """State and updates use PyTorch. Caller supplies a separately measured kernel cost."""
    class TimedAdamW(torch.optim.AdamW):
        def step(self, closure=None):
            counts = [p.numel() for group in self.param_groups for p in group["params"]
                      if p.grad is not None]
            result = super().step(closure)
            if counts:
                duration = cost_us(device, counts)
                if device == "cpu":
                    streams.host_us += duration
                else:
                    host_us = host_cost_us(device, counts) if host_cost_us else 0
                    streams.current_stream().submit(duration, host_us)
            return result
    return TimedAdamW


def step_local_shards(path, shards, offload_fraction, overlap=True, gradient_dtype=None):
    """Replay one update of initialized local gradients and expose copy sizes and Adam work."""
    copies, updates, _ = _run_hybrid(path, shards, offload_fraction, overlap, None, gradient_dtype)
    return copies, updates


def timed_hybrid_shards(path, shards, offload_fraction, overlap, cost, gradient_dtype=None, *,
                        gradient_attr="grad", host_breakdown=None, storage_breakdown=None, step_peak=None,
                        pin_cpu_grads=True, pin_cpu_params=True, native_gpu_optimizer=False, trace=None,
                        placement_info=None):
    """Execute the original optimizer with measured operation costs, returning steady-step microseconds."""
    _, _, us = _run_hybrid(path, shards, offload_fraction, overlap, cost, gradient_dtype, gradient_attr, host_breakdown, storage_breakdown, step_peak,
                           pin_cpu_grads, pin_cpu_params, native_gpu_optimizer, trace, placement_info)
    return us


def _run_hybrid(path, shards, offload_fraction, overlap, cost, gradient_dtype, gradient_attr="grad", host_breakdown=None, storage_breakdown=None, step_peak=None, pin_cpu_grads=True, pin_cpu_params=True, native_gpu_optimizer=False, trace=None, placement_info=None):
    from torch._subclasses.fake_tensor import FakeTensorMode

    shards = list(shards)
    if trace is not None and (trace or cost is not None):
        raise ValueError("Raw optimizer capture requires a fresh trace and no timing table")
    streams = Streams(trace)
    optimizer_class = load_hybrid_optimizer(path, streams)
    copies, updates = [], []
    step_copy_counts = dict(h2d_fp32=0, d2h_fp32=0)
    recording = False
    if step_peak is not None:
        step_peak.clear()
    if host_breakdown is not None:
        host_breakdown.clear()
    if storage_breakdown is not None:
        storage_breakdown.clear()

    def account(name, us):
        if host_breakdown is not None and recording:
            host_breakdown[name] = host_breakdown.get(name, 0.0) + us
        return us

    def record_copy(src, dst):
        direction = (src.device.type, dst.device.type)
        copies.append((*direction, src.nbytes, dst.nbytes))
        if recording:
            if direction == ("cpu", "cuda") and src.dtype == torch.float32 and dst.dtype == torch.float32:
                step_copy_counts["h2d_fp32"] += src.numel()
            elif direction == ("cuda", "cpu") and src.dtype == torch.float32 and dst.dtype == torch.float32:
                step_copy_counts["d2h_fp32"] += src.numel()
        if recording and (cost or trace is not None):
            name = {("cuda", "cpu"): "d2h", ("cpu", "cuda"): "h2d", ("cuda", "cuda"): "cast"}[direction]
            if name == "cast" and src.dtype == torch.bfloat16:
                name = "grad_cast"
            expected = (torch.bfloat16, torch.float32) if name in ("d2h", "grad_cast") else (torch.float32, torch.bfloat16)
            if name == "d2h" and src.dtype == torch.float32:
                name = "d2h_fp32"
                expected = (torch.float32, torch.float32)
            elif name == "h2d" and dst.dtype == torch.float32:
                name = "h2d_fp32"
                expected = (torch.float32, torch.float32)
            elif name == "h2d" and src.dtype == torch.bfloat16 and dst.dtype == torch.bfloat16:
                expected = (torch.bfloat16, torch.bfloat16)
            if (src.dtype, dst.dtype) != expected:
                raise ValueError(f"Uncalibrated {name} conversion {src.dtype} to {dst.dtype}")
            counts = [src.numel()]
            if trace is not None:
                trace.append(("launch", streams.current_stream().index, name, counts))
            else:
                streams.current_stream().submit(cost(name, counts), account(name, cost(name, counts, "host_us")))

    def record_update(device, counts):
        updates.append((device, sum(counts)))
        if recording and trace is not None:
            trace.append(("launch", streams.current_stream().index, device, counts))
        us = cost(device, counts) if cost and recording else 0
        return account(device, us) if device == "cpu" else us

    def host_cost(device, counts):
        return account(device, cost(device, counts, "host_us")) if cost and recording else 0

    orig_adamw_step = torch.optim.AdamW.step
    def tracked_adamw_step(self, closure=None):
        counts_by_dev = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    counts_by_dev.setdefault(p.device.type, []).append(p.numel())
        result = orig_adamw_step(self, closure)
        for dev, counts in counts_by_dev.items():
            if dev == "cpu":
                streams.host_us += record_update("cpu", counts)
            else:
                streams.current_stream().submit(record_update(dev, counts), host_cost(dev, counts))
        return result

    gpu_optimizer = torch.optim.AdamW
    fused_patch = None
    if native_gpu_optimizer:
        from transformer_engine.pytorch.optimizers import FusedAdam
        gpu_optimizer = FusedAdam
        def fused_update(func, overflow, lists, *args):
            counts = [p.numel() for p in lists[0]]
            streams.current_stream().submit(record_update("cuda", counts), host_cost("cuda", counts))
        fused_patch = patch(f"{FusedAdam.__module__}.multi_tensor_applier", fused_update)

    tracker = None
    staging_peak = {}
    def staging(device, nbytes):
        if tracker is not None:
            live = tracker.get_tracker_snapshot()[device]["Total"]
            staging_peak[device] = max(staging_peak.get(device, 0), live + nbytes)

    orig_record_stream = torch.Tensor.record_stream
    def mock_record_stream(self, stream):
        if isinstance(stream, Stream):
            return None
        return orig_record_stream(self, stream)

    observer = CopyObserver(record_copy, include_parameter_casts=cost is not None or trace is not None,
                            observe_staging=staging if step_peak is not None else None)
    with ExitStack() as stack:
        if fused_patch is not None:
            stack.enter_context(fused_patch)
        stack.enter_context(patch.object(torch.Tensor, "record_stream", mock_record_stream))
        stack.enter_context(patch.object(torch.optim.AdamW, "step", tracked_adamw_step))
        stack.enter_context(patch.object(torch.cuda, "Stream", streams.Stream))
        stack.enter_context(patch.object(torch.cuda, "current_stream", streams.current_stream))
        stack.enter_context(patch.object(torch.cuda, "stream", streams.stream))
        stack.enter_context(patch.object(torch.cuda, "synchronize", streams.synchronize))
        stack.enter_context(FakeTensorMode())
        stack.enter_context(observer)
        params = [torch.empty(end - start, dtype=p.dtype, device="cuda")
                  for p, start, end in shards]
        if not params:
            return [], [], 0.0
        opt = optimizer_class(params, offload_fraction=offload_fraction, param_update_in_fp32=True,
                              overlap_cpu_optimizer_d2h_h2d=overlap, pin_cpu_grads=pin_cpu_grads,
                              pin_cpu_params=pin_cpu_params, lr=1e-5, betas=(0.9, 0.98), weight_decay=.1, fused=True,
                              cpu_optimizer_cls=torch.optim.AdamW,
                              gpu_optimizer_cls=gpu_optimizer)
        if trace is not None:
            trace.append(("host_elements", sum(p.numel() for p in opt.cpu_copys_map_gpu_param)))
        if hasattr(cost, "set_host_elements"):
            cost.set_host_elements(sum(p.numel() for p in opt.cpu_copys_map_gpu_param))
        for p, (original, _, _) in zip(params, shards, strict=True):
            if getattr(original, gradient_attr) is None:
                continue
            if gradient_dtype is None:
                p.grad = torch.empty_like(p)
            else:
                p.decoupled_grad = torch.empty_like(p, dtype=gradient_dtype)
        # First update materializes optimizer state. Record the steady-state update.
        opt.step()
        copies.clear()
        updates.clear()
        step_copy_counts["h2d_fp32"] = 0
        step_copy_counts["d2h_fp32"] = 0
        recording = True
        start = streams.synchronized_us()
        streams.host_us = start
        if step_peak is None:
            opt.step()
        else:
            from torch.distributed._tools.mem_tracker import MemTracker
            tracker = MemTracker()
            for p in params:
                tracker.track_external(p, p.grad, getattr(p, "decoupled_grad", None))
            for p in opt.param_to_inner_param.values():
                tracker.track_external(p, p.grad)
            for sub in opt.sub_optimizers:
                tracker.track_external(sub)
            before = tracker.get_tracker_snapshot()
            with tracker:
                opt.step()
            after = tracker.get_tracker_snapshot()
            for dev, row in tracker.get_tracker_snapshot("peak").items():
                initial = before.get(dev, {}).get("Total", 0)
                step_peak[dev.type] = dict(extra_peak_bytes=max(row["Total"], staging_peak.get(dev, 0)) - initial,
                                           live_change_bytes=after[dev]["Total"] - initial)
        if storage_breakdown is not None:
            storage_breakdown.update(hybrid_storage(opt, params))
        if placement_info is not None:
            cpu_masters = list(opt.cpu_copys_map_gpu_param.keys())
            total_elements = sum(p.numel() for p in params)
            cpu_elements = sum(p.numel() for p in cpu_masters)
            cpu_group_counts = [
                len(group["params"])
                for sub in opt.cpu_optimizers
                for group in sub.param_groups
                if group["params"]
            ]
            cpu_batch_numels = [
                sum(p.numel() for group in sub.param_groups for p in group["params"])
                for sub in opt.cpu_optimizers
            ]
            batched = (
                bool(cpu_group_counts)
                and any(c > 1 for c in cpu_group_counts)
                and sorted(cpu_batch_numels)[len(cpu_batch_numels) // 2] >= 12 * 1024 * 1024
            )
            grad_slots = [s for s in (getattr(opt, "_grad_slots", ()) or getattr(opt, "_d2h_slots", ())) if s is not None]
            h2d_slots = [s for s in getattr(opt, "_h2d_slots", ()) if s is not None]
            grad_tensors = grad_slots or [t for t in getattr(opt, "cpu_copy_map_grad", {}).values() if t.numel() > 0]
            cpu_state_tensors = [
                t for sub in opt.cpu_optimizers
                for state in sub.state.values()
                for t in state.values()
                if torch.is_tensor(t) and t.device.type == "cpu" and t.numel() > 1
            ]
            cpu_update_elems = sum(n for dev, n in updates if dev == "cpu")
            cuda_update_elems = sum(n for dev, n in updates if dev == "cuda")
            h2d_fp32_elems = step_copy_counts["h2d_fp32"]
            d2h_fp32_elems = step_copy_counts["d2h_fp32"]
            is_streamed = (
                cpu_elements > 0
                and cpu_update_elems == 0
                and cuda_update_elems == total_elements
                and h2d_fp32_elems >= 3 * cpu_elements
                and d2h_fp32_elems >= 3 * cpu_elements
            )
            update_mode = "streamed_cuda_adam" if is_streamed else "cpu_adam"
            streamed_depth = (
                infer_streamed_depth(trace) if (is_streamed and trace is not None)
                else (min(len(opt.cpu_optimizers), len(grad_slots) or 1) if is_streamed else 0)
            )
            mod_threads = getattr(sys.modules.get(opt.__class__.__module__), "_observed_cpu_threads", None) or []
            observed_cpu_threads = max(mod_threads) if mod_threads else 1
            pinned_h2d_staged = bool(h2d_slots) and all(observer.is_pinned_tensor(s) for s in h2d_slots)
            placement_info.clear()
            placement_info.update(
                total_elements=total_elements,
                cpu_elements=cpu_elements,
                gpu_elements=total_elements - cpu_elements,
                actual_fraction=cpu_elements / total_elements if total_elements else 0.0,
                pin_fp32_master=(
                    (all(observer.is_pinned_tensor(m) for m in cpu_masters) or pinned_h2d_staged)
                    if cpu_masters else bool(pin_cpu_params)
                ),
                pin_host_state=(
                    all(observer.is_pinned_tensor(t) for t in (*cpu_masters, *cpu_state_tensors))
                    if cpu_masters else bool(pin_cpu_params)
                ),
                pin_cpu_grads_observed=(
                    all(observer.is_pinned_tensor(g) for g in grad_tensors)
                    if grad_tensors else bool(pin_cpu_grads)
                ),
                batched_16m=batched,
                num_cpu_optimizers=len(opt.cpu_optimizers),
                grad_slots=len(grad_slots),
                observed_cpu_threads=observed_cpu_threads,
                update_mode=update_mode,
                streamed_depth=streamed_depth,
                h2d_fp32_elements=h2d_fp32_elems,
                d2h_fp32_elements=d2h_fp32_elems,
                max_scratch_bytes=(
                    step_peak.get("cuda", {}).get("extra_peak_bytes", 0)
                    if step_peak is not None else 0
                ),
            )
    elapsed = streams.synchronized_us() - start
    if host_breakdown is not None:
        host_breakdown["wait"] = elapsed - sum(host_breakdown.values())
    return copies, updates, elapsed


def hybrid_storage(opt, params):
    """Live tensor storage after an update, excluding externally owned weights and gradients."""
    seen = set()
    bytes_by_device = {"cpu": {}, "cuda": {}}

    def observe(tensor, role=None):
        if tensor is None:
            return
        storage = tensor.untyped_storage()
        if storage._cdata in seen:
            return
        seen.add(storage._cdata)
        if role is not None:
            totals = bytes_by_device[tensor.device.type]
            totals[role] = totals.get(role, 0) + storage.nbytes()

    for p in params:
        observe(p)
        observe(p.grad)
        observe(getattr(p, "decoupled_grad", None))
    for p in opt.param_to_inner_param.values():
        observe(p, "master")
        observe(p.grad, "gradient")
    for sub in opt.sub_optimizers:
        for state in sub.state.values():
            for name, tensor in state.items():
                if torch.is_tensor(tensor):
                    observe(tensor, name)
    return bytes_by_device


def step_device_shards(shards, gradient_dtype, moment_dtype, *, store_param_remainders=False, gradient_attr="grad"):
    """Run TE's precision-aware optimizer, intercepting only its fused CUDA launches."""
    from unittest.mock import patch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from transformer_engine.pytorch.optimizers import FusedAdam

    launches = []
    def record(func, overflow, lists, *args):
        launches.append(tuple(t.numel() for t in lists[0]))
    with FakeTensorMode(), patch(f"{FusedAdam.__module__}.multi_tensor_applier", record):
        ps = [torch.empty(end-start, dtype=p.dtype, device="cuda", requires_grad=True)
              for p, start, end in shards if getattr(p, gradient_attr) is not None]
        if not ps:
            return [], {}
        opt = FusedAdam(ps, lr=1e-5, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.1, adam_w_mode=True,
                        exp_avg_dtype=moment_dtype, exp_avg_sq_dtype=moment_dtype, master_weights=True,
                        master_weight_dtype=torch.float32, use_decoupled_grad=True,
                        store_param_remainders=store_param_remainders)
        for p in ps:
            p.decoupled_grad = torch.empty_like(p, dtype=gradient_dtype)
        opt.step()
        state_bytes = {}
        for p in ps:
            for key, value in opt.state[p].items():
                if torch.is_tensor(value):
                    state_bytes[key] = state_bytes.get(key, 0) + value.nbytes
    return launches, state_bytes
