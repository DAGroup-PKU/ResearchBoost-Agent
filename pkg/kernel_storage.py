"""Record/replay the saved storage of a device autograd operation on meta tensors."""
import torch


def tensor_spec(tensor):
    return dict(shape=list(tensor.shape), stride=list(tensor.stride()), offset=tensor.storage_offset(),
                dtype=str(tensor.dtype).removeprefix("torch."), nbytes=tensor.untyped_storage().nbytes())


def record(operator, inputs):
    keys = {}
    stores = []
    saved = []
    def identify(tensor):
        key = tensor.untyped_storage()._cdata
        if key not in keys:
            keys[key] = len(stores)
            stores.append(tensor.untyped_storage())
        return keys[key]
    def describe(tensor):
        return dict(store=identify(tensor), **tensor_spec(tensor))
    arguments = [describe(t) for t in inputs]
    def pack(t):
        saved.append(describe(t))
        return t.detach()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        output = operator(*inputs)
    return output, dict(inputs=arguments, output=describe(output), saved=saved)


def profile_peak(operator, inputs):
    """Measure isolated forward and backward allocation high-water marks on the active device."""
    args = tuple(t if t.is_leaf else t.detach().requires_grad_(t.requires_grad) for t in inputs)
    device = args[0].device
    if device.type != "cuda" or any(t.device != device for t in args):
        raise ValueError("Allocation profiles require single-device CUDA operands")
    torch.cuda.synchronize(device)
    start = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    output = operator(*args)
    torch.cuda.synchronize(device)
    forward = torch.cuda.max_memory_allocated(device) - start
    incoming = torch.ones_like(output)
    torch.cuda.synchronize(device)
    start = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    grads = torch.autograd.grad(output, [t for t in args if t.requires_grad], incoming, allow_unused=True)
    torch.cuda.synchronize(device)
    backward = torch.cuda.max_memory_allocated(device) - start
    return dict(forward=forward, backward=backward)


def _validate_inputs(profile, args, *, buffer_views=()):
    if len(args) != len(profile["inputs"]):
        raise ValueError("Wrong number of kernel arguments")
    stores = {}
    origins = {}
    regions = {}
    for index, (arg, desc) in enumerate(zip(args, profile["inputs"])):
        spec = tensor_spec(arg)
        fields = ("shape", "stride", "dtype") if index in buffer_views else tuple(spec)
        if arg.device.type != "meta" or any(spec[k] != desc[k] for k in fields):
            raise ValueError(f"Kernel input geometry was not calibrated: {spec} vs {desc}")
        key = desc["store"]
        storage = arg.untyped_storage()
        # DDP packs previously independent parameter storages into one flat buffer.
        origin = (arg.storage_offset() - desc["offset"]) * arg.element_size()
        end = origin + desc["nbytes"]
        if origin < 0 or end > storage.nbytes():
            raise ValueError("Calibrated storage extends outside the buffer")
        if key in stores and (stores[key]._cdata != storage._cdata or origins[key] != origin):
            raise ValueError("Kernel input alias mismatch")
        if key not in stores:
            for start, stop in regions.setdefault(storage._cdata, []):
                if start < end and origin < stop:
                    raise ValueError("Kernel inputs unexpectedly overlap")
            regions[storage._cdata].append((origin, end))
        origins[key] = origin
        stores[key] = storage
    return stores, origins


def matches_profile(profile, inputs, *, buffer_views=()) -> bool:
    """Return True iff replay(profile, inputs, buffer_views=buffer_views) would accept inputs."""
    try:
        _validate_inputs(profile, inputs, buffer_views=buffer_views)
    except ValueError:
        return False
    return True


def replay(profile, inputs, *, buffer_views=()):
    """One shape-only output. Caller owns the numerical implementation."""
    def peak_workspace(phase):
        # The measured delta includes outputs and saved tensors. Place the peak before
        # materializing those storages so their subsequent lifetimes are counted once.
        if "peak_delta_bytes" in profile:
            torch.empty(profile["peak_delta_bytes"][phase], dtype=torch.uint8, device="meta")

    class Kernel(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *args):
            stores, origins = _validate_inputs(profile, args, buffer_views=buffer_views)
            peak_workspace("forward")
            def view(desc):
                key = desc["store"]
                if key not in stores:
                    stores[key] = torch.empty(desc["nbytes"], dtype=torch.uint8, device="meta").untyped_storage()
                tensor = torch.empty(0, dtype=getattr(torch, desc["dtype"]), device="meta")
                offset, remainder = divmod(origins.get(key, 0), tensor.element_size())
                if remainder:
                    raise ValueError("Buffer origin is misaligned for the saved dtype")
                return tensor.set_(stores[key], desc["offset"] + offset, desc["shape"], desc["stride"])
            ctx.save_for_backward(*(view(d) for d in profile["saved"]))
            ctx.input_specs = [(a.shape, a.dtype) for a in args]
            return view(profile["output"])

        @staticmethod
        def backward(ctx, grad):
            # Unpack so checkpoint hooks restore discarded storage at the original lifetime.
            _ = ctx.saved_tensors
            peak_workspace("backward")
            return tuple(torch.empty(shape, device="meta", dtype=dtype) if need else None
                         for (shape,dtype), need in zip(ctx.input_specs, ctx.needs_input_grad))
    return Kernel.apply(*inputs)
