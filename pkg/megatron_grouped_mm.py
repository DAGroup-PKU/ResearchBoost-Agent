"""CPU device primitive for the archived Megatron BF16 grouped linear forward and backward."""
import gzip
import importlib.util
import json
from pathlib import Path

import torch


def measured_grouped_gemms(path=None):
    if path is None:
        data = Path(__file__).resolve().parents[1] / "gpu_unit/data"
        return (measured_grouped_gemms(data / "train_grouped_mm_sm90.json")
                | measured_grouped_gemms(data / "train_grouped_routes_sm90.json.gz"))
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            profile = json.load(stream)
        return {(*signature, tuple(counts)): us for counts, times in profile["entries"]
                for signature, us in zip(profile["signatures"], times, strict=True)}
    if path.is_dir():
        shards = [json.loads(p.read_text()) for p in sorted(path.glob("rank-*.json"))]
        if (not shards or any(s["workers"] != len(shards) for s in shards)
                or {s["rank"] for s in shards} != set(range(len(shards)))):
            raise ValueError("Incomplete grouped GEMM calibration")
    else:
        shards = [json.loads(path.read_text())]
    return {(r["op"], r["k"], r["n"], tuple(r["counts"])): r["median_us"]
            for s in shards for r in s["entries"]}


def grouped_mm(left, right, *, offs):
    if left.ndim != 2 or right.ndim not in (2, 3) or offs.ndim != 1:
        raise ValueError("Unsupported grouped matrix dimensions")
    ends = offs.tolist()
    total = left.shape[0] if right.ndim == 3 else left.shape[1]
    if (not ends or ends[-1] != total or any(a > b for a, b in zip([0] + ends, ends))
            or (right.ndim == 3 and len(right) != len(ends))):
        raise ValueError("Invalid group boundaries")
    slices = [slice(start, end) for start, end in zip([0] + ends[:-1], ends)]
    if left.device.type == "meta":
        shape = (total, right.shape[-1]) if right.ndim == 3 else (len(ends), left.shape[0], right.shape[1])
        return left.new_empty(shape)
    if right.ndim == 3:
        return torch.cat([left[s] @ weight for s, weight in zip(slices, right)])
    return torch.stack([left[:, s] @ right[s] for s in slices])


def load_grouped_linear(source, observe=None):
    spec = importlib.util.spec_from_file_location("archived_torch_grouped_mm", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class DeviceTorch:
        def _grouped_mm(self, left, right, *, offs):
            if observe:
                ends = offs.tolist()
                counts = tuple(end - start for start, end in zip([0] + ends[:-1], ends))
                if right.ndim == 2:
                    op, k, n = "wgrad", right.shape[1], left.shape[0]
                elif right.stride(-1) == 1:
                    op, k, n = "dgrad", right.shape[2], right.shape[1]
                else:
                    op, k, n = "forward", right.shape[1], right.shape[2]
                observe(op, k, n, counts)
            return grouped_mm(left, right, offs=offs)

        def tensor(self, *args, **kwargs):
            # The archived wrapper builds cumulative routing offsets with this call.
            if torch.device(kwargs.get("device", "cpu")).type == "meta":
                kwargs["device"] = "cpu"
            return torch.tensor(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(torch, name)

    original_layout = module._get_contiguous_3d_layout
    def layout(tensors):
        if tensors[0].device.type != "meta":
            return original_layout(tensors)
        first = tensors[0]
        if not all(t.untyped_storage()._cdata == first.untyped_storage()._cdata and t.is_contiguous()
                   and t.shape == first.shape for t in tensors):
            return None, False
        size = first.numel()
        for order, base in ((1, first), (-1, tensors[-1])):
            if all(t.storage_offset() == first.storage_offset() + i * order * size for i, t in enumerate(tensors)):
                return base.as_strided((len(tensors), *base.shape), (size, *base.stride())), order < 0
        return None, False
    module._get_contiguous_3d_layout = layout
    module.torch = DeviceTorch()
    return module
