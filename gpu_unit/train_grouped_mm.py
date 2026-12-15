"""Validate CPU grouped GEMM and measure the three archived BF16 training GEMM geometries."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from megatron_grouped_mm import load_grouped_linear


class Deferred:
    def __init__(self):
        self.pending = []

    def delay_wgrad_compute(self):
        return True

    def put(self, inputs, fn):
        self.pending.append((inputs, fn))


def parity(path):
    spec = importlib.util.spec_from_file_location("original_grouped_linear", path)
    gpu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpu)
    cpu = load_grouped_linear(path)
    splits = [32, 0, 48, 16]
    rows, width, out = sum(splits), 128, 64
    x = torch.randn(rows, width).bfloat16()
    dy = torch.randn(rows, out).bfloat16()
    weights = torch.randn(len(splits), out, width).bfloat16()
    def run(module, device):
        layer = torch.nn.Module()
        layer.num_gemms = len(splits)
        layer.fuse_wgrad_accumulation = True
        layer.wgrad_store = Deferred()
        for i, w in enumerate(weights):
            p = torch.nn.Parameter(w.to(device))
            p.main_grad = torch.zeros_like(p, dtype=torch.float32)
            layer.register_parameter(f"weight{i}", p)
        inp = x.detach().to(device).requires_grad_()
        y = module.run_torch_grouped_mm_linear(layer, inp, splits)
        y.backward(dy.to(device))
        assert len(layer.wgrad_store.pending) == 1
        inputs, fn = layer.wgrad_store.pending.pop()
        fn(*inputs)
        return [v.detach().cpu().float() for v in (y, inp.grad, *(p.main_grad for p in layer.parameters()))]
    for ref, actual in zip(run(cpu, "cpu"), run(gpu, "cuda")):
        torch.testing.assert_close(actual, ref, atol=0.125, rtol=0.01)


def measure(rows, counts, k, n):
    assert sum(counts) == rows
    x, w, dy = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for shape in
                ((rows, k), (len(counts), n, k), (rows, n))]
    offs = torch.tensor(counts, device="cuda").cumsum(0).int()
    results = []
    for op, left, right in (("forward", x, w.transpose(1, 2)), ("dgrad", dy, w), ("wgrad", dy.T, x)):
        torch._grouped_mm(left, right, offs=offs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            torch._grouped_mm(left, right, offs=offs)
        times = []
        for _ in range(9):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) * 1000)
        results.append(dict(op=op, counts=counts, k=k, n=n, median_us=statistics.median(times), samples_us=times))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--geometry-dir", type=Path, help="Rank-local expert counts from the CPU workload")
    parser.add_argument("--output-dir", type=Path, help="Write one atomic calibration shard per torchrun worker")
    args = parser.parse_args()
    rank, workers = 0, 1
    if args.output_dir is not None:
        rank, workers = int(os.environ["LOCAL_RANK"]), int(os.environ["LOCAL_WORLD_SIZE"])
        torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    torch.manual_seed(122)
    parity(args.source)
    results = []
    if args.geometry_dir:
        files = sorted(args.geometry_dir.glob("rank-*.json"))
        if not files:
            raise ValueError("Empty grouped-GEMM calibration workload")
        layouts = sorted({tuple(c) for f in files for c in json.loads(f.read_text())})
        if any(len(c) != 32 or min(c) < 0 or sum(c) == 0 for c in layouts):
            raise ValueError("Invalid routed expert counts")
    else:
        layouts = [[tokens // 32] * 32 for tokens in (65536, 131072)]
    for counts in layouts[rank::workers]:
        tokens = sum(counts)
        for k,n in ((3072, 2048), (1024, 3072)):
            results.extend(measure(tokens, counts, k, n))
    record = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), entries=results)
    if args.output_dir is None:
        print(json.dumps(record))
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out = args.output_dir / f"rank-{rank}.json"
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(record, rank=rank, workers=workers)))
        tmp.replace(out)
