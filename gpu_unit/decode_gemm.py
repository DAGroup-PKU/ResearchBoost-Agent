"""Measure BF16 linear projection under CUDA graph replay for selected (M,K,N) shapes."""
import argparse
import json
import math
import statistics

import torch


def measure(m, k, n, launches=12, weight_window_bytes=0):
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    copies = max(1, math.ceil(weight_window_bytes / (2 * n * k)))
    weights = torch.randn(copies, n, k, device="cuda", dtype=torch.bfloat16).unbind()
    launches = math.ceil(launches / copies) * copies
    out = torch.empty(m, n, device="cuda", dtype=x.dtype)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            torch.mm(x, weights[0].T, out=out)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for i in range(launches):
                torch.mm(x, weights[i % copies].T, out=out)
        graph.replay()
        times = []
        for _ in range(11):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(stream)
            graph.replay()
            end.record(stream)
            end.synchronize()
            times.append(start.elapsed_time(end)*1000 / launches)
    return {"m": m, "k": k, "n": n, "median_us": statistics.median(times),
            "samples_us": times, "distinct_weights": copies, "launches": launches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", nargs=3, type=int, action="append", required=True)
    parser.add_argument("--weight-window-mib", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(35)
    props = torch.cuda.get_device_properties(0)
    print(json.dumps({"device": props.name, "capability": [props.major, props.minor],
                      "sm_count": props.multi_processor_count, "memory_bytes": props.total_memory,
                      "torch": str(torch.__version__), "cuda": torch.version.cuda,
                      "weight_window_mib": args.weight_window_mib,
                      "entries": [measure(*s, weight_window_bytes=args.weight_window_mib << 20) for s in args.shape]}, indent=2))
