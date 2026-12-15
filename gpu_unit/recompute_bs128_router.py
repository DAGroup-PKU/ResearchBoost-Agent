"""Recompute the router linear operation from native MoE inputs and checkpoint weights on CPU."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from safetensors import safe_open


def measure(capture, model, steps, rank, threads):
    torch.set_num_threads(threads)
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    weights = {}
    results = []
    for step in range(steps):
        batch = torch.load(capture / f"router-step{step}-{rank}.pt", weights_only=True, map_location="cpu")
        for layer, hidden in batch["layer_hidden"].items():
            key = f"model.language_model.layers.{layer}.mlp.gate.weight"
            if layer not in weights:
                with safe_open(model / index[key], framework="pt", device="cpu") as f:
                    weights[layer] = f.get_tensor(key)
            weight = weights[layer]
            expected = batch["scores"][layer]
            start = perf_counter()
            output = torch.nn.functional.linear(hidden, weight)
            duration = perf_counter() - start
            if output.shape != expected.shape or not torch.isfinite(output).all():
                raise ValueError("Invalid computed router output")
            delta = output.float() - expected.float()
            # Compare the expert boundary without assuming CUDA and CPU break score ties alike.
            ids = batch["selected"][layer]
            boundary = output.topk(ids.shape[-1]).values[:, -1:]
            inadmissible = output.gather(1, ids) < boundary
            results.append(dict(step=step, layer=layer, rows=len(hidden),
                                elapsed_ms=duration * 1000, score_dtype=str(expected.dtype),
                                score_rows_differ=int(delta.ne(0).any(1).sum()),
                                rms=float(delta.square().mean().sqrt()), max_abs=float(delta.abs().max()),
                                inconsistent_topk_rows=int(inadmissible.any(1).sum())))
    return dict(rank=rank, threads=threads, measurements=results,
                median_router_ms=median(r["elapsed_ms"] for r in results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("rank", choices=("global", "rank0"))
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    print(json.dumps(measure(a.capture, a.model, a.steps, a.rank, a.threads), allow_nan=False))
