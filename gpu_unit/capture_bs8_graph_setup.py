"""Observe the submitted model immediately after its native graph preparation returns."""
import argparse
import ast
import json
import os
from pathlib import Path


def layer_setup(model):
    layers = []
    for layer in model.layers:
        attn = getattr(layer, "linear_attn", layer)
        boundary = getattr(layer, "ffn_boundary", None)
        fusion = getattr(boundary, "fusions", None)
        experts = layer.mlp.experts
        layers.append(dict(attn_direct=bool(getattr(attn, "_allow_nvls_direct_ar", False)),
                           moe_direct=bool(getattr(layer.mlp, "_allow_nvls_direct_ar", False)),
                           fp32_handoff=bool(getattr(layer.mlp, "_allow_fp32_ar_handoff", False)),
                           boundary=type(fusion).__name__,
                           final_norm_eps=getattr(fusion, "final_norm_eps", None),
                           backup_weights=getattr(experts, "_w2_ep8_backup", None) is not None))
    return layers


def record(model):
    import torch.distributed as dist
    path = Path(os.environ["RBB_GRAPH_SETUP_DIR"]) / f"setup-rank{dist.get_rank()}.jsonl"
    with path.open("a") as dest:
        print(json.dumps(layer_setup(model)), file=dest)


def instrument(source):
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    matches = [method for cls in tree.body if isinstance(cls, ast.ClassDef)
               and cls.name == "Qwen3_5ForCausalLM" for method in cls.body
               if isinstance(method, ast.FunctionDef) and method.name == "prepare_before_cuda_graph_capture"]
    if len(matches) != 1:
        raise ValueError("Expected one decoder graph preparation method")
    method, = matches
    if any(isinstance(node, ast.Return) for node in ast.walk(method)):
        raise ValueError("Graph preparation has an early return outside the observation point")
    position = method.end_lineno
    lines.insert(position, "\n        from capture_bs8_graph_setup import record\n        record(self)\n")
    result = "".join(lines)
    compile(result, "<instrumented-graph-setup>", "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(instrument(args.source.read_text()))
