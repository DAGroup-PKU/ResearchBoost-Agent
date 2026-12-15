"""CPU execution of placement and BF16 parameter registration from a pinned SRT tree."""
import __future__
import ast
from pathlib import Path
import random
from types import SimpleNamespace

import torch


def _load(path, names, namespace, owner=None):
    tree = ast.parse(path.read_bytes())
    if owner:
        tree = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                    and node.name == owner)
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in names]
    if {node.name for node in selected} != set(names):
        raise ValueError(f"Incompatible SRT source at {path}")
    exec(compile(ast.Module(selected, type_ignores=[]), str(path), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)


class ExpertWorker:
    def __init__(self, srt_root, ep_size, nodes, prefer_same_node):
        if nodes < 1 or ep_size < nodes or ep_size % nodes:
            raise ValueError("Expected equal ranks per node")
        root = Path(srt_root)
        self.ep_size = ep_size
        parallel = SimpleNamespace(ep_size=ep_size, nnodes=nodes)
        ctx = dict(torch=torch, random=random, get_parallel=lambda: parallel,
                   _prefer_same_node_experts=lambda: prefer_same_node)
        _load(root / "eplb/expert_location.py", [
            "compute_logical_to_rank_dispatch_physical_map", "_logical_to_all_physical_raw",
            "_find_nearest_expert", "_compute_gpu_id_of_physical_expert",
            "_compute_node_id_of_physical_expert", "_fair_choices"], ctx)
        _load(root / "eplb/expert_location_dispatch.py", [
            "topk_ids_logical_to_physical", "_topk_ids_logical_to_physical_static",
            "_topk_ids_logical_to_physical_dynamic",
            "_topk_ids_logical_to_physical_probability"], ctx)
        self.rank_map = ctx["compute_logical_to_rank_dispatch_physical_map"]
        self.route = ctx["topk_ids_logical_to_physical"]
        ctx = dict(torch=torch, _use_xpu_moe_ld_padding=lambda _: False,
                   set_weight_attrs=lambda parameter, attrs: vars(parameter).update(attrs))
        _load(root / "layers/quantization/unquant.py", ["create_weights"], ctx,
              owner="UnquantizedFusedMoEMethod")
        self._weights = ctx["create_weights"]

    def layer_weights(self, local_experts, hidden, intermediate, dtype=torch.bfloat16):
        layer = torch.nn.Module()
        layer.moe_runner_config = SimpleNamespace(is_gated=True)
        with torch.device("meta"):
            self._weights(SimpleNamespace(use_triton_kernels=False), layer, local_experts,
                          hidden, intermediate, dtype)
        return layer
