"""Run fixed-size, CP=1 SGLang DP collectives on CPU process groups."""
import __future__
import ast
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist


class CollectiveClock:
    """Accumulate synchronous collectives issued by one rank on one graph stream."""
    def __init__(self, net_us):
        self.net_us = net_us
        self.elapsed_us = 0.0

    def __call__(self, op, group, nbytes):
        ranks = dist.get_process_group_ranks(group)
        self.elapsed_us += self.net_us(op, nbytes, ranks)


class CpuGroup:
    def __init__(self, group, observe):
        self.group = group
        self.observe = observe

    def reduce_scatter_tensor(self, output, input):
        self.observe("reduce_scatter", self.group, input.numel() * input.element_size())
        # SGLang permits output to alias part of input. Gloo needs separate storage.
        dist.reduce_scatter_tensor(output, input.contiguous().clone(), group=self.group)

    def all_gather_into_tensor(self, output, input):
        self.observe("all_gather", self.group, output.numel() * output.element_size())
        dist.all_gather_into_tensor(output, input.contiguous(), group=self.group)


def fixed_dp_worker(root, parallel):
    path = Path(root) / "layers/dp_attention.py"
    names = {"dp_gather_partial", "dp_gather_replicate", "_dp_gather",
             "_dp_gather_via_all_gather", "dp_reduce_scatter_tensor"}
    nodes = [n for n in ast.parse(path.read_bytes()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != names:
        raise ValueError("Incompatible SGLang DP worker")
    context = dict(torch=torch, get_parallel=lambda: parallel,
                   _note_dp_gather_in_prefill_graph=lambda: None,
                   is_dp_gatherv_active=lambda: False, world_dp_gather_enabled=lambda: False)
    exec(compile(ast.Module(nodes, type_ignores=[]), str(path), "exec",
                 flags=__future__.annotations.compiler_flag), context)
    return SimpleNamespace(gather_partial=context["dp_gather_partial"],
                           gather_replicate=context["dp_gather_replicate"],
                           reduce_scatter=context["dp_reduce_scatter_tensor"])
