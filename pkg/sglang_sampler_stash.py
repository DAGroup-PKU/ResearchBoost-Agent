"""Replay the submitted scheduler's decision to expose its output-token relay to sampling."""
import ast
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch


@lru_cache(maxsize=8)
def stash_branch(path):
    classes = [node for node in ast.parse(path.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == "Scheduler"]
    method, = [node for cls in classes for node in cls.body
               if isinstance(node, ast.FunctionDef) and node.name == "run_batch"]
    branches = [node for node in ast.walk(method) if isinstance(node, ast.If) and any(
        isinstance(line, ast.Assign) and len(line.targets) == 1 and ast.unparse(line.targets[0]) == "batch._fused_stash_buf"
        and ast.unparse(line.value) == "self.future_map.output_tokens_buf" for line in node.body)]
    if not branches and "_fused_stash_buf" not in ast.unparse(method):
        return None
    branch, = branches
    return compile(ast.Module(body=[branch], type_ignores=[]), str(path), "exec")


def bind_stash(batch, capacity):
    import os
    import sglang
    from sglang.srt.environ import envs
    from sglang.srt.managers import overlap_utils as overlap
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from unittest.mock import patch

    branch = stash_branch(Path(sglang.__file__).parent / "srt/managers/scheduler.py")
    if branch is None:
        return
    if capacity < batch.batch_size:
        raise ValueError("Request-token pool is too small for this decode")
    algo = SpeculativeAlgorithm.NONE
    pool = SimpleNamespace(req_to_token=torch.empty((capacity+1, 1), dtype=torch.int32))
    with patch.object(overlap, "_is_cuda", False):
        future = overlap.FutureMap(torch.device("cuda"), algo, pool)
    request = SimpleNamespace(forward_mode=batch.forward_mode, is_prefill_only=batch.is_prefill_only,
                              spec_algorithm=algo, beam_tail=None, has_grammar=False)
    exec(branch, dict(os=os, envs=envs, torch=torch, batch=request, self=SimpleNamespace(future_map=future)))
    batch._fused_stash_buf = request._fused_stash_buf
    batch.req_pool_indices = torch.arange(1, batch.batch_size+1, dtype=torch.int64)
