"""Execute the sampler portion of the submitted CUDA graph builder on shape-only device buffers."""
import ast
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


@lru_cache(maxsize=8)
def graph_blocks(path):
    cls, = [node for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.ClassDef) and node.name == "DecodeCudaGraphRunner"]
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    init = [stmt for stmt in methods["__init__"].body if isinstance(stmt, ast.If) and any(
        isinstance(item, ast.Assign) and any(ast.unparse(t) == "self._ig_enabled" for t in item.targets)
        for item in ast.walk(stmt))]
    capture = [stmt for stmt in ast.walk(methods["capture_one_shape"]) if isinstance(stmt, ast.If)
               and "self._ig_enabled" in ast.unparse(stmt.test)
               and any(isinstance(item, ast.Call) and ast.unparse(item.func) == "self._ig_captured_keys.add"
                       for item in ast.walk(stmt))]
    replay = [stmt for stmt in ast.walk(methods["load_batch"]) if isinstance(stmt, ast.Assign)
              and any(ast.unparse(t) == "_can_ig" for t in stmt.targets)]
    if not init and not capture and not replay:
        return None
    setup, = init
    tail, = capture
    select, = replay
    return tuple(compile(ast.Module(body=[stmt], type_ignores=[]), str(path), "exec") for stmt in (setup, tail, select))


def capture_sampler(output, batch, runner, server):
    from sglang.srt.model_executor.runner import decode_cuda_graph_runner as native
    from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel, get_spec

    blocks = graph_blocks(Path(native.__file__))
    if blocks is None:
        return False, False
    graph = SimpleNamespace(model_runner=runner, _ig_enabled=False, _ig_captured_keys=set(),
                            pp_size=get_parallel().pp_size, enable_pdmux=get_disagg().enable_pdmux,
                            enable_two_batch_overlap=get_exec().overlap.enable_two_batch_overlap,
                            is_dllm=native.DllmConfig.from_server_args(server) is not None,
                            captured_req_width=runner.decode_num_tokens_per_req(
                                num_draft_tokens=get_spec().speculative_num_draft_tokens),
                            ragged_verify_mode=False)
    bs = batch.batch_size
    scope = dict(vars(native), self=graph, out=output, bs=bs, shape_key=bs, forward_batch=batch)
    with patch.object(torch.cuda, "current_device", return_value=0):
        exec(blocks[0], scope)
        # The archived predicate reads only alignment. Simulated CUDA allocations have
        # an aligned base; tensor views preserve their byte offset from that base.
        logits = output.next_token_logits
        with patch.object(logits, "data_ptr", lambda: 256 + logits.storage_offset() * logits.element_size()):
            exec(blocks[1], scope)
    scope.update(_si=batch.sampling_info, _ig_key=bs)
    exec(blocks[2], scope)
    return bs in graph._ig_captured_keys, bool(scope["_can_ig"])
