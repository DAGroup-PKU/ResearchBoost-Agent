"""Observe free-memory inputs and pool capacities on a native eager diagnostic."""
import argparse
import ast
from functools import wraps
import json
import os
from pathlib import Path


def observe(configure):
    @wraps(configure)
    def wrapped(self, *, pre_model_load_memory):
        import torch
        from unittest.mock import patch
        from sglang.srt.mem_cache import kv_cache_configurator as module
        from sglang.srt.runtime_context import get_schedule
        native = module.get_available_gpu_memory
        queries = []
        def query(device, gpu_id, distributed=False, empty_cache=True, cpu_group=None, **kwargs):
            value = native(device, gpu_id, distributed=distributed, empty_cache=empty_cache, cpu_group=cpu_group, **kwargs)
            from capture_bs8_loading import snapshot
            queries.append(dict(distributed=distributed, free_gib=value, local=snapshot()))
            return value
        before = torch.cuda.memory_allocated()
        with patch.object(module, "get_available_gpu_memory", query):
            result = configure(self, pre_model_load_memory=pre_model_load_memory)
        rank = torch.distributed.get_rank()
        record = dict(rank=rank, preload_free_gib=pre_model_load_memory, queries=queries,
                      before_allocated=before, after_allocated=torch.cuda.memory_allocated(),
                      max_tokens=result.max_total_num_tokens, max_requests=result.max_running_requests,
                      mamba_slots=get_schedule().max_mamba_cache_size)
        (Path(os.environ["RBB_DIAGNOSTIC_DIR"]) / f"pool-rank{rank}.json").write_text(json.dumps(record))
        return result
    return wrapped


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    source = args.source.read_text()
    cls, = [n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "KVCacheConfigurator"]
    method, = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "configure"]
    if method.decorator_list:
        raise ValueError("Unexpected native configure decorators")
    lines = source.splitlines(keepends=True)
    lines.insert(method.lineno-1, "    from capture_bs8_pool import observe as _observe_pool\n    @_observe_pool\n")
    output = "".join(lines)
    compile(output, str(args.out), "exec")
    args.out.write_text(output)
