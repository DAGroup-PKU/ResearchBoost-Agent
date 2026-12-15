"""Exercise the archived worker's BF16 EP call sites on CPU.

Point this test at the historical SGLang submission tar on its own machine.
Only the normal and low-latency core methods are loaded. Boot flags, recorder and buffer
lookup are supplied by this fixture. This tests the call ABI, not the worker
bootstrap, numerical GPU parity, or the duration model.
"""
from contextlib import nullcontext
import ast
import __future__
from pathlib import Path
import os
import sys
import tarfile
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from ep_reference import ReferenceBuffer


def load_methods(archive, classname):
    suffix = "python/sglang/srt/layers/moe/token_dispatcher/deepep.py"
    with tarfile.open(archive) as files:
        matches = [member for member in files if member.isfile() and member.name.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError("Expected one historical dispatcher source")
        module = ast.parse(files.extractfile(matches[0]).read())
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef)
               and node.name == classname)
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)
               and node.name in {"_dispatch_core", "_combine_core"}]
    assert len(methods) == 2
    class Config:
        @staticmethod
        def get_instance():
            return SimpleNamespace(normal_dispatch_config=None, normal_combine_config=None)
    recorder = SimpleNamespace(on_deepep_dispatch_normal=lambda *a, **kw: None)
    context = dict(nullcontext=nullcontext, torch=torch, _is_npu=False, DeepEPConfig=Config,
                   deep_gemm_wrapper=SimpleNamespace(ENABLE_JIT_DEEPGEMM=True),
                   get_global_expert_distribution_recorder=lambda: recorder,
                   _deepep_precompile_tp_barrier=lambda: None)
    exec(compile(ast.Module(methods, type_ignores=[]), suffix, "exec", flags=__future__.annotations.compiler_flag), context)
    return context["_dispatch_core"], context["_combine_core"]


def run_rank(rank, rendezvous, archive):
    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=2)
    try:
        dispatch, combine = load_methods(archive, "_DeepEPDispatcherImplNormal")
        buf = ReferenceBuffer(dist.group.WORLD, [0, 1])
        state = SimpleNamespace(num_experts=4, async_finish=True, _get_buffer=lambda: buf,
                                _get_quantization_kwargs=lambda _: {})
        ids = torch.tensor([[1, 3], [0, 1]]) if rank == 0 else torch.tensor([[3, -1]])
        weights = torch.full(ids.shape, 0.5)
        x = torch.arange(len(ids) * 4).reshape(-1, 4).to(torch.bfloat16) + rank + 1
        rx, local, rw, counts, event = dispatch(state, x, ids, weights, None)
        event.current_stream_wait()
        assert all(count == 128 for count in counts if count)
        y = rx * ((local + 2 * rank + 1) * rw).sum(1, keepdim=True)
        out, event = combine(state, y, None)
        event.current_stream_wait()
        expected = x * ((ids + 1) * weights).sum(1, keepdim=True)
        torch.testing.assert_close(out, expected)
        dispatch, combine = load_methods(archive, "_DeepEPDispatcherImplLowLatency")
        state = SimpleNamespace(num_experts=4, num_max_dispatch_tokens_per_rank=4,
                                use_fp8=False, use_nvfp4=False, quant_config={},
                                return_recv_hook=True, _get_buffer=lambda: buf,
                                overlap_args=None, meta_overlap_args=None,
                                _get_npu_mxfp_quantization_kwargs=lambda _: {})
        packed, counts, _, hook = dispatch(state, x, ids, weights)
        hook()
        for expert in range(2):
            packed[expert, :counts[expert]] *= 2 * rank + expert + 1
        out, _, hook = combine(state, packed, ids, weights)
        hook()
        assert state.handle is None
        torch.testing.assert_close(out.float(), expected.float())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        mp.spawn(run_rank, args=(os.path.join(root, "store"), sys.argv[1]), nprocs=2)
    print("Archived normal and low-latency dispatch/combine methods matched direct weighted output.")
