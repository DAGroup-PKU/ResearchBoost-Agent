"""Observe the archived fused-store implementation selected for one batch."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch


@contextmanager
def instrument_store(rope, observe, *, emulate):
    original = rope.fused_qk_gemma_rmsnorm_rope_gate_fp8_kv
    def store(q, k, v, kc, vc, loc, qw, kw, cache, pos, eps, heads, kv_heads, dim, rotary, **kwargs):
        geometry = (len(q), heads, kv_heads, dim, rotary, pos.ndim, str(pos.dtype), str(loc.dtype),
                    str(q.dtype), str(cache.dtype), q.stride(0), k.stride(0), v.stride(0),
                    kc.stride(0), vc.stride(0))
        native_jit = rope._jit_hopper_qk_rmsnorm_rope_gate_fp8_kv_module
        native_triton = rope._fused_qk_rmsnorm_rope_gate_fp8_kv_kernel
        def launch_cuda(*args):
            observe("cuda_pdl", geometry, loc)
            if not emulate:
                native_jit().run(*args)
        class Triton:
            def __getitem__(self, grid):
                def launch(*args, **kw):
                    observe("triton_pdl" if kw["ENABLE_PDL"] else "triton", geometry, loc)
                    if not emulate:
                        native_triton[grid](*args, **kw)
                return launch
        with patch.object(rope, "_jit_hopper_qk_rmsnorm_rope_gate_fp8_kv_module",
                          return_value=SimpleNamespace(run=launch_cuda)), \
             patch.object(rope, "_fused_qk_rmsnorm_rope_gate_fp8_kv_kernel", Triton()):
            return original(q, k, v, kc, vc, loc, qw, kw, cache, pos, eps, heads, kv_heads, dim, rotary, **kwargs)
    with patch.object(rope, "fused_qk_gemma_rmsnorm_rope_gate_fp8_kv", store):
        yield
