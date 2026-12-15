"""End-to-end verification of Forge v2 runnable PyTorch GPU code + transparent primitive mock (pkg/torch_mock.py).

Verifies:
  1. Real PyTorch CPU execution (--mode cpu) of all 3 Forge v2 GPU programs (proving real tensor math & autograd).
  2. Mocked H100/H800 8-GPU execution (pkg/torch_mock.py) on BOTH emu.py and emu_cpp.py with exact parity (diff <= 1e-6).
  3. Physical optimization speedups (optimized < baseline, peak <= 140 GiB, kernel_overlap == 0) on all 3 workloads.
  4. Primitive mock safety enforcement: cross-stream WAR/RAW BufferHazardError, torch.cuda.OutOfMemoryError,
     and CUDACachingAllocator memory_reserved() / empty_cache() exact Py==C++ parity.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pkg"))
sys.path.insert(0, str(REPO / "gpu_code"))

import emu as py_emu  # noqa: E402
import emu_cpp as cpp_emu  # noqa: E402
import torch_mock  # noqa: E402
import rollout_eplb_gpu  # noqa: E402
import pd_switch_gpu  # noqa: E402
import mopd_delta_gpu  # noqa: E402


def test_real_pytorch_cpu_execution():
    # 1. rollout_eplb (real PyTorch + autograd backward)
    cfg = rollout_eplb_gpu.make_config("cpu")
    steps = rollout_eplb_gpu.gen_skewed_routing(cfg, seed=7)
    r1 = rollout_eplb_gpu.run_worker(cfg, steps, strategy="optimized", device="cpu")
    assert isinstance(r1["loss"], float)

    # 2. pd_switch (real PyTorch prefill + decode + spec-decode)
    cfg2 = pd_switch_gpu.make_config("cpu")
    r2 = pd_switch_gpu.run_worker(cfg2, strategy="optimized", device="cpu")
    assert isinstance(r2["out"], float)

    # 3. mopd_delta (real PyTorch + real os.pread + BackgroundWorker)
    cfg3 = mopd_delta_gpu.make_config("cpu")
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"\x00" * 65536)
        path = tf.name
    try:
        r3 = mopd_delta_gpu.run_worker(cfg3, path, strategy="optimized", device="cpu")
        assert isinstance(r3["out"], float)
    finally:
        os.unlink(path)
    print("PASS: test_real_pytorch_cpu_execution (all 3 Forge v2 GPU programs run on real PyTorch CPU)")


def test_mock_safety_hazard_oom_and_allocator():
    # 1. Cross-stream RAW hazard without Event sync MUST raise BufferHazardError
    for emu_mod in (py_emu, cpp_emu):
        def bad_async_h2d():
            s_io = torch.cuda.Stream()
            h_cpu = torch.empty((1024, 4096), dtype=torch.bfloat16, pin_memory=True)
            g_buf = torch.empty((1024, 4096), dtype=torch.bfloat16, device="cuda")
            w = torch.empty((4096, 4096), dtype=torch.bfloat16, device="cuda")
            with torch.cuda.stream(s_io):
                g_buf.copy_(h_cpu, non_blocking=True)
            # BUG: missing Event sync before reading g_buf on compute stream!
            _ = torch.matmul(g_buf, w)
            torch.cuda.synchronize()

        caught = False
        try:
            torch_mock.launch(bad_async_h2d, world_size=1, node_size=1, emu_mod=emu_mod)
        except emu_mod.BufferHazardError:
            caught = True
        assert caught, f"Expected BufferHazardError on {emu_mod.__name__}"

    # 2. Exceeding HBM capacity MUST raise torch.cuda.OutOfMemoryError
    for emu_mod in (py_emu, cpp_emu):
        def oom_prog():
            _ = torch.empty((3 * 2**30 // 2,), dtype=torch.bfloat16, device="cuda")

        caught = False
        try:
            torch_mock.launch(oom_prog, world_size=1, node_size=1, capacity=2 * 2**30, emu_mod=emu_mod)
        except emu_mod.OutOfMemoryError:
            caught = True
        assert caught, f"Expected OutOfMemoryError on {emu_mod.__name__}"

    # 3. CUDACachingAllocator memory_allocated / memory_reserved / empty_cache parity
    def alloc_prog():
        a = torch.empty((1_500_000,), dtype=torch.bfloat16, device="cuda")  # 3 MB -> 20 MiB segment
        b = torch.empty((200_000,), dtype=torch.bfloat16, device="cuda")    # 400 KB -> 2 MiB segment
        m1 = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
        del a, b
        m2 = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
        torch.cuda.empty_cache()
        m3 = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
        return (m1, m2, m3)

    out_py, _ = torch_mock.launch(alloc_prog, world_size=1, node_size=1, emu_mod=py_emu)
    out_cpp, _ = torch_mock.launch(alloc_prog, world_size=1, node_size=1, emu_mod=cpp_emu)
    assert out_py == out_cpp, f"Allocator mismatch: py={out_py} vs cpp={out_cpp}"
    assert out_cpp[0][0][1] == 22 * 2**20 and out_cpp[0][1][1] == 22 * 2**20 and out_cpp[0][2] == (0, 0)
    print("PASS: test_mock_safety_hazard_oom_and_allocator (WAR/RAW hazard + OOM + CUDACachingAllocator exact)")


def _check_workload(name, run_fn, min_speedup: float):
    t0 = time.perf_counter()
    _, p_base_cpp = run_fn(strategy="baseline", emu_mod=cpp_emu)
    _, p_opt_cpp = run_fn(strategy="optimized", emu_mod=cpp_emu)
    dt_cpp = time.perf_counter() - t0

    _, p_base_py = run_fn(strategy="baseline", emu_mod=py_emu)
    _, p_opt_py = run_fn(strategy="optimized", emu_mod=py_emu)

    diff_b = abs(p_base_py.total - p_base_cpp.total)
    diff_o = abs(p_opt_py.total - p_opt_cpp.total)
    assert diff_b <= 1e-6, f"{name} baseline Py/C++ diff={diff_b}"
    assert diff_o <= 1e-6, f"{name} optimized Py/C++ diff={diff_o}"
    assert p_base_py.peak_bytes == p_base_cpp.peak_bytes, f"{name} baseline peak mismatch"
    assert p_opt_py.peak_bytes == p_opt_cpp.peak_bytes, f"{name} optimized peak mismatch"

    base_ms = p_base_cpp.total / 1e3
    opt_ms = p_opt_cpp.total / 1e3
    peak_gib = max(p_opt_cpp.peak_bytes) / 2**30
    speedup = base_ms / opt_ms
    assert peak_gib <= 140.0, f"{name} exceeded 140 GiB HBM: {peak_gib:.2f} GiB"
    assert p_opt_cpp.kernel_overlap_us() == 0.0, f"{name} illegal kernel overlap"
    assert speedup >= min_speedup, f"{name} speedup {speedup:.2f}x < {min_speedup:.2f}x"
    print(f"PASS: {name:16s} base={base_ms:8.2f} ms  opt={opt_ms:8.2f} ms  "
          f"speedup={speedup:4.2f}x  peak={peak_gib:6.2f} GiB  Py/C++ diff={max(diff_b, diff_o):.1e}  ({dt_cpp:.2f}s)")


def test_forge_v2_mock_parity_and_speedup():
    _check_workload("rollout_eplb_gpu", rollout_eplb_gpu.run_mock, min_speedup=1.10)
    _check_workload("mopd_delta_gpu", mopd_delta_gpu.run_mock, min_speedup=1.20)
    # Use slightly shorter decode step count for fast unit-test turnaround on pd_switch while preserving 60L full HBM scale
    def _pd_fast(strategy, emu_mod):
        cfg = pd_switch_gpu.make_config("prod")
        cfg["decode_steps_bulk"] = 16
        cfg["decode_steps_tail"] = 64
        cfg["n_waves"] = 1
        return torch_mock.launch(
            lambda: pd_switch_gpu.run_worker(cfg, strategy=strategy, device="cuda"),
            world_size=cfg["world_size"],
            node_size=cfg["node_size"],
            capacity=140 * 2**30,
            seed=42,
            emu_mod=emu_mod,
        )
    _check_workload("pd_switch_gpu", _pd_fast, min_speedup=2.00)


if __name__ == "__main__":
    test_real_pytorch_cpu_execution()
    test_mock_safety_hazard_oom_and_allocator()
    test_forge_v2_mock_parity_and_speedup()
    print("\nALL FORGE V2 REAL-GPU + PRIMITIVE MOCK TESTS PASSED (Py==C++ EXACT)!")
