"""Unit tests for virtual CUDA stream/offload shim and SFT DeepEP cached-dispatch replay."""
import gc
import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pkg"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "gpu_unit"))

from sft_source import UnsupportedRevision
from sft_work_check import _reconcile_rank
from score_sft_step import validate_deepep_replay
from virtual_cuda_stream import _VirtualHostTensor, virtual_cuda_stream


def _make_row(trace, spans):
    return dict(
        rank=0,
        layers=[1],
        microbatches=1,
        checkpoint=[],
        pipeline_trace=trace,
        phase_spans=spans,
        saved_peak_bytes=0,
        schedule_peak_delta_bytes=0,
        device_work_sha256="abc",
        ddp_buffers={},
        optimizer_elements=1,
        optimizer_placement={},
        optimizer_trace=[],
        optimizer_live_bytes={"cuda": {}, "cpu": {}},
        optimizer_step_peak={"cuda": {"extra_peak_bytes": 0}},
    )


class TestVirtualCudaStream(unittest.TestCase):
    def test_meta_mode_offload_and_prefetch(self):
        paused = [0]
        from contextlib import contextmanager

        @contextmanager
        def pause_dw():
            paused[0] += 1
            try:
                yield
            finally:
                paused[0] -= 1

        with virtual_cuda_stream(meta_mode=True, pause_device_work=pause_dw) as vctx:
            store = torch.cuda.Stream()
            load = torch.cuda.Stream()
            meta_x = torch.empty((16384, 3072), dtype=torch.bfloat16, device="meta")
            cpu_idx = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64, device="cpu")

            h_x = torch.empty_like(meta_x, device="cpu", pin_memory=True)
            h_idx = torch.empty_like(cpu_idx, device="cpu", pin_memory=True)
            self.assertIsInstance(h_x, _VirtualHostTensor)
            self.assertTrue(h_x.is_pinned())
            self.assertFalse(h_x.is_meta)
            self.assertEqual(tuple(h_x.shape), (16384, 3072))
            self.assertEqual(h_x.dtype, torch.bfloat16)
            self.assertEqual(vctx.live_host_pinned_bytes, meta_x.nbytes + cpu_idx.nbytes)

            store.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(store):
                h_x.copy_(meta_x, non_blocking=True)
                meta_x.record_stream(store)
                h_idx.copy_(cpu_idx, non_blocking=True)
                cpu_idx.record_stream(store)
                saved = store.record_event()

            self.assertTrue(vctx.consume_offloaded_clone(meta_x))
            self.assertFalse(vctx.consume_offloaded_clone(meta_x))

            with torch.cuda.stream(load):
                load.wait_event(saved)
                d_x = h_x.cuda(non_blocking=True)
                d_idx = h_idx.cuda(non_blocking=True)
                ready = load.record_event()

            torch.cuda.current_stream().wait_event(ready)
            d_x.record_stream(torch.cuda.current_stream())
            self.assertTrue(d_x.is_meta)
            self.assertEqual(tuple(d_x.shape), (16384, 3072))
            self.assertEqual(d_x.dtype, torch.bfloat16)
            self.assertEqual(d_idx.device.type, "cpu")
            self.assertTrue(torch.equal(d_idx, cpu_idx))
            self.assertEqual(paused[0], 0)

            del h_x, h_idx
            gc.collect()
            self.assertEqual(vctx.live_host_pinned_bytes, 0)
            self.assertEqual(vctx.peak_host_pinned_bytes, meta_x.nbytes + cpu_idx.nbytes)

    def test_meta_device_context_composition(self):
        with virtual_cuda_stream(meta_mode=True), torch.device("meta"):
            huge = torch.empty((100000, 100000), dtype=torch.bfloat16)
            self.assertTrue(huge.is_meta)

    def test_numeric_mode_preserves_values(self):
        with virtual_cuda_stream(meta_mode=False) as vctx:
            store = torch.cuda.Stream()
            load = torch.cuda.Stream()
            x = torch.randn((8, 16), dtype=torch.bfloat16)
            h = torch.empty_like(x, device="cpu", pin_memory=True)
            with torch.cuda.stream(store):
                h.copy_(x, non_blocking=True)
                x.record_stream(store)
                ev = store.record_event()
            with torch.cuda.stream(load):
                load.wait_event(ev)
                d = h.cuda(non_blocking=True)
            self.assertEqual(d.device.type, "cpu")
            self.assertTrue(torch.equal(d, x))
            self.assertGreater(vctx.h2d_bytes, 0)


class TestDeepEPReplayValidation(unittest.TestCase):
    def _sample_streams(self):
        ep = [0, 1, 2, 3, 4, 5, 6, 7]
        disp_fwd = dict(primitive="deepep_dispatch_forward", operands=[40, ["d"] * 8, 16384, 90000], members=ep)
        disp_cached = dict(primitive="deepep_dispatch_cached", operands=[40, ["d"] * 8, 16384, 90000], members=ep)
        comb_fwd = dict(primitive="deepep_combine_forward", operands=[40, ["d"] * 8, 90000, 16384], members=ep)
        comb_bwd = dict(primitive="deepep_combine_backward", operands=[40, ["d"] * 8, 16384, 90000], members=ep)
        disp_bwd = dict(primitive="deepep_dispatch_backward", operands=[40, ["d"] * 8, 90000, 16384], members=ep)
        clone_fwd = dict(primitive="tensor_clone_fwd", operands=[[16384, 3072], "bfloat16"])

        ref = [disp_fwd, comb_fwd, disp_fwd, comb_fwd, comb_bwd, disp_bwd]
        ref_row = _make_row([["forward", 0, 1, 0], ["backward", 0, 0, 0]], [[0, 2], [2, 6]])
        prop = [disp_fwd, clone_fwd, comb_fwd, disp_cached, comb_bwd, disp_bwd]
        prop_row = _make_row([["forward", 0, 1, 0], ["backward", 0, 0, 0]], [[0, 3], [3, 6]])
        return ref, ref_row, prop, prop_row, disp_cached

    def test_reconcile_accepts_valid_replay(self):
        ref, ref_row, prop, prop_row, _ = self._sample_streams()
        out, row = _reconcile_rank(prop, prop_row, ref, ref_row, allow_attention_replay=True)
        prims = [e["primitive"] for e in out]
        self.assertEqual(prims, [
            "deepep_dispatch_forward",
            "tensor_clone_fwd",
            "deepep_combine_forward",
            "deepep_dispatch_cached",
            "deepep_combine_backward",
            "deepep_dispatch_backward",
        ])
        validate_deepep_replay(out, row, [1], 1)

    def test_reconcile_rejects_forward_cached_dispatch(self):
        ref, ref_row, prop, prop_row, disp_cached = self._sample_streams()
        bad = list(prop)
        bad[0] = disp_cached
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank(bad, prop_row, ref, ref_row, allow_attention_replay=True)

    def test_reconcile_rejects_forward_skipped_combine(self):
        ref, ref_row, prop, prop_row, _ = self._sample_streams()
        bad = [prop[0], prop[1], prop[3], prop[4], prop[5]]
        bad_row = _make_row([["forward", 0, 1, 0], ["backward", 0, 0, 0]], [[0, 2], [2, 5]])
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank(bad, bad_row, ref, ref_row, allow_attention_replay=True)

    def test_validate_deepep_replay_rejects_forward_cached(self):
        _, _, prop, prop_row, disp_cached = self._sample_streams()
        bad = list(prop)
        bad[0] = disp_cached
        with self.assertRaises(ValueError):
            validate_deepep_replay(bad, prop_row, [1], 1)


if __name__ == "__main__":
    unittest.main()
