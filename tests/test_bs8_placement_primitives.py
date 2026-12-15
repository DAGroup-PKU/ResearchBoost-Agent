import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'gpu_unit'))
sys.path.insert(0, str(ROOT / 'eval'))
sys.path.insert(0, str(ROOT / 'pkg'))

import bs8_placement as placement_mod
from bs8_storage import replay_events
from bs8_framework import Incorrect, Unsupported
from bs8_device import port_rows
try:
    from bs8_allocator import replay_allocations
except ImportError:
    replay_allocations = None


MINIMAL_LOADER = '''\
class UnquantizedFusedMoEMethod(object):
    def process_weights_after_loading(self, layer):
        self._maybe_interleave_w13_for_fused_swiglu(layer)
    def _maybe_interleave_w13_for_fused_swiglu(self, layer):
        pass
'''

MINIMAL_MODEL_HEADER = '''\
class Qwen3_5ForCausalLM(object):
    def prepare_before_cuda_graph_capture(self, model_runner):
'''

MINIMAL_MODEL_FOOTER = '''\
    def set_dflash_layers_to_capture(self, layers):
        pass
'''

SWITCHES = {'SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED': '1'}


def run_prepare_body(body):
    loader_code = placement_mod.region([MINIMAL_LOADER, MINIMAL_LOADER], True)
    original_model = MINIMAL_MODEL_HEADER + '        pass\n' + MINIMAL_MODEL_FOOTER
    submitted_model = MINIMAL_MODEL_HEADER + body + MINIMAL_MODEL_FOOTER
    prepare_code = placement_mod.region([original_model, submitted_model], False)
    return placement_mod.run_mesh(SWITCHES, loader_code, prepare_code)


class BS8PlacementPrimitivesTest(unittest.TestCase):
    def test_broadcast_dynamic_banks_and_allocator(self):
        body = '''\
        import bs8_device
        import torch.distributed as dist

        moe_mlps = [
            layer.mlp
            for layer in self.layers
            if isinstance(getattr(layer, 'mlp', None), Qwen2MoeSparseMoeBlock)
        ]
        parallel = get_parallel()
        ep_size = parallel.moe_ep_size
        ep_rank = parallel.moe_ep_rank
        ep_group = parallel.moe_ep_group.device_group

        w13_0 = moe_mlps[0].experts.w13_weight
        w2_0 = moe_mlps[0].experts.w2_weight
        dev = w13_0.device
        num_local = int(w13_0.shape[0])
        num_total = int(moe_mlps[0].gate.weight.shape[0])

        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
        if total_bytes <= free_bytes or free_bytes <= 0:
            raise ValueError('bad mem_get_info')
        free_t = torch.tensor([free_bytes], dtype=torch.int64, device=dev)
        dist.all_reduce(free_t, op=dist.ReduceOp.MIN, group=ep_group)
        min_free = int(free_t.item())

        slot_bytes_per_layer = (
            w13_0[0].numel() * w13_0.element_size()
            + w2_0[0].numel() * w2_0.element_size()
        )
        bytes_per_slot_all = len(moe_mlps) * slot_bytes_per_layer
        reserve_bytes = 4 * (1 << 30)
        usable = max(0, min_free - reserve_bytes - 8 * slot_bytes_per_layer)
        max_n = min(num_total - num_local, usable // bytes_per_slot_all)

        n_slots = 0
        my_rows = None
        for cand_n in (max_n, 4, 2, 1):
            ok_local = 0
            cand_rows = None
            try:
                raw = bs8_device.port_rows(ep_rank, cand_n)
                if isinstance(raw, torch.Tensor):
                    cand_rows = [int(x) for x in raw.detach().cpu().reshape(-1).tolist()]
                else:
                    cand_rows = [int(x) for x in raw]
                if len(cand_rows) == cand_n:
                    ok_local = 1
            except Exception:
                ok_local = 0
            ok_t = torch.tensor([ok_local], dtype=torch.int32, device=dev)
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=ep_group)
            if int(ok_t.item()) == 1:
                n_slots = cand_n
                my_rows = cand_rows
                break

        my_rows_t = torch.tensor(my_rows, dtype=torch.int64, device=dev)
        if not isinstance(my_rows_t, torch.Tensor):
            raise ValueError('Index must be torch.Tensor')
        all_rows_t = torch.empty((ep_size, n_slots), dtype=torch.int64, device=dev)
        dist.all_gather_into_tensor(all_rows_t, my_rows_t, group=ep_group)
        all_rows = all_rows_t.cpu().tolist()

        needed_by_src = []
        for src_rank in range(ep_size):
            needed = sorted({
                g % num_local
                for dst_rank in range(ep_size)
                if dst_rank != src_rank
                for g in all_rows[dst_rank]
                if g // num_local == src_rank
            })
            needed_by_src.append(needed)

        my_slots_from_src = []
        for src_rank in range(ep_size):
            if src_rank == ep_rank:
                pairs = [
                    (g % num_local, slot)
                    for slot, g in enumerate(all_rows[ep_rank])
                    if g // num_local == ep_rank
                ]
            else:
                idx_to_pos = {idx: pos for pos, idx in enumerate(needed_by_src[src_rank])}
                pairs = [
                    (idx_to_pos[g % num_local], slot)
                    for slot, g in enumerate(all_rows[ep_rank])
                    if g // num_local == src_rank
                ]
            my_slots_from_src.append(pairs)

        chunk_size = min(8, max(len(x) for x in needed_by_src))
        w13_tail = tuple(w13_0.shape[1:])
        w2_tail = tuple(w2_0.shape[1:])
        scratch_w13 = torch.empty((chunk_size, *w13_tail), dtype=torch.bfloat16, device=dev)
        scratch_w2 = torch.empty((chunk_size, *w2_tail), dtype=torch.bfloat16, device=dev)

        for mlp in moe_mlps:
            w13 = mlp.experts.w13_weight.data
            w2 = mlp.experts.w2_weight.data
            bank_w13 = torch.empty((n_slots, *w13_tail), dtype=torch.bfloat16, device=dev)
            bank_w2 = torch.empty((n_slots, *w2_tail), dtype=torch.bfloat16, device=dev)
            for local_idx, slot in my_slots_from_src[ep_rank]:
                bank_w13[slot].copy_(w13[local_idx])
                bank_w2[slot].copy_(w2[local_idx])
            for src_rank in range(ep_size):
                needed = needed_by_src[src_rank]
                if not needed:
                    continue
                src_global = dist.get_global_rank(ep_group, src_rank)
                for start in range(0, len(needed), chunk_size):
                    end = min(start + chunk_size, len(needed))
                    c = end - start
                    buf_w13 = scratch_w13[:c]
                    buf_w2 = scratch_w2[:c]
                    if ep_rank == src_rank:
                        for j, local_idx in enumerate(needed[start:end]):
                            buf_w13[j].copy_(w13[local_idx])
                            buf_w2[j].copy_(w2[local_idx])
                    dist.broadcast(buf_w13, src=src_global, group=ep_group)
                    dist.broadcast(buf_w2, src=src_global, group=ep_group)
                    if ep_rank != src_rank:
                        for pos, slot in my_slots_from_src[src_rank]:
                            if start <= pos < end:
                                bank_w13[slot].copy_(buf_w13[pos - start])
                                bank_w2[slot].copy_(buf_w2[pos - start])
            mlp._bs8_banks = (bank_w13, bank_w2)
            bs8_device.install(mlp, bank_w13, bank_w2)

        del scratch_w13, scratch_w2
        torch.cuda.empty_cache()
'''
        traces = run_prepare_body(body)
        records = replay_events(traces)
        self.assertEqual(len(records), 8)
        for rank, rec in enumerate(records):
            self.assertEqual(rec['backends'], ['ep8'] * 60)
            # Calibrated pre-capture free memory (~18.30 GiB on real 8xH200 j394) with 4 GiB reserve
            # yields n_slots = 10 (matching real 8xH200 Neon R2 before CUDA graph capture).
            expected_slots = list(range(64 * rank, 64 * (rank + 1))) + port_rows(rank, 10)
            self.assertEqual(len(rec['layers'][0]), 74)
            self.assertEqual(rec['layers'][0], expected_slots)
            self.assertEqual(rec['layers'][-1], expected_slots)
            self.assertEqual(rec['transfers']['broadcast_bytes'], 60 * 8 * 10 * 24 * (1 << 20))
            self.assertEqual(rec['transfers']['receive_bytes'], 60 * 7 * 10 * 24 * (1 << 20))
            self.assertEqual(sum(rec['final_backups'].values()), 60 * 10 * 24 * (1 << 20))

        # Verify Neon R2's 10 backups/layer (leaving ~6.45 GiB < 8.0 GiB CUDA graph headroom) is
        # intercepted as OOM by run_allocator, whereas a safe 6.5 GiB reserve (n_slots = 8) passes.
        if replay_allocations is not None:
            from bs8_allocator import run_allocator
            preload = [placement_mod.PRELOAD_FREE_BYTES] * 8
            storages = [placement_mod.MODEL_WEIGHT_BYTES_PER_RANK // 60] * 60
            ok_r2, payload_r2 = run_allocator(storages, records, preload, None)
            self.assertFalse(ok_r2, payload_r2)
            self.assertEqual(payload_r2['summary']['oom_stage'], 'post_pool')
            self.assertAlmostEqual(payload_r2['summary']['oom_requested_gib'], 8.0, places=2)
            self.assertLess(payload_r2['summary']['oom_free_gib'], 8.0)

            safe_traces = run_prepare_body(body.replace('reserve_bytes = 4 * (1 << 30)', 'reserve_bytes = int(6.5 * (1 << 30))'))
            safe_records = replay_events(safe_traces)
            self.assertEqual(len(safe_records[0]['layers'][0]), 72)
            ok_safe, payload_safe = run_allocator(storages, safe_records, preload, None)
            self.assertTrue(ok_safe, payload_safe)
            self.assertGreaterEqual(payload_safe['summary']['post_pool_free_gib'], 8.0)

    def test_mem_get_info_tracks_live_allocations(self):
        body = '''\
        w13_0 = self.layers[0].mlp.experts.w13_weight
        dev = w13_0.device
        free0, total0 = torch.cuda.mem_get_info(dev)
        buf = torch.empty((4, 2048, 4096), dtype=torch.bfloat16, device=dev)
        free1, total1 = torch.cuda.mem_get_info(dev)
        if total0 != total1 or free0 - free1 != 4 * 2048 * 4096 * 2:
            raise ValueError('mem_get_info did not track allocation')
        del buf
        free2, _ = torch.cuda.mem_get_info(dev)
        if free2 != free0:
            raise ValueError('mem_get_info did not track free')
'''
        traces = run_prepare_body(body)
        records = replay_events(traces)
        self.assertEqual(records[0]['backends'], ['grouped'] * 60)

    def test_broadcast_uninitialized_source_rejected(self):
        body = '''\
        import torch.distributed as dist
        w13_0 = self.layers[0].mlp.experts.w13_weight
        dev = w13_0.device
        buf = torch.empty((1, 2048, 4096), dtype=torch.bfloat16, device=dev)
        dist.broadcast(buf, src=0, group=get_parallel().moe_ep_group.device_group)
'''
        traces = run_prepare_body(body)
        with self.assertRaisesRegex(Unsupported, 'uninitialized'):
            replay_events(traces)

    def test_broadcast_src_mismatch_rejected(self):
        body = '''\
        import torch.distributed as dist
        p = get_parallel()
        w13_0 = self.layers[0].mlp.experts.w13_weight
        dev = w13_0.device
        buf = torch.empty((1, 2048, 4096), dtype=torch.bfloat16, device=dev)
        buf[0].copy_(w13_0[0])
        dist.broadcast(buf, src=p.moe_ep_rank, group=p.moe_ep_group.device_group)
'''
        traces = run_prepare_body(body)
        with self.assertRaisesRegex(Unsupported, 'collective mismatch'):
            replay_events(traces)

    def test_host_all_reduce_min_max_sum_and_mismatch(self):
        body = '''\
        import torch.distributed as dist
        p = get_parallel()
        dev = self.layers[0].mlp.experts.w13_weight.device
        g = p.moe_ep_group.device_group
        t_min = torch.tensor([100 + p.moe_ep_rank], dtype=torch.int64, device=dev)
        dist.all_reduce(t_min, op=dist.ReduceOp.MIN, group=g)
        t_max = torch.tensor([100 + p.moe_ep_rank], dtype=torch.int32, device=dev)
        dist.all_reduce(t_max, op=dist.ReduceOp.MAX, group=g)
        t_sum = torch.tensor([p.moe_ep_rank], dtype=torch.int64, device=dev)
        dist.all_reduce(t_sum, op=dist.ReduceOp.SUM, group=g)
        if t_min.item() != 100 or t_max.item() != 107 or t_sum.item() != 28:
            raise ValueError('wrong reduction')
'''
        traces = run_prepare_body(body)
        records = replay_events(traces)
        self.assertEqual(len(records), 8)

        bad_body = '''\
        import torch.distributed as dist
        p = get_parallel()
        dev = self.layers[0].mlp.experts.w13_weight.device
        if p.moe_ep_rank == 0:
            t = torch.tensor([1], dtype=torch.int64, device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.MIN, group=p.moe_ep_group.device_group)
'''
        with self.assertRaisesRegex(ValueError, 'collective mismatch'):
            run_prepare_body(bad_body)

    def test_wrong_broadcast_expert_rejected(self):
        body = '''\
        import bs8_device
        import torch.distributed as dist
        p = get_parallel()
        dev = self.layers[0].mlp.experts.w13_weight.device
        g = p.moe_ep_group.device_group
        for layer in self.layers:
            mlp = layer.mlp
            w13 = mlp.experts.w13_weight.data
            w2 = mlp.experts.w2_weight.data
            bank_w13 = torch.empty((1, 2048, 4096), dtype=torch.bfloat16, device=dev)
            bank_w2 = torch.empty((1, 4096, 1024), dtype=torch.bfloat16, device=dev)
            # Wrong: broadcast rank 0's local 0 into every rank's slot 0 (wrong for ranks != 1).
            if p.moe_ep_rank == 0:
                bank_w13[0].copy_(w13[0])
                bank_w2[0].copy_(w2[0])
            dist.broadcast(bank_w13, src=0, group=g)
            dist.broadcast(bank_w2, src=0, group=g)
            bs8_device.install(mlp, bank_w13, bank_w2)
'''
        traces = run_prepare_body(body)
        with self.assertRaisesRegex(Incorrect, 'placement disagrees'):
            replay_events(traces)


if __name__ == '__main__':
    unittest.main()
