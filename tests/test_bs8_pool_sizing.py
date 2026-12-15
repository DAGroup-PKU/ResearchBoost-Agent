"""Unit tests for BS8 pool-sizing switches, kv_pool_runtime edits, Qwen3_5 helper methods, and allocator headroom."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for sub in ("eval", "gpu_unit", "pkg", "mem"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from bs8_allocator import POST_POOL_NON_PYTORCH_BYTES, run_allocator
from bs8_device import port_rows
from bs8_framework import Illegal, LOADER, MODEL, PACKAGE, ROUTER, Unsupported
import bs8_placement as placement_mod
import bs8_pool_query as pool_query_mod
from bs8_split_replay import BS8MemoryError, replay as split_replay
from bs8_storage import KV_POOL_RUNTIME, placement, replay_events

GIB = 1 << 30
MIB = 1 << 20

SEED_SWITCHES = {
    "environment": {"SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED": "1"},
    "server_args": ["--page-size", "64", "--scheduler-recv-interval", "32"],
}

SEED_LOADER = """\
class UnquantizedFusedMoEMethod(object):
    def process_weights_after_loading(self, layer):
        self._maybe_interleave_w13_for_fused_swiglu(layer)
    def _maybe_interleave_w13_for_fused_swiglu(self, layer):
        pass
"""

SEED_MODEL = """\
class Qwen3_5ForCausalLM(object):
    def prepare_before_cuda_graph_capture(self, model_runner=None):
        pass
    def set_dflash_layers_to_capture(self, layers):
        pass
"""

SEED_ROUTER = """\
class Qwen2MoeSparseMoeBlock(object):
    def _forward_router_experts(self, x):
        pass
    def _gate_shared_output_out_of_place(self, x):
        pass
    def forward(
        self, hidden_states
    ):
        return hidden_states
class Qwen2MoeAttention(object):
    pass
"""

SEED_KV_POOL_RUNTIME = """\
def _helper_before(x):
    return x + 1


def compute_post_capture_kv_resize(
    max_total_tokens,
    free_memory_bytes,
    cell_size,
):
    if free_memory_bytes <= 0:
        return max_total_tokens
    return max_total_tokens


def _helper_after(y):
    return y * 2
"""


def _make_seed(root: Path) -> Path:
    seed = root / "seed"
    for rel, text in (
        (LOADER, SEED_LOADER),
        (MODEL, SEED_MODEL),
        (ROUTER, SEED_ROUTER),
        (KV_POOL_RUNTIME, SEED_KV_POOL_RUNTIME),
    ):
        path = seed / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (seed / "switches.json").write_text(json.dumps(SEED_SWITCHES))
    return seed


def _bs8_record(pre_events=(), pre_backups=None, post_events=(), final_backups=None):
    return {
        "layers": [list(range(64)) for _ in range(60)],
        "pre_pool_workspace": [],
        "pre_pool_events": list(pre_events),
        "pre_pool_backups": dict(pre_backups or {}),
        "post_pool_events": list(post_events),
        "final_backups": dict(final_backups or pre_backups or {}),
    }


class BS8PoolSizingTest(unittest.TestCase):
    def test_neon_r3_end_to_end_pool_sizing_kv_runtime_helper_and_mixed_banks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = _make_seed(root)
            tree = root / "tree"
            shutil.copytree(seed, tree)

            # 1. switches.json: add --max-running-requests 16 --max-total-tokens 262144
            cand_switches = {
                "environment": dict(SEED_SWITCHES["environment"]),
                "server_args": [
                    "--page-size", "64",
                    "--scheduler-recv-interval", "32",
                    "--max-running-requests", "16",
                    "--max-total-tokens", "262144",
                ],
            }
            (tree / "switches.json").write_text(json.dumps(cand_switches))

            # 2. kv_pool_runtime.py: edit ONLY inside compute_post_capture_kv_resize
            edited_kv = SEED_KV_POOL_RUNTIME.replace(
                "    if free_memory_bytes <= 0:\n        return max_total_tokens\n    return max_total_tokens\n",
                "    # Skip post-capture expansion to preserve BS8 backup HBM.\n    return max_total_tokens\n",
            )
            (tree / KV_POOL_RUNTIME).write_text(edited_kv)

            # 3. qwen3_5.py: add helper method _install_bs8_device_banks + torch.zeros +
            #    Index.__setitem__ + all_reduce(MIN/MAX) + all_gather_into_tensor + mixed n_layer
            neon_model = """\
class Qwen3_5ForCausalLM(object):
    def prepare_before_cuda_graph_capture(self, model_runner=None):
        try:
            _mod = bs8_device_missing
        except NameError:
            _mod = None
        import bs8_device
        if not getattr(self, '_bs8_device_installed', False):
            self._install_bs8_device_banks(bs8_device, model_runner)
        pass

    def _install_bs8_device_banks(self, bs8_device, model_runner):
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

        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
        # With --max-total-tokens 262144, post-pool free must exceed 26 GiB (vs ~16.2 GiB default).
        if free_bytes < 26 * (1 << 30):
            raise ValueError('expected reclaimed pool HBM in mem_get_info')
        free_t = torch.tensor([free_bytes], dtype=torch.int64, device=dev)
        dist.all_reduce(free_t, op=dist.ReduceOp.MIN, group=ep_group)
        min_free = int(free_t.item())

        # Probe valid backup widths using torch.zeros + Index.__setitem__ + MIN all_reduce.
        candidates = [16, 18]
        valid_mask = torch.zeros(len(candidates), dtype=torch.int32, device=dev)
        for i, cand_n in enumerate(candidates):
            rows = bs8_device.port_rows(ep_rank, cand_n)
            if len(rows) == cand_n:
                valid_mask[i] = 1
        dist.all_reduce(valid_mask, op=dist.ReduceOp.MIN, group=ep_group)
        mask_list = valid_mask.tolist()
        if mask_list != [1, 1]:
            raise ValueError('unexpected valid_mask')

        # Mixed per-layer n_layer: 16 on even layers, 18 on odd layers (avg 17 backups/layer).
        slot_bytes = (
            w13_0[0].numel() * w13_0.element_size()
            + w2_0[0].numel() * w2_0.element_size()
        )
        reserve = 3 * (1 << 30)
        if min_free - reserve < (30 * 16 + 30 * 18) * slot_bytes:
            raise ValueError('insufficient reclaimed free HBM for mixed 16/18 plan')

        w13_tail = tuple(w13_0.shape[1:])
        w2_tail = tuple(w2_0.shape[1:])
        gather_w13 = torch.empty((ep_size, *w13_tail), dtype=torch.bfloat16, device=dev)
        gather_w2 = torch.empty((ep_size, *w2_tail), dtype=torch.bfloat16, device=dev)
        send_w13 = torch.empty((1, *w13_tail), dtype=torch.bfloat16, device=dev)
        send_w2 = torch.empty((1, *w2_tail), dtype=torch.bfloat16, device=dev)

        for layer_idx, mlp in enumerate(moe_mlps):
            n_layer = 16 if (layer_idx % 2 == 0) else 18
            my_rows = bs8_device.port_rows(ep_rank, n_layer)
            needed_local = torch.zeros(num_local, dtype=torch.int32, device=dev)
            for g in my_rows:
                needed_local[g % num_local] = 1
            dist.all_reduce(needed_local, op=dist.ReduceOp.MAX, group=ep_group)
            needed_flags = needed_local.tolist()

            w13 = mlp.experts.w13_weight.data
            w2 = mlp.experts.w2_weight.data
            w13_extra = torch.empty((n_layer, *w13_tail), dtype=torch.bfloat16, device=dev)
            w2_extra = torch.empty((n_layer, *w2_tail), dtype=torch.bfloat16, device=dev)

            for local_idx, flag in enumerate(needed_flags):
                if not flag:
                    continue
                send_w13[0].copy_(w13[local_idx])
                send_w2[0].copy_(w2[local_idx])
                dist.all_gather_into_tensor(gather_w13, send_w13, group=ep_group)
                dist.all_gather_into_tensor(gather_w2, send_w2, group=ep_group)
                for slot, g in enumerate(my_rows):
                    if g % num_local == local_idx:
                        owner = g // num_local
                        w13_extra[slot].copy_(gather_w13[owner])
                        w2_extra[slot].copy_(gather_w2[owner])

            mlp._bs8_banks = (w13_extra, w2_extra)
            bs8_device.install(mlp, w13_extra, w2_extra)

        del gather_w13, gather_w2, send_w13, send_w2
        torch.cuda.empty_cache()
        self._bs8_device_installed = True

    def set_dflash_layers_to_capture(self, layers):
        pass
"""
            (tree / MODEL).write_text(neon_model)

            records = placement(seed, tree)
            self.assertEqual(len(records), 8)
            expected_backup_bytes = (30 * 16 + 30 * 18) * 24 * MIB
            for rank, rec in enumerate(records):
                self.assertEqual(rec["backends"], ["ep8"] * 60)
                for l in range(60):
                    n_l = 16 if l % 2 == 0 else 18
                    expected_slots = list(range(64 * rank, 64 * (rank + 1))) + port_rows(rank, n_l)
                    self.assertEqual(rec["layers"][l], expected_slots)
                self.assertEqual(sum(rec["final_backups"].values()), expected_backup_bytes)

            # Verify allocator behavior on exact Neon R3 records:
            preload = [placement_mod.PRELOAD_FREE_BYTES] * 8
            storages = [placement_mod.MODEL_WEIGHT_BYTES_PER_RANK // 60] * 60
            # Without pool_bytes_override (default 24.9 GiB pool), 17 avg backups/layer (23.9 GiB) OOMs!
            ok_default, payload_default = run_allocator(storages, records, preload, None)
            self.assertFalse(ok_default)
            self.assertEqual(payload_default["summary"]["oom_stage"], "post_pool")

            # With exact SGLang pool_bytes for --max-total-tokens 262144 (~13.61 GiB):
            # Neon R3's mixed 16/18 (avg 17 backups/layer, 23.906 GiB) leaves only ~7.80 GiB < 8.0 GiB
            # (real 8xH200 j395 hit cuGraphInstantiateWithFlags OOM) -> MUST OOM on CPU!
            real_pool_bytes = 262_144 * 7_680 + 1_032 * 12_211_712
            ok_reclaimed, payload_reclaimed = run_allocator(
                storages, records, preload, None, pool_bytes_override=real_pool_bytes
            )
            self.assertFalse(ok_reclaimed, payload_reclaimed)
            self.assertEqual(payload_reclaimed["summary"]["oom_stage"], "post_pool")
            self.assertEqual(payload_reclaimed["summary"]["oom_rank"], 0)
            self.assertAlmostEqual(
                payload_reclaimed["summary"]["oom_requested_gib"],
                POST_POOL_NON_PYTORCH_BYTES / GIB,
                places=2,
            )
            self.assertLess(payload_reclaimed["summary"]["oom_free_gib"], 8.0)

    def test_rejects_unsafe_switches_edits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = _make_seed(root)
            bad_cases = [
                # Env var change
                (SEED_SWITCHES["server_args"], {"SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED": "0"}),
                (SEED_SWITCHES["server_args"], {
                    "SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED": "1",
                    "SGLANG_SCHEDULER_SKIP_ALL_GATHER": "1",
                }),
                # Below safety bounds
                (["--page-size", "64", "--scheduler-recv-interval", "32", "--max-running-requests", "4"],
                 SEED_SWITCHES["environment"]),
                (["--page-size", "64", "--scheduler-recv-interval", "32", "--cuda-graph-max-bs", "4"],
                 SEED_SWITCHES["environment"]),
                (["--page-size", "64", "--scheduler-recv-interval", "32", "--max-total-tokens", "1024"],
                 SEED_SWITCHES["environment"]),
                (["--page-size", "64", "--scheduler-recv-interval", "32", "--max-mamba-cache-size", "16"],
                 SEED_SWITCHES["environment"]),
                (["--page-size", "64", "--scheduler-recv-interval", "32", "--mem-fraction-static", "0.99"],
                 SEED_SWITCHES["environment"]),
                # Non-pool-sizing flags
                (["--page-size", "64", "--scheduler-recv-interval", "32", "--attention-backend", "triton"],
                 SEED_SWITCHES["environment"]),
                (["--page-size", "64", "--scheduler-recv-interval", "16"],
                 SEED_SWITCHES["environment"]),
            ]
            for idx, (sargs, env) in enumerate(bad_cases):
                tree = root / f"bad_switch_{idx}"
                shutil.copytree(seed, tree)
                (tree / "switches.json").write_text(json.dumps({"environment": env, "server_args": sargs}))
                with self.assertRaises(Unsupported, msg=f"case {idx}: {sargs}, {env}") as ctx:
                    placement(seed, tree)
                self.assertNotIsInstance(ctx.exception, Illegal)

    def test_rejects_kv_pool_runtime_edits_outside_compute_post_capture_kv_resize(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = _make_seed(root)

            bad_edits = [
                # Edit function before compute_post_capture_kv_resize
                SEED_KV_POOL_RUNTIME.replace("return x + 1", "return x + 2"),
                # Edit function after compute_post_capture_kv_resize
                SEED_KV_POOL_RUNTIME.replace("return y * 2", "return y * 3"),
                # Add a new top-level statement between functions
                SEED_KV_POOL_RUNTIME.replace(
                    "def _helper_after(y):",
                    "EXTRA_GLOBAL = 1\n\ndef _helper_after(y):",
                ),
                # Change signature default argument of compute_post_capture_kv_resize
                SEED_KV_POOL_RUNTIME.replace("cell_size,\n):", "cell_size=7680,\n):"),
                # Add top-level import
                "import os\n" + SEED_KV_POOL_RUNTIME,
            ]
            for idx, text in enumerate(bad_edits):
                tree = root / f"bad_kv_{idx}"
                shutil.copytree(seed, tree)
                (tree / KV_POOL_RUNTIME).write_text(text)
                with self.assertRaises(Unsupported, msg=f"bad_kv_{idx}"):
                    placement(seed, tree)

            # Also verify EOF-tail case (compute_post_capture_kv_resize at end of file)
            seed_eof = root / "seed_eof"
            shutil.copytree(seed, seed_eof)
            eof_src = SEED_KV_POOL_RUNTIME.split("def _helper_after")[0]
            (seed_eof / KV_POOL_RUNTIME).write_text(eof_src)

            tree_ok = root / "tree_eof_ok"
            shutil.copytree(seed_eof, tree_ok)
            (tree_ok / KV_POOL_RUNTIME).write_text(eof_src.replace("free_memory_bytes <= 0", "True"))
            records = placement(seed_eof, tree_ok)
            self.assertEqual(len(records), 8)

            tree_bad_eof = root / "tree_eof_bad"
            shutil.copytree(seed_eof, tree_bad_eof)
            (tree_bad_eof / KV_POOL_RUNTIME).write_text(eof_src + "\nLEAK = 123\n")
            with self.assertRaises(Unsupported):
                placement(seed_eof, tree_bad_eof)

    def test_placement_helpers_zeros_ones_full_index_setitem_and_security(self):
        # Bit-exact POST_POOL_FREE_BASE when no pool-sizing flags are present
        self.assertEqual(
            placement_mod.compute_post_pool_free_base(None),
            placement_mod.POST_POOL_FREE_BASE,
        )
        self.assertEqual(
            placement_mod.compute_post_pool_free_base({"--page-size": 64, "--max-running-requests": 16}),
            placement_mod.POST_POOL_FREE_BASE,
        )
        reclaimed = placement_mod.compute_post_pool_free_base({"--max-total-tokens": 262144})
        self.assertGreater(reclaimed - placement_mod.POST_POOL_FREE_BASE, 11 * GIB)

        # Test zeros / ones / full / Index.__setitem__ / Index.__getitem__ / staticmethod helper
        submitted_model = """\
class Qwen3_5ForCausalLM(object):
    def prepare_before_cuda_graph_capture(self, model_runner=None):
        self._check_index_ops()
        self._flag = self._static_add(2, 3)
        if self._flag != 5:
            raise ValueError('bad staticmethod')

    @staticmethod
    def _static_add(a, b):
        return a + b

    def _check_index_ops(self):
        dev = self.layers[0].mlp.experts.w13_weight.device
        z = torch.zeros(6, dtype=torch.int32, device=dev)
        z[0] = 7
        z[2:5] = [1, 2, 3]
        z[-1] = torch.tensor(9, dtype=torch.int32, device=dev)
        if z.tolist() != [7, 0, 1, 2, 3, 9]:
            raise ValueError('bad 1d setitem')
        if int(z[0]) != 7 or z[2:4].tolist() != [1, 2]:
            raise ValueError('bad 1d getitem')

        o = torch.ones((2, 3), dtype=torch.int64, device=dev)
        o[0, 1] = 4
        o[1] = [5, 6, 7]
        if o.tolist() != [[1, 4, 1], [5, 6, 7]]:
            raise ValueError('bad 2d setitem')
        if o[1, 2].item() != 7 or o[0].tolist() != [1, 4, 1]:
            raise ValueError('bad 2d getitem')

        f = torch.full((3,), -1, dtype=torch.int32, device='cpu')
        if f.tolist() != [-1, -1, -1]:
            raise ValueError('bad full')

    def set_dflash_layers_to_capture(self, layers):
        pass
"""
        loader_code = placement_mod.region([SEED_LOADER, SEED_LOADER], True)
        prepare_code = placement_mod.region([SEED_MODEL, submitted_model], False)
        traces = placement_mod.run_mesh(SEED_SWITCHES["environment"], loader_code, prepare_code)
        records = replay_events(traces)
        self.assertEqual(len(records), 8)

        # Security checks on region(..., False)
        for bad_snippet in (
            "    X = 1\n",
            "    def __getattr__(self, k):\n        return None\n",
            "    def layers(self):\n        return ()\n",
            "    @property\n    def bad_prop(self):\n        return 1\n",
        ):
            bad_model = SEED_MODEL.replace(
                "    def set_dflash_layers_to_capture",
                bad_snippet + "    def set_dflash_layers_to_capture",
            )
            with self.assertRaises(ValueError, msg=bad_snippet):
                placement_mod.region([SEED_MODEL, bad_model], False)

        # Mutating fixed model field inside helper must raise
        mut_model = SEED_MODEL.replace("        pass\n", "        self.layers = ()\n", 1)
        mut_code = placement_mod.region([SEED_MODEL, mut_model], False)
        with self.assertRaisesRegex(ValueError, "fixed runtime field"):
            placement_mod.run_mesh(SEED_SWITCHES["environment"], loader_code, mut_code)

    def test_allocator_pool_bytes_override_and_post_pool_headroom_oom(self):
        cap = placement_mod.PRELOAD_FREE_BYTES
        free = [cap] * 8
        storages = [placement_mod.MODEL_WEIGHT_BYTES_PER_RANK // 60] * 60

        def make_backup_records(n_slots_per_layer):
            # 60 layers * n_slots * 24 MiB (16 MiB w13 + 8 MiB w2)
            per_layer_bytes = n_slots_per_layer * 24 * MIB
            events = []
            finals = {}
            for l in range(60):
                tok = f"bkp_{l}"
                events.append(("malloc", tok, per_layer_bytes))
                finals[tok] = per_layer_bytes
            return [_bs8_record(post_events=events, final_backups=finals) for _ in range(8)]

        # 1) --max-total-tokens 262144 pool (~13.61 GiB): 16 backups/layer (22.5 GiB) fits cleanly (>= 8.0 GiB headroom)!
        pool_262k = 262_144 * 7_680 + 1_032 * 12_211_712
        ok16, res16 = run_allocator(storages, make_backup_records(16), free, None, pool_bytes_override=pool_262k)
        self.assertTrue(ok16, res16)
        self.assertGreaterEqual(res16["summary"]["post_pool_free_gib"], 8.0)

        # 2) --max-total-tokens 262144 --max-mamba-cache-size 128 (~3.33 GiB): 21 backups/layer (29.53 GiB) fits!
        pool_small = 262_144 * 7_680 + 128 * 12_211_712
        ok21, res21 = run_allocator(storages, make_backup_records(21), free, None, pool_bytes_override=pool_small)
        self.assertTrue(ok21, res21)
        self.assertGreaterEqual(res21["summary"]["post_pool_free_gib"], 8.0)

        # 3) Headroom enforcement: 20 backups/layer (28.125 GiB) with pool_262k (~13.61 GiB)
        #    leaves ~3.80 GiB < 8.0 GiB (POST_POOL_NON_PYTORCH_BYTES) -> MUST OOM!
        ok20, res20 = run_allocator(storages, make_backup_records(20), free, None, pool_bytes_override=pool_262k)
        self.assertFalse(ok20)
        self.assertEqual(res20["summary"]["oom_stage"], "post_pool")
        self.assertEqual(res20["summary"]["oom_rank"], 0)
        self.assertAlmostEqual(res20["summary"]["oom_requested_gib"], POST_POOL_NON_PYTORCH_BYTES / GIB, places=2)
        self.assertLess(res20["summary"]["oom_free_gib"], 8.0)

        # 4) Verify CLI --pre-pool-only and --pool-bytes flags
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "storages.json").write_text(json.dumps(storages))
            (root / "records20.json").write_text(json.dumps(make_backup_records(20)))
            (root / "records16.json").write_text(json.dumps(make_backup_records(16)))
            (root / "capacity.json").write_text(json.dumps(free))
            (root / "peers.json").write_text("null")

            out_pre = root / "pre.json"
            proc_pre = subprocess.run(
                [sys.executable, str(ROOT / "gpu_unit/bs8_allocator.py"),
                 str(root / "storages.json"), str(root / "records20.json"),
                 str(root / "capacity.json"), str(root / "peers.json"), str(out_pre),
                 "--pre-pool-only"],
                capture_output=True, text=True,
            )
            self.assertEqual(proc_pre.returncode, 0, proc_pre.stderr)
            pre_data = json.loads(out_pre.read_text())
            self.assertEqual(len(pre_data["available"]), 8)
            self.assertIsNone(pre_data["summary"]["kv_pool_gib"])

            out_ok = root / "ok16.json"
            proc_ok = subprocess.run(
                [sys.executable, str(ROOT / "gpu_unit/bs8_allocator.py"),
                 str(root / "storages.json"), str(root / "records16.json"),
                 str(root / "capacity.json"), str(root / "peers.json"), str(out_ok),
                 "--pool-bytes", str(pool_262k)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr)

            out_oom = root / "oom20.json"
            proc_oom = subprocess.run(
                [sys.executable, str(ROOT / "gpu_unit/bs8_allocator.py"),
                 str(root / "storages.json"), str(root / "records20.json"),
                 str(root / "capacity.json"), str(root / "peers.json"), str(out_oom),
                 "--pool-bytes", str(pool_262k)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc_oom.returncode, 42)
            self.assertEqual(json.loads(out_oom.read_text())["summary"]["oom_stage"], "post_pool")

    def test_bs8_pool_query_parses_flags_and_computes_pool_bytes(self):
        captured = {}

        class FakeServerArgs:
            def __init__(self, **kwargs):
                captured["server_args_kwargs"] = dict(kwargs)

        class FakeContext:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        fake_runtime = SimpleNamespace(
            SpawnRanks=lambda **kw: kw,
            override_platform=lambda **kw: FakeContext(),
            publish=lambda *a, **kw: None,
            get_parallel=lambda: SimpleNamespace(override=lambda **kw: FakeContext()),
            get_schedule=lambda: SimpleNamespace(max_mamba_cache_size=1032),
        )
        fake_kvc_mod = SimpleNamespace(
            get_available_gpu_memory=lambda *a, **kw: 45.0,
            create_memory_pool_configurator=lambda kvc: SimpleNamespace(_cell_size=7_680),
        )
        fake_kvc = SimpleNamespace(
            _resolve_memory_pool_config=lambda preload_gib: SimpleNamespace(
                max_total_num_tokens=262_144,
                max_running_requests=16,
            ),
            mambaish_config=SimpleNamespace(
                mamba2_cache_params=SimpleNamespace(mamba_cache_per_req=12_211_712)
            ),
        )

        fake_modules = {
            "sglang": SimpleNamespace(),
            "sglang.srt": SimpleNamespace(),
            "sglang.srt.runtime_context": fake_runtime,
            "sglang.srt.server_args": SimpleNamespace(ServerArgs=FakeServerArgs),
            "sglang.srt.mem_cache": SimpleNamespace(kv_cache_configurator=fake_kvc_mod),
            "sglang.srt.mem_cache.kv_cache_configurator": fake_kvc_mod,
        }
        manifest = {
            "environment": {},
            "server_args": [
                "--page-size", "64",
                "--scheduler-recv-interval", "32",
                "--max-running-requests", "16",
                "--max-total-tokens", "262144",
                "--mem-fraction-static", "0.80",
                "--max-mamba-cache-size", "256",
                "--mamba-full-memory-ratio", "0.5",
                "--cuda-graph-max-bs", "16",
            ],
        }
        with patch.dict(sys.modules, fake_modules), patch.object(
            pool_query_mod, "cache_configurator", return_value=(SimpleNamespace(), fake_kvc)
        ):
            with pool_query_mod.configured_pool("/model", manifest) as (_, kvc):
                geom = pool_query_mod.query_pool(kvc, [placement_mod.PRELOAD_FREE_BYTES] * 8, [45.0] * 8)

        kw = captured["server_args_kwargs"]
        self.assertEqual(kw["max_running_requests"], 16)
        self.assertEqual(kw["max_total_tokens"], 262144)
        self.assertAlmostEqual(kw["mem_fraction_static"], 0.80)
        self.assertEqual(kw["max_mamba_cache_size"], 256)
        self.assertAlmostEqual(kw["mamba_full_memory_ratio"], 0.5)
        self.assertEqual(kw["cuda_graph_max_bs"], 16)
        self.assertEqual(geom["max_tokens"], 262_144)
        self.assertEqual(geom["max_requests"], 16)
        self.assertEqual(geom["mamba_slots"], 1_032)
        self.assertEqual(geom["pool_bytes"], 262_144 * 7_680 + 1_032 * 12_211_712)

    def test_split_replay_two_phase_allocator_when_pool_sizing_modified(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = _make_seed(root)
            tree = root / "tree"
            shutil.copytree(seed, tree)
            (tree / "switches.json").write_text(json.dumps({
                "environment": dict(SEED_SWITCHES["environment"]),
                "server_args": [
                    "--page-size", "64",
                    "--scheduler-recv-interval", "32",
                    "--max-running-requests", "16",
                    "--max-total-tokens", "262144",
                ],
            }))

            # Create dummy pinned files for split_replay arguments
            inputs = root / "inputs"
            inputs.mkdir()
            for i in range(4):
                (inputs / f"router-step{i}-rank0.pt").write_bytes(b"pt")
            model_cfg = root / "config.json"
            model_cfg.write_text("{}")
            hashes = root / "hashes.json"
            hashes.write_text("[]")
            costs = root / "costs"
            costs.mkdir()
            network = root / "network"
            network.mkdir()
            preload = root / "preload.json"
            preload.write_text(json.dumps([placement_mod.PRELOAD_FREE_BYTES] * 8))
            peers = root / "peers.json"
            peers.write_text("null")

            docker_calls = []
            pool_bytes_val = 262_144 * 7_680 + 1_032 * 12_211_712
            pool_response = {
                "max_tokens": 262_144,
                "max_requests": 16,
                "mamba_slots": 1_032,
                "pool_bytes": pool_bytes_val,
            }

            real_run = subprocess.run

            def fake_subproc_run(cmd, **kwargs):
                if not cmd or cmd[0] != "docker":
                    return real_run(cmd, **kwargs)
                # Extract mount mapping and container script command
                mounts = {}
                for i, tok in enumerate(cmd):
                    if tok == "-v":
                        host, target, *_ = cmd[i + 1].split(":")
                        mounts[target] = Path(host)
                ep = cmd.index("--entrypoint")
                script_cmd = cmd[ep + 3:]
                docker_calls.append(script_cmd)
                script = script_cmd[0]
                if script == "/prepare.py":
                    out = mounts["/out"]
                    (out / "expected-routes.json").write_text("[]")
                    (out / "expected-ids.json").write_text("[]")
                    (out / "expected-weights.json").write_text("[]")
                    for i in range(4):
                        (out / f"router-step{i}-rank0.pt").write_bytes(b"pt")
                elif script == "/adapter/gpu_unit/bs8_pool_query.py" and "--memory" not in script_cmd:
                    (mounts["/out"] / "storages.json").write_text(json.dumps([placement_mod.MODEL_WEIGHT_BYTES_PER_RANK]))
                elif script == "/trusted/gpu_unit/bs8_allocator.py":
                    out_file = mounts["/out"] / Path(script_cmd[5]).name
                    avail = placement_mod.PRELOAD_FREE_BYTES - placement_mod.MODEL_WEIGHT_BYTES_PER_RANK
                    out_file.write_text(json.dumps({
                        "preload": [placement_mod.PRELOAD_FREE_BYTES] * 8,
                        "available": [avail] * 8,
                        "summary": {"pre_pool_free_gib": 45.6, "kv_pool_gib": 13.6, "post_pool_free_gib": 9.0},
                    }))
                elif script == "/adapter/gpu_unit/bs8_pool_query.py" and "--memory" in script_cmd:
                    (mounts["/out"] / "pool.json").write_text(json.dumps(pool_response))
                elif script == "/adapter/gpu_unit/trace_bs8_forward.py":
                    (mounts["/out"] / "raw.jsonl").write_text("{}\n")
                elif script == "/trusted/gpu_unit/price_bs8_forward.py":
                    (mounts["/out"] / "priced.json").write_text(json.dumps({"steps": []}))
                return SimpleNamespace(returncode=0, stderr="")

            args = SimpleNamespace(
                tree=tree, seed=seed, inputs=inputs, model_config=model_cfg, hashes=hashes,
                costs=costs, network=network, preload_bytes=preload, peer_calibration=peers,
                image="test:img", residency=None, dispatch_report=None, expert_grid=None,
                sampled_logprobs=False, sampler_multicast=False,
            )
            fake_img = "sha256:" + "a" * 64
            with patch("bs8_split_replay.subprocess.check_output", return_value=fake_img), \
                    patch("bs8_split_replay.subprocess.run", side_effect=fake_subproc_run):
                res = split_replay(args)

            self.assertEqual(res["pool"], pool_response)
            alloc_cmds = [c for c in docker_calls if c[0] == "/trusted/gpu_unit/bs8_allocator.py"]
            self.assertEqual(len(alloc_cmds), 2)
            self.assertIn("--pre-pool-only", alloc_cmds[0])
            self.assertIn("--pool-bytes", alloc_cmds[1])
            self.assertIn(str(pool_bytes_val), alloc_cmds[1])

            # Verify unmodified switches.json uses legacy single-pass allocator (no --pre-pool-only / --pool-bytes)
            docker_calls.clear()
            args_default = SimpleNamespace(**{**vars(args), "tree": seed})
            with patch("bs8_split_replay.subprocess.check_output", return_value=fake_img), \
                    patch("bs8_split_replay.subprocess.run", side_effect=fake_subproc_run):
                split_replay(args_default)
            alloc_cmds_default = [c for c in docker_calls if c[0] == "/trusted/gpu_unit/bs8_allocator.py"]
            self.assertEqual(len(alloc_cmds_default), 1)
            self.assertNotIn("--pre-pool-only", alloc_cmds_default[0])
            self.assertNotIn("--pool-bytes", alloc_cmds_default[0])

            # Verify low max_tokens (< 65536) raises BS8MemoryError
            pool_response["max_tokens"] = 32768
            with patch("bs8_split_replay.subprocess.check_output", return_value=fake_img), \
                    patch("bs8_split_replay.subprocess.run", side_effect=fake_subproc_run):
                with self.assertRaises(BS8MemoryError):
                    split_replay(args)

    def test_real_h200_oom_interception_and_safe_configurations(self):
        """Verify calibrated 8.0 GiB post-pool headroom + comm staging across Astra R2/R4, Neon R2/R3, and safe configs."""
        self.assertEqual(POST_POOL_NON_PYTORCH_BYTES, 8 * GIB)
        preload = [placement_mod.PRELOAD_FREE_BYTES] * 8
        storages = [placement_mod.MODEL_WEIGHT_BYTES_PER_RANK // 60] * 60
        pool_262k = 262_144 * 7_680 + 1_032 * 12_211_712

        def run_prepare(body, *, server_args=None):
            loader_code = placement_mod.region([SEED_LOADER, SEED_LOADER], True)
            submitted = SEED_MODEL.replace("        pass\n", body, 1)
            prepare_code = placement_mod.region([SEED_MODEL, submitted], False)
            traces = placement_mod.run_mesh(
                SEED_SWITCHES["environment"], loader_code, prepare_code, server_args=server_args
            )
            return replay_events(traces)

        # 1) Astra R2: 0 backups, default KV pool -> PASSES cleanly
        astra_r2_records = run_prepare("        pass\n")
        ok_r2, res_r2 = run_allocator(storages, astra_r2_records, preload, None)
        self.assertTrue(ok_r2, res_r2)
        s_r2 = res_r2["summary"]
        self.assertEqual(s_r2["backup_gib"], 0.0)
        self.assertGreaterEqual(s_r2["post_pool_free_gib"], 20.0)
        self.assertIsNone(s_r2["oom_stage"])
        self.assertIsNone(s_r2["oom_requested_gib"])
        self.assertIsNone(s_r2["oom_free_gib"])

        # 2) Neon R2 (j394): default KV pool (pool_bytes_override=None!), dynamic reserve=4 GiB
        #    via chunk-8 dist.broadcast -> allocates 10 backups/layer (14.062 GiB) + 192 MiB scratch,
        #    leaving 6.448 GiB < 8.0 GiB -> MUST OOM on CPU even with pool_bytes_override=None!
        broadcast_template = """\
        import bs8_device
        import torch.distributed as dist

        moe_mlps = [layer.mlp for layer in self.layers]
        parallel = get_parallel()
        ep_size = parallel.moe_ep_size
        ep_rank = parallel.moe_ep_rank
        ep_group = parallel.moe_ep_group.device_group

        w13_0 = moe_mlps[0].experts.w13_weight
        w2_0 = moe_mlps[0].experts.w2_weight
        dev = w13_0.device
        num_local = int(w13_0.shape[0])

        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(dev)
        free_t = torch.tensor([free_bytes], dtype=torch.int64, device=dev)
        dist.all_reduce(free_t, op=dist.ReduceOp.MIN, group=ep_group)
        min_free = int(free_t.item())

        slot_bytes_per_layer = (
            w13_0[0].numel() * w13_0.element_size()
            + w2_0[0].numel() * w2_0.element_size()
        )
        bytes_per_slot_all = len(moe_mlps) * slot_bytes_per_layer
        reserve_bytes = {reserve_expr}
        usable = max(0, min_free - reserve_bytes - 8 * slot_bytes_per_layer)
        n_slots = min(512 - num_local, usable // bytes_per_slot_all)
        my_rows = bs8_device.port_rows(ep_rank, n_slots)

        my_rows_t = torch.tensor(my_rows, dtype=torch.int64, device=dev)
        all_rows_t = torch.empty((ep_size, n_slots), dtype=torch.int64, device=dev)
        dist.all_gather_into_tensor(all_rows_t, my_rows_t, group=ep_group)
        all_rows = all_rows_t.cpu().tolist()

        needed_by_src = [
            sorted({{
                g % num_local
                for dst_rank in range(ep_size)
                if dst_rank != src_rank
                for g in all_rows[dst_rank]
                if g // num_local == src_rank
            }})
            for src_rank in range(ep_size)
        ]
        my_slots_from_src = []
        for src_rank in range(ep_size):
            if src_rank == ep_rank:
                pairs = [(g % num_local, slot) for slot, g in enumerate(all_rows[ep_rank]) if g // num_local == ep_rank]
            else:
                idx_to_pos = {{idx: pos for pos, idx in enumerate(needed_by_src[src_rank])}}
                pairs = [(idx_to_pos[g % num_local], slot) for slot, g in enumerate(all_rows[ep_rank]) if g // num_local == src_rank]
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
"""
        neon_r2_records = run_prepare(broadcast_template.format(reserve_expr="4 * (1 << 30)"))
        self.assertEqual(len(neon_r2_records[0]["layers"][0]), 64 + 10)
        ok_nr2, res_nr2 = run_allocator(storages, neon_r2_records, preload, None)
        self.assertFalse(ok_nr2, res_nr2)
        s_nr2 = res_nr2["summary"]
        self.assertEqual(s_nr2["oom_stage"], "post_pool")
        self.assertEqual(s_nr2["oom_rank"], 0)
        self.assertAlmostEqual(s_nr2["oom_requested_gib"], 8.0, places=2)
        self.assertAlmostEqual(s_nr2["oom_free_gib"], 6.448, places=2)
        self.assertAlmostEqual(s_nr2["post_pool_backup_gib"], 14.062, places=2)

        # 3) Neon R3 (j395): --max-total-tokens 262144 (~13.612 GiB pool), reserve=3 GiB ->
        #    allocates 18 backups/layer (25.312 GiB) + 192 MiB scratch, leaving ~6.43 GiB < 8.0 GiB -> MUST OOM!
        neon_r3_records = run_prepare(
            broadcast_template.format(reserve_expr="3 * (1 << 30)"),
            server_args={"--max-total-tokens": 262144},
        )
        self.assertEqual(len(neon_r3_records[0]["layers"][0]), 64 + 18)
        ok_nr3, res_nr3 = run_allocator(storages, neon_r3_records, preload, None, pool_bytes_override=pool_262k)
        self.assertFalse(ok_nr3, res_nr3)
        s_nr3 = res_nr3["summary"]
        self.assertEqual(s_nr3["oom_stage"], "post_pool")
        self.assertEqual(s_nr3["oom_rank"], 0)
        self.assertAlmostEqual(s_nr3["oom_requested_gib"], 8.0, places=2)
        self.assertLess(s_nr3["oom_free_gib"], 6.5)
        self.assertAlmostEqual(s_nr3["post_pool_backup_gib"], 25.312, places=2)

        # 4) Astra R4 (j380): default KV pool, 8 backups post-pool via dist.all_gather(w13_list, w13)
        #    -> hits c10d::allgather 8.00 GiB staging buffer OOM!
        astra_r4_body = """\
        import bs8_device
        import torch.distributed as dist

        p = get_parallel()
        ep_rank = p.moe_ep_rank
        ep_group = p.moe_ep_group.device_group
        my_rows = bs8_device.port_rows(ep_rank, 8)
        for layer in self.layers:
            mlp = layer.mlp
            w13 = mlp.experts.w13_weight.data
            w2 = mlp.experts.w2_weight.data
            w13_list = [torch.empty_like(w13) for _ in range(8)]
            dist.all_gather(w13_list, w13, group=ep_group)
            w13_bkp = torch.stack([w13_list[g // 64][g % 64] for g in my_rows], dim=0)
            del w13_list
            w2_list = [torch.empty_like(w2) for _ in range(8)]
            dist.all_gather(w2_list, w2, group=ep_group)
            w2_bkp = torch.stack([w2_list[g // 64][g % 64] for g in my_rows], dim=0)
            del w2_list
            mlp._bs8_banks = (w13_bkp, w2_bkp)
            bs8_device.install(mlp, w13_bkp, w2_bkp)
"""
        astra_r4_records = run_prepare(astra_r4_body)
        self.assertEqual(len(astra_r4_records[0]["layers"][0]), 64 + 8)
        ok_ar4, res_ar4 = run_allocator(storages, astra_r4_records, preload, None)
        self.assertFalse(ok_ar4, res_ar4)
        s_ar4 = res_ar4["summary"]
        self.assertEqual(s_ar4["oom_stage"], "post_pool")
        self.assertEqual(s_ar4["oom_rank"], 0)
        self.assertAlmostEqual(s_ar4["oom_requested_gib"], 8.0, places=2)
        self.assertLess(s_ar4["oom_free_gib"], 8.0)

        # 5) Safe post-pool backups (default KV pool): reserve=6.5 GiB via chunk-8 dist.broadcast ->
        #    picks 8 backups/layer (11.25 GiB) + 192 MiB scratch, leaving 9.261 GiB >= 8.0 GiB -> PASSES!
        safe_post_default = run_prepare(broadcast_template.format(reserve_expr="int(6.5 * (1 << 30))"))
        self.assertEqual(len(safe_post_default[0]["layers"][0]), 64 + 8)
        ok_sp_def, res_sp_def = run_allocator(storages, safe_post_default, preload, None)
        self.assertTrue(ok_sp_def, res_sp_def)
        self.assertGreaterEqual(res_sp_def["summary"]["post_pool_free_gib"], 9.0)
        self.assertIsNone(res_sp_def["summary"]["oom_stage"])

        # 6) Safe post-pool backups (--max-total-tokens 262144): reserve=6.5 GiB via chunk-8 dist.broadcast ->
        #    picks 16 backups/layer (22.5 GiB) + 192 MiB scratch, leaving 9.239 GiB >= 8.0 GiB -> PASSES!
        safe_post_262k = run_prepare(
            broadcast_template.format(reserve_expr="int(6.5 * (1 << 30))"),
            server_args={"--max-total-tokens": 262144},
        )
        self.assertEqual(len(safe_post_262k[0]["layers"][0]), 64 + 16)
        ok_sp_262k, res_sp_262k = run_allocator(
            storages, safe_post_262k, preload, None, pool_bytes_override=pool_262k
        )
        self.assertTrue(ok_sp_262k, res_sp_262k)
        self.assertGreaterEqual(res_sp_262k["summary"]["post_pool_free_gib"], 9.0)
        self.assertIsNone(res_sp_262k["summary"]["oom_stage"])

        # 7) Safe pre-pool backups (8 backups/layer = 11.25 GiB allocated pre-pool before KV pool sizing):
        #    KV pool automatically shrinks while keeping full 20.70 GiB post-pool headroom -> PASSES!
        pre_events, pre_backups = [], {}
        for l in range(60):
            tok = f"pre_bkp_{l}"
            nbytes = 8 * 24 * MIB
            pre_events.append(("malloc", tok, nbytes))
            pre_backups[tok] = nbytes
        safe_pre_records = [
            _bs8_record(pre_events=pre_events, pre_backups=pre_backups, final_backups=pre_backups)
            for _ in range(8)
        ]
        ok_pre, res_pre = run_allocator(storages, safe_pre_records, preload, None)
        self.assertTrue(ok_pre, res_pre)
        self.assertAlmostEqual(res_pre["summary"]["pre_pool_backup_gib"], 11.25, places=2)
        self.assertEqual(res_pre["summary"]["post_pool_backup_gib"], 0.0)
        self.assertGreaterEqual(res_pre["summary"]["post_pool_free_gib"], 20.0)
        self.assertIsNone(res_pre["summary"]["oom_stage"])

        # 8) Excessive pre-pool backups leaving < 8.0 GiB total headroom (even with empty post_events) -> MUST OOM!
        huge_pre = [
            _bs8_record(
                pre_events=[("malloc", "huge_pre", 39 * GIB)],
                pre_backups={"huge_pre": 39 * GIB},
                final_backups={"huge_pre": 39 * GIB},
            )
            for _ in range(8)
        ]
        ok_huge_pre, res_huge_pre = run_allocator(storages, huge_pre, preload, None)
        self.assertFalse(ok_huge_pre, res_huge_pre)
        self.assertEqual(res_huge_pre["summary"]["oom_stage"], "post_pool")
        self.assertAlmostEqual(res_huge_pre["summary"]["oom_requested_gib"], 8.0, places=2)
        self.assertLess(res_huge_pre["summary"]["oom_free_gib"], 8.0)


if __name__ == "__main__":
    unittest.main()
