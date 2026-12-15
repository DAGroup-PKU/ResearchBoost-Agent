"""Unit tests for general BS128 EP8, hierarchical collective decomposition, and clone coverage."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('eval', 'gpu_unit', 'pkg')]

from bs128_device import _qwen_groups
from bs128_frozen import IllegalRevision, PYTHON, SCHEDULER, launch, stage
from bs128_timing import (
    check_coverage,
    is_flat_all_reduce_plan,
    price_layout,
    validate_collective_plan,
)
from transfer_revision import tree_digest


def _flat_plan(nbytes=1048576, shape='128x4096:bfloat16'):
    return {shape: [[['all_reduce', list(range(16)), [nbytes, 'bfloat16']]] for _ in range(16)]}


def _hier_plan(use_sp=True, rows=128):
    nbytes = rows * 4096 * 2
    shard_bytes = nbytes // 8
    pair_bytes = shard_bytes * 2
    shape = f'{rows}x4096:bfloat16'
    per_rank = []
    for r in range(16):
        node = list(range(0, 8)) if r < 8 else list(range(8, 16))
        rail = [r % 8, (r % 8) + 8]
        if use_sp:
            ops = [
                ['sp_reduce_scatter_res', node, [nbytes, 'bfloat16', 32, 256]],
                ['all_gather', rail, [pair_bytes, 'bfloat16']],
                ['torch_add', r, [shard_bytes, 'bfloat16']],
                ['sp_all_gather', node, [nbytes, 'bfloat16', 32, 256]],
            ]
        else:
            ops = [
                ['reduce_scatter', node, [nbytes, 'bfloat16']],
                ['all_gather', rail, [pair_bytes, 'bfloat16']],
                ['torch_add', r, [shard_bytes, 'bfloat16']],
                ['all_gather', node, [nbytes, 'bfloat16']],
            ]
        per_rank.append(ops)
    return {shape: per_rank}


class BS128HierEP8Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _write_switches(self, folder, server_args, environment):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'switches.json').write_text(json.dumps(
            dict(server_args=server_args, environment=environment)
        ))

    def test_launch_general_ep_and_opt_switches(self):
        tree = self.root / 'cand'
        for ep in (1, 2, 4, 8, 16):
            self._write_switches(
                tree,
                ['--ep-size', str(ep), '--page-size', '64'],
                {
                    'SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED': '1',
                    'SGLANG_OPT_ANY_NEW_FLAG': '1',
                    'SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV': '1',
                },
            )
            opts = launch(tree)
            self.assertEqual(opts['ep'], ep)
            self.assertEqual(opts['dp'], 1)
            self.assertEqual(opts['environment']['SGLANG_OPT_ANY_NEW_FLAG'], '1')
            self.assertEqual(opts['environment']['SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV'], '1')

        # Aliases and dp=2 + ep=4/8
        for ep in (1, 2, 4, 8, 16):
            self._write_switches(
                tree,
                [f'--ep={ep}', '--attn-dp-size=2', '--enable-dp-lm-head', '--page-size=64'],
                {'SGLANG_OPT_CUSTOM_MODE': 'fast_v2'},
            )
            opts2 = launch(tree)
            self.assertEqual((opts2['dp'], opts2['ep']), (2, ep))

        # Speculative decoding remains forbidden as IllegalRevision
        for spec_arg in ('--speculative-algorithm=EAGLE', '--mtp-steps=1', '--enable-mtp'):
            self._write_switches(tree, [spec_arg, '--page-size', '64'], {})
            with self.assertRaises(IllegalRevision):
                launch(tree)

        # Reject invalid EP, non-default/unknown native env flags, and uncovered server args
        for bad_args, bad_env in (
            (['--ep-size', '3', '--page-size', '64'], {}),
            (['--ep-size', '6', '--page-size', '64'], {}),
            (['--ep-size', '32', '--page-size', '64'], {}),
            (['--disable-cuda-graph', '--page-size', '64'], {}),
            (['--page-size', '64'], {'SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV': '0'}),
            (['--page-size', '64'], {'SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV': 'false'}),
            (['--page-size', '64'], {'SGLANG_ENABLE_UNKNOWN_FLAG': '1'}),
            (['--page-size', '64'], {'NCCL_DEBUG': 'INFO'}),
            (['--page-size', '64'], {'SGLANG_DISABLE_FA3': '1'}),
            (['--page-size', '64'], {'PYTHONPATH': '/tmp'}),
        ):
            self._write_switches(tree, bad_args, bad_env)
            with self.assertRaises(ValueError):
                launch(tree)

    def test_qwen_groups_ep1_to_ep16_partitioning(self):
        for ep in (1, 2, 4, 8, 16):
            moe_tp = 16 // ep
            for r in range(16):
                g = _qwen_groups(16, r, dp_size=1, ep_size=ep)
                lane = r % moe_tp
                expected_ep = list(range(lane, 16, moe_tp))
                ep_rank = r // moe_tp
                expected_tp = list(range(ep_rank * moe_tp, (ep_rank + 1) * moe_tp))
                self.assertEqual(g['moe_ep_group'].ranks, expected_ep)
                self.assertEqual(g['moe_ep_group'].world_size, ep)
                self.assertEqual(g['moe_ep_group'].rank_in_group, ep_rank)
                self.assertEqual(g['moe_tp_group'].ranks, expected_tp)
                self.assertEqual(g['moe_tp_group'].world_size, moe_tp)
                self.assertEqual(g['moe_tp_group'].rank_in_group, lane)

    def test_collective_plan_validation(self):
        flat = _flat_plan()
        self.assertTrue(is_flat_all_reduce_plan(flat))
        validate_collective_plan(flat)

        hier_sp = _hier_plan(use_sp=True)
        self.assertFalse(is_flat_all_reduce_plan(hier_sp))
        validate_collective_plan(hier_sp)

        hier_nccl = _hier_plan(use_sp=False)
        validate_collective_plan(hier_nccl)

        # Disconnected: node-local only without cross-node rails
        disconnected = {
            '128x4096:bfloat16': [
                [['all_reduce', list(range(8)) if r < 8 else list(range(8, 16)), [1048576, 'bfloat16']]]
                for r in range(16)
            ]
        }
        with self.assertRaisesRegex(ValueError, 'connect all 16 ranks'):
            validate_collective_plan(disconnected)

        # Insufficient cross-node traffic (tiny 64B cross-node rail)
        tiny_cut = _hier_plan(use_sp=True)
        for r in range(16):
            tiny_cut['128x4096:bfloat16'][r][1][2][0] = 64
        with self.assertRaisesRegex(ValueError, 'cross-node traffic'):
            validate_collective_plan(tiny_cut)

        # Participant disagreement
        bad_sym = _hier_plan(use_sp=True)
        bad_sym['128x4096:bfloat16'][0][0][2][0] = 524288
        with self.assertRaisesRegex(ValueError, 'disagree'):
            validate_collective_plan(bad_sym)

    def test_check_coverage_distributed_and_qwen2_moe(self):
        seed = self.root / 'seed'
        (seed / SCHEDULER).parent.mkdir(parents=True)
        (seed / SCHEDULER).write_text('class Scheduler:\n    def run(self):\n        return 1\n')
        ps = seed / PYTHON / 'sglang/srt/distributed/parallel_state.py'
        ps.parent.mkdir(parents=True)
        ps.write_text(
            'class GroupCoordinator:\n'
            '    def all_reduce(self, x):\n'
            '        return x\n'
            '    def broadcast(self, x):\n'
            '        return x\n'
        )
        dc = seed / PYTHON / 'sglang/srt/distributed/device_communicators'
        dc.mkdir(parents=True)
        (dc / '__init__.py').write_text('')
        q2 = seed / PYTHON / 'sglang/srt/models/qwen2_moe.py'
        q2.parent.mkdir(parents=True)
        q2.write_text(
            'class Qwen2MoeSparseMoeBlock:\n'
            '    def forward_normal_dual_stream(self, x):\n'
            '        return x.clone()\n'
            '    def load_weights(self):\n'
            '        return None\n'
        )
        self._write_switches(seed, ['--page-size', '64'], {'SGLANG_OPT_SHARDED_SAMPLER': '1'})
        sha = tree_digest(seed)
        cand = self.root / 'cand'
        stage(seed, cand, sha)

        # Edit parallel_state.all_reduce, add new device_communicator, edit qwen2_moe.forward_normal_dual_stream
        (cand / PYTHON / 'sglang/srt/distributed/parallel_state.py').write_text(
            'class GroupCoordinator:\n'
            '    def all_reduce(self, x):\n'
            '        return x + 0\n'
            '    def broadcast(self, x):\n'
            '        return x\n'
        )
        (cand / PYTHON / 'sglang/srt/distributed/device_communicators/custom_hier.py').write_text(
            'def run_hier(x):\n    return x\n'
        )
        (cand / PYTHON / 'sglang/srt/models/qwen2_moe.py').write_text(
            'class Qwen2MoeSparseMoeBlock:\n'
            '    def forward_normal_dual_stream(self, x):\n'
            '        return x\n'
            '    def load_weights(self):\n'
            '        return None\n'
        )
        self._write_switches(
            cand,
            ['--ep-size', '4', '--page-size', '64'],
            {
                'SGLANG_OPT_SHARDED_SAMPLER': '1',
                'SGLANG_OPT_HIER_AR': '1',
                'SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV': '1',
            },
        )
        matched = launch(cand)

        executed = {
            'sglang/srt/managers/scheduler.py': ['Scheduler.run'],
            'sglang/srt/distributed/parallel_state.py': ['GroupCoordinator.all_reduce'],
            'sglang/srt/distributed/device_communicators/custom_hier.py': ['run_hier'],
            'sglang/srt/models/qwen2_moe.py': ['Qwen2MoeSparseMoeBlock.forward_normal_dual_stream'],
        }
        baseline = {'sglang/srt/managers/scheduler.py': ['Scheduler.run']}
        # Passes when all modified/added modules actually executed
        check_coverage(cand, seed, sha, executed, baseline, matched=matched)

        # Default-true native env flag also passes check_coverage with matched=None
        cand_default_env = self.root / 'cand_default_env'
        stage(seed, cand_default_env, sha)
        self._write_switches(
            cand_default_env,
            ['--page-size', '64'],
            {
                'SGLANG_OPT_SHARDED_SAMPLER': '1',
                'SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV': '1',
            },
        )
        check_coverage(cand_default_env, seed, sha, baseline, baseline, matched=None)

        # Fails if new communicator module was NOT executed
        exec_no_new = dict(executed)
        del exec_no_new['sglang/srt/distributed/device_communicators/custom_hier.py']
        with self.assertRaisesRegex(ValueError, 'unobserved'):
            check_coverage(cand, seed, sha, exec_no_new, baseline, matched=matched)

        # Fails if an unexecuted method in qwen2_moe.py was edited
        (cand / PYTHON / 'sglang/srt/models/qwen2_moe.py').write_text(
            'class Qwen2MoeSparseMoeBlock:\n'
            '    def forward_normal_dual_stream(self, x):\n'
            '        return x\n'
            '    def load_weights(self):\n'
            '        return 42\n'
        )
        with self.assertRaisesRegex(ValueError, 'Unobserved worker operation'):
            check_coverage(cand, seed, sha, executed, baseline, matched=matched)

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'pricing needs numpy')
    def test_h200_ep8_and_hierarchical_collective_pricing(self):
        from decode_costs import kernel_lookup
        from decode_timeline import native_network_lookup, replay_profile

        data = ROOT / 'gpu_unit/data'
        self.assertTrue((data / 'decode_bs128_hier_ep8_sm90.json').is_file())
        kl = kernel_lookup(data)

        # EP16/EP8/EP4/EP2/EP1 MoE lookup
        for ep, inter, slots in ((16, 1024, 32), (8, 512, 64), (4, 256, 128), (2, 128, 256), (1, 64, 512)):
            comp, us = kl('expert_geometry', 0, ((128, 4096, inter, slots, 10), [2] * slots, True))
            self.assertEqual(comp, 'routed_experts', f'ep={ep}')
            self.assertIsNotNone(us, f'ep={ep} missing calibration')
            self.assertTrue(50.0 < us < 1500.0, f'ep={ep} unexpected us={us}')

        # Tensor ops lookup
        _, add_us = kl('torch_add', 0, (131072, 'bfloat16'))
        _, clone_us = kl('tensor_clone', 0, (128, 4096, 'bfloat16'))
        self.assertTrue(0.5 < add_us < 10.0)
        self.assertTrue(0.5 < clone_us < 10.0)

        # Hierarchical sp_collective vs flat 16-rank all_reduce timeline replay
        flat_profile = dict(
            dp=1, device='NVIDIA H200', torch='2.14.1+cu130', nccl=[2, 30, 7],
            ranks=[[dict(op='all_reduce', members=list(range(16)), nbytes=1048576,
                         dtype='bfloat16', rank=r, launches=1,
                         median_us=88.29, samples_us=[88.29] * 9)] for r in range(16)],
        )
        net = native_network_lookup(flat_profile, launches=1, data=data)

        flat_traces = [[('all_reduce', tuple(range(16)), (1048576, 'bfloat16'))] for _ in range(16)]
        hier_sp = _hier_plan(use_sp=True)['128x4096:bfloat16']
        hier_traces = [
            [(op, tuple(t) if isinstance(t, list) else t, tuple(a)) for op, t, a in ops]
            for ops in hier_sp
        ]
        hier_nccl = _hier_plan(use_sp=False)['128x4096:bfloat16']
        nccl_traces = [
            [(op, tuple(t) if isinstance(t, list) else t, tuple(a)) for op, t, a in ops]
            for ops in hier_nccl
        ]

        us_flat = replay_profile(flat_traces, data=data, network=net, kernel=kl)['covered_us']
        us_hier_sp = replay_profile(hier_traces, data=data, network=net, kernel=kl)['covered_us']
        us_hier_nccl = replay_profile(nccl_traces, data=data, network=net, kernel=kl)['covered_us']
        self.assertAlmostEqual(us_flat, 88.29, places=2)
        self.assertTrue(50.0 < us_hier_sp < us_hier_nccl < us_flat)

    def test_price_layout_accepts_ep8_and_hier_collectives(self):
        orders = [list(range(128))]
        plans = [dict(mode='extend', rows=[[r, 0, 64] for r in range(128)])]
        plans.extend(dict(mode='decode', rows=[[r, 64 + j, 65 + j] for r in range(128)]) for j in range(127))
        effects = []
        for i in range(len(plans)):
            effects.extend([[k, i] for k in ('poll', 'ready', 'launch', 'war')])
            if i:
                effects.append(['wait', i - 1])
            effects.append(['sample', i])
        effects.append(['wait', len(plans) - 1])
        for ep in (1, 2, 4, 8, 16):
            trace = dict(
                replicas=[plans],
                events=[[e for e in effects if e[0] not in ('war', 'sample')]],
                effects=[effects],
                topology=[2, 16, ep, 1],
                attention_mesh=[[r, 16, 0, 1] for r in range(16)],
                device=dict(ranks=['a' * 64] * 16, requests=['b' * 64] * 128, orders=orders, ep=ep),
            )
            timeline = dict(
                steps_us=[24000.0] * 127,
                rank_kernel_work_us=[15000.0] * 16,
                collectives_per_rank=[dict(sp_reduce_scatter_res=120, all_gather=121, sp_all_gather=120)] * 16,
            )
            ref = dict(device=trace['device'], timeline=timeline)
            host = dict(dp=1, interval=1, ranks=[[[[1.0, 1.0]] * 32 for _ in range(7)] for _ in range(16)])
            out = price_layout(trace, ref, [64] * 128, host, dict(dp=1, ep=ep, interval=1))
            self.assertEqual(out['ep_size'], ep)
            self.assertAlmostEqual(out['covered_steady_step_us'], 24000.0)

    def test_launch_and_groups_attn_cp2(self):
        tree = self.root / 'cand_cp2'
        self._write_switches(
            tree,
            ['--ep-size', '8', '--attn-cp-size', '2', '--mm-enable-dp-encoder', '--page-size', '64'],
            {'SGLANG_OPT_TWO_NODE_AR': '1'},
        )
        opts = launch(tree)
        self.assertEqual((opts['dp'], opts['ep'], opts['attn_cp'], opts['mm_enable_dp_encoder']), (1, 8, 2, True))

        # Bare attn_cp=2 without --mm-enable-dp-encoder is admitted by launch() so real SGLang
        # model init can reject it as invalid_candidate rather than coverage_gap.
        self._write_switches(tree, ['--ep-size', '8', '--attn-cp-size', '2', '--page-size', '64'], {})
        opts_bare = launch(tree)
        self.assertEqual((opts_bare['dp'], opts_bare['ep'], opts_bare['attn_cp']), (1, 8, 2))
        self.assertNotIn('mm_enable_dp_encoder', opts_bare)

        # dp=2 + attn_cp=2 is uncovered; attn_cp=4 is uncovered
        for bad_args in (
            ['--attn-dp-size', '2', '--enable-dp-lm-head', '--attn-cp-size', '2', '--page-size', '64'],
            ['--attn-cp-size', '4', '--page-size', '64'],
        ):
            self._write_switches(tree, bad_args, {})
            with self.assertRaises(ValueError):
                launch(tree)

        # Verify _qwen_groups with attn_cp_size=2 matches parallel_state.py
        for r in range(16):
            g = _qwen_groups(16, r, dp_size=1, ep_size=8, attn_cp_size=2)
            expected_attn_tp = list(range(0, 8)) if r < 8 else list(range(8, 16))
            expected_attn_cp = [r % 8, (r % 8) + 8]
            self.assertEqual(g['attn_tp_group'].ranks, expected_attn_tp)
            self.assertEqual(g['attn_tp_group'].world_size, 8)
            self.assertEqual(g['attn_tp_group'].rank_in_group, r % 8)
            self.assertEqual(g['attn_cp_group'].ranks, expected_attn_cp)
            self.assertEqual(g['attn_cp_group'].world_size, 2)
            self.assertEqual(g['attn_cp_group'].rank_in_group, r // 8)

    def test_collective_plan_attn_tp_and_custom_ar_v2(self):
        plan = _hier_plan(use_sp=True)
        plan['attn_tp:128x4096:bfloat16'] = [
            [['custom_ar_v2', list(range(0, 8)) if r < 8 else list(range(8, 16)), [1048576, 'bfloat16']]]
            for r in range(16)
        ]
        validate_collective_plan(plan)

        flat_cp2 = _flat_plan()
        flat_cp2['attn_tp:128x4096:bfloat16'] = plan['attn_tp:128x4096:bfloat16']
        self.assertTrue(is_flat_all_reduce_plan(flat_cp2))
        validate_collective_plan(flat_cp2)

        # Cross-node attn_tp op must be rejected
        bad_cross = dict(flat_cp2)
        bad_cross['attn_tp:128x4096:bfloat16'] = [
            [['all_reduce', list(range(16)), [1048576, 'bfloat16']]] for _ in range(16)
        ]
        with self.assertRaisesRegex(ValueError, 'crosses nodes'):
            validate_collective_plan(bad_cross)

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'pricing needs numpy')
    def test_attn_tp8_bs128_h200_calibration_and_price_layout(self):
        from decode_costs import kernel_lookup
        from decode_timeline import native_network_lookup, replay_profile

        data = ROOT / 'gpu_unit/data'
        kl = kernel_lookup(data)

        # New attn_tp=8, bs=128 projections & GDN recurrence
        for shape, lo, hi in (
            ((128, 4096, 2560), 5.0, 20.0),
            ((128, 4096, 16), 2.0, 15.0),
            ((128, 1024, 4096), 2.0, 15.0),
        ):
            comp, us = kl('projection', 'test', shape)
            self.assertIsNotNone(us, f'missing projection {shape}')
            self.assertTrue(lo < us < hi, f'unexpected projection {shape}: {us}')
        comp, gdn_us = kl('gdn_geometry', 0, (128, 2, 8, 128, 128))
        self.assertEqual(comp, 'gdn_recurrence')
        self.assertTrue(15.0 < gdn_us < 35.0, f'unexpected gdn_us={gdn_us}')

        # Existing attn_tp=16 projections & GDN stay untouched
        _, orig_gdn = kl('gdn_geometry', 0, (128, 1, 4, 128, 128))
        self.assertAlmostEqual(orig_gdn, 11.79600041359663, places=6)

        # 8-GPU intra-node CustomAllReduceV2 NVLS multicast pricing
        flat_profile = dict(
            dp=1, device='NVIDIA H200', torch='2.14.1+cu130', nccl=[2, 30, 7],
            ranks=[[dict(op='all_reduce', members=list(range(16)), nbytes=1048576,
                         dtype='bfloat16', rank=r, launches=1,
                         median_us=88.29, samples_us=[88.29] * 9)] for r in range(16)],
        )
        net = native_network_lookup(flat_profile, launches=1, data=data)
        car2_traces = [
            [('custom_ar_v2', tuple(range(0, 8)) if r < 8 else tuple(range(8, 16)), (1048576, 'bfloat16'))]
            for r in range(16)
        ]
        us_car2 = replay_profile(car2_traces, data=data, network=net, kernel=kl)['covered_us']
        self.assertTrue(10.0 < us_car2 < 25.0, f'unexpected custom_ar_v2 us={us_car2}')

        # price_layout with attn_cp=2
        orders = [list(range(128))]
        plans = [dict(mode='extend', rows=[[r, 0, 64] for r in range(128)])]
        plans.extend(dict(mode='decode', rows=[[r, 64 + j, 65 + j] for r in range(128)]) for j in range(127))
        effects = []
        for i in range(len(plans)):
            effects.extend([[k, i] for k in ('poll', 'ready', 'launch', 'war')])
            if i:
                effects.append(['wait', i - 1])
            effects.append(['sample', i])
        effects.append(['wait', len(plans) - 1])
        trace = dict(
            replicas=[plans],
            events=[[e for e in effects if e[0] not in ('war', 'sample')]],
            effects=[effects],
            topology=[2, 16, 8, 1],
            attn_cp_size=2,
            attention_mesh=[[r % 8, 8, 0, 1] for r in range(16)],
            device=dict(ranks=['a' * 64] * 16, requests=['b' * 64] * 128, orders=orders, ep=8, attn_cp=2),
        )
        timeline = dict(
            steps_us=[22000.0] * 127,
            rank_kernel_work_us=[15000.0] * 16,
            collectives_per_rank=[dict(custom_ar_v2=60, sp_reduce_scatter_res=61, all_gather=62, sp_all_gather=61)] * 16,
        )
        ref = dict(device=trace['device'], timeline=timeline)
        host = dict(dp=1, interval=1, ranks=[[[[1.0, 1.0]] * 32 for _ in range(7)] for _ in range(16)])
        out = price_layout(trace, ref, [64] * 128, host, dict(dp=1, ep=8, attn_cp=2, interval=1))
        self.assertEqual((out['ep_size'], out['attention_tp'], out['attn_cp_size']), (8, 8, 2))
        self.assertAlmostEqual(out['covered_steady_step_us'], 22000.0)

    def test_launch_dp2_with_and_without_dp_lm_head(self):
        tree = self.root / 'cand_dp2_nolm'
        # dp=2 without --enable-dp-lm-head
        for args in (
            ['--attn-dp-size', '2', '--ep-size', '16', '--page-size', '64'],
            ['--dp-size', '2', '--enable-dp-attention', '--ep-size', '8', '--page-size', '64'],
        ):
            self._write_switches(tree, args, {'SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV': '1'})
            opts = launch(tree)
            self.assertEqual(opts['dp'], 2)
            self.assertIs(opts['dp_lm_head'], False)

        # dp=2 with --enable-dp-lm-head
        self._write_switches(
            tree,
            ['--attn-dp-size', '2', '--enable-dp-lm-head', '--ep-size', '16', '--page-size', '64'],
            {},
        )
        opts_lm = launch(tree)
        self.assertEqual(opts_lm['dp'], 2)
        self.assertIs(opts_lm['dp_lm_head'], True)

        # dp=1 must not carry dp_lm_head and must reject --enable-dp-lm-head
        self._write_switches(tree, ['--page-size', '64'], {})
        opts_dp1 = launch(tree)
        self.assertEqual(opts_dp1['dp'], 1)
        self.assertNotIn('dp_lm_head', opts_dp1)
        self._write_switches(tree, ['--enable-dp-lm-head', '--page-size', '64'], {})
        with self.assertRaises(ValueError):
            launch(tree)

    def test_check_coverage_qwen3_5_and_dp_lm_head(self):
        seed = self.root / 'seed_q35'
        (seed / SCHEDULER).parent.mkdir(parents=True)
        (seed / SCHEDULER).write_text('class Scheduler:\n    def run(self):\n        return 1\n')
        q35 = seed / PYTHON / 'sglang/srt/models/qwen3_5.py'
        q35.parent.mkdir(parents=True)
        q35.write_text(
            'class Qwen3_5ForCausalLM:\n'
            '    def prepare_before_cuda_graph_capture(self, runner):\n'
            '        return 0\n'
            '    def load_weights(self):\n'
            '        return None\n'
        )
        self._write_switches(seed, ['--page-size', '64'], {})
        sha = tree_digest(seed)
        cand = self.root / 'cand_q35'
        stage(seed, cand, sha)

        # Edit executed prepare_before_cuda_graph_capture + dp=2 without --enable-dp-lm-head
        (cand / PYTHON / 'sglang/srt/models/qwen3_5.py').write_text(
            'class Qwen3_5ForCausalLM:\n'
            '    def prepare_before_cuda_graph_capture(self, runner):\n'
            '        return 45\n'
            '    def load_weights(self):\n'
            '        return None\n'
        )
        self._write_switches(cand, ['--attn-dp-size', '2', '--ep-size', '16', '--page-size', '64'], {})
        matched = launch(cand)
        self.assertIs(matched['dp_lm_head'], False)

        executed = {
            'sglang/srt/managers/scheduler.py': ['Scheduler.run'],
            'sglang/srt/models/qwen3_5.py': ['Qwen3_5ForCausalLM.prepare_before_cuda_graph_capture'],
        }
        baseline = {'sglang/srt/managers/scheduler.py': ['Scheduler.run']}
        check_coverage(cand, seed, sha, executed, baseline, matched=matched)

        # Mismatched dp_lm_head must fail
        with self.assertRaises(ValueError):
            check_coverage(cand, seed, sha, executed, baseline, matched=dict(matched, dp_lm_head=True))

        # Editing unexecuted function in qwen3_5.py must fail
        (cand / PYTHON / 'sglang/srt/models/qwen3_5.py').write_text(
            'class Qwen3_5ForCausalLM:\n'
            '    def prepare_before_cuda_graph_capture(self, runner):\n'
            '        return 45\n'
            '    def load_weights(self):\n'
            '        return 1\n'
        )
        with self.assertRaisesRegex(ValueError, 'Unobserved worker operation'):
            check_coverage(cand, seed, sha, executed, baseline, matched=matched)

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'pricing needs numpy')
    def test_gdn_fused_in_proj_and_dp2_no_dp_lm_head_pricing(self):
        from decode_costs import kernel_lookup
        from decode_timeline import native_network_lookup, replay_profile

        data = ROOT / 'gpu_unit/data'
        self.assertTrue((data / 'decode_bs128_gdn_fused_proj_sm90.json').is_file())
        kl = kernel_lookup(data)

        # Calibrated fused GDN projections
        for shape in ((64, 4096, 2576), (128, 4096, 2576), (128, 4096, 1288)):
            comp, us = kl('projection', 'gdn_packed_input', shape)
            self.assertEqual(comp, 'gdn_packed_input')
            self.assertIsNotNone(us, f'missing fused projection {shape}')
            self.assertTrue(5.0 < us < 20.0, f'unexpected fused projection {shape}: {us}')

        # Existing separate projections stay untouched
        _, orig_qkvz = kl('projection', 'gdn_qkvz', (64, 4096, 2560))
        self.assertAlmostEqual(orig_qkvz, 9.708799918492636, places=6)

        # Calibrated dp_scatter copy for dp=2 without --enable-dp-lm-head
        comp, copy_us = kl(
            'logits_copy',
            'aten.copy_.default',
            (64, 248320, 248320, 1, 'torch.bfloat16', 'torch.bfloat16'),
        )
        self.assertEqual(comp, 'aten.copy_.default')
        self.assertIsNotNone(copy_us)
        self.assertTrue(5.0 < copy_us < 100.0, f'unexpected dp_scatter copy_us={copy_us}')

        # DP=2 collective profile without 16-rank all_reduce or 63.6 MiB all_gather falls back
        # to real 2-node 16-GPU RoCE xnode curves while keeping calibrated 1 MiB all_gather exact.
        dp2_profile = dict(
            dp=2, device='NVIDIA H200', torch='2.14.1+cu130', nccl=[2, 30, 7],
            ranks=[[dict(op='all_gather', members=list(range(16)), nbytes=1048576,
                         dtype='bfloat16', rank=r, launches=1,
                         median_us=104.48, samples_us=[104.48] * 9)] for r in range(16)],
        )
        net = native_network_lookup(dp2_profile, launches=1, data=data)
        self.assertAlmostEqual(net('all_gather', tuple(range(16)), (1048576, 'bfloat16')), 104.48, places=6)
        ar_us = net('all_reduce', tuple(range(16)), (1048576, 'bfloat16'))
        ag_logits_us = net('all_gather', tuple(range(16)), (63569920, 'bfloat16'))
        self.assertTrue(50.0 < ar_us < 120.0, f'unexpected 16-rank 1MiB all_reduce={ar_us}')
        self.assertTrue(200.0 < ag_logits_us < 500.0, f'unexpected 16-rank 63.6MB all_gather={ag_logits_us}')

        # Full replay_profile with DP=2 no-dp-lm-head LM head path
        lm_traces = [[
            ('all_reduce', tuple(range(16)), (1048576, 'bfloat16')),
            ('lm_head_mm', 'torch.bfloat16', (128, 4096, 15520)),
            ('all_gather', tuple(range(16)), (63569920, 'bfloat16')),
            ('logits_copy', 'aten.clone.default', (128, 16, 15520, 15520, 1986560, 1, 'torch.bfloat16', 'torch.bfloat16')),
            ('logits_copy', 'aten.copy_.default', (64, 248320, 248320, 1, 'torch.bfloat16', 'torch.bfloat16')),
            ('logits_copy', 'aten._to_copy.default', (64, 248320, 248320, 1, 'torch.bfloat16', 'torch.float32')),
            ('sampling', 'dense_sampling', (64, 248320, 20, 0.95)),
        ] for _ in range(16)]
        lm_us = replay_profile(lm_traces, data=data, network=net, kernel=kl)['covered_us']
        self.assertTrue(1300.0 < lm_us < 1700.0, f'unexpected DP=2 no-dp-lm-head tail={lm_us}')


if __name__ == '__main__':
    unittest.main()
