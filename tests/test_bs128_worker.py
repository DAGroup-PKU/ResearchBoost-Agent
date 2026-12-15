"""Regression checks for the production worker boundary, without importing submitted Python."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'eval'))
import bs128_cpu_worker as worker
from bs128_frozen import SCHEDULER, identity, materialize_prompts, stage
from bs128_timing import check_coverage, windows, check_order
from transfer_revision import tree_digest


EXECUTED = {'sglang/srt/managers/scheduler.py': ['Scheduler.event_loop_overlap']}

SCHEDULER_FIXTURE = """class Scheduler:
    def event_loop_overlap(self):
        while self.running:
            batch = self.get_next_batch()
            if self.last_batch:
                self.process_batch_result(self.last_batch)
            self.last_batch = batch

    def is_disable_overlap_for_batch(self, batch):
        return batch is None

    def prefill_budget(self):
        chunked_prefill_size = self.chunked_prefill_size
        return chunked_prefill_size

    def run_batch(self, batch):
        return self.worker.run(batch)
"""


def events(n, drain):
    calls = []
    for step in range(n):
        calls.extend([['poll', step], ['ready', step], ['launch', step], ['war', step]])
        if step and (not drain or step == 1):
            calls.append(['wait', step-1])
        calls.append(['sample', step])
        if drain and step:
            calls.append(['wait', step])
    if not drain:
        calls.extend([['poll', n], ['wait', n-1]])
    return calls


def trace(length, digest, prompts, drain=False):
    plans = [dict(mode='extend', rows=[[r, 0, length] for r in range(128)])]
    plans.extend(dict(mode='decode', rows=[[r, length+i, length+i+1] for r in range(128)]) for i in range(127))
    for i, plan in enumerate(plans):
        plan['sampled'] = [9+(r*17+i*13)%128 for r in range(128)]
        plan['committed'] = [[token] for token in plan['sampled']]
    calls = events(128, drain)
    return dict(replicas=[plans], topology=[2,16,16,1], effects=[calls], executed=EXECUTED,
                attention_mesh=[[r,16,0,1] for r in range(16)],
                events=[[e for e in calls if e[0] not in ('war','sample')]],
                scheduler_sha256=digest, prompts_sha256=sha256(prompts).hexdigest(),
                device=dict(requests=[str(r) for r in range(128)], ranks=list(range(16))))


class BS128Worker(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.seed = self.root / 'seed'
        (self.seed / SCHEDULER).parent.mkdir(parents=True)
        if seed_path := os.getenv('BS128_TEST_SEED'):
            for rel in ('switches.json', SCHEDULER):
                shutil.copyfile(Path(seed_path) / rel, self.seed / rel)
        else:
            (self.seed / SCHEDULER).write_text(SCHEDULER_FIXTURE)
            (self.seed / 'switches.json').write_text(json.dumps(
                dict(environment={}, server_args=['--page-size', '64'])))
        (self.seed / 'link').symlink_to('switches.json')
        self.sha = tree_digest(self.seed)
        self.tree = self.root / 'frozen'
        stage(self.seed, self.tree, self.sha)
        self.data = b'{"prompt_length":32}'
        self.prompts = materialize_prompts(self.data)
        self.host = self.root / 'host.json'
        phases = [[[[2.,3.]]*32 for _ in range(7)] for _ in range(16)]
        self.host.write_text(json.dumps(dict(dp=1, interval=1, ranks=phases,
            architectures=['Qwen3_5MoeForConditionalGeneration'], text_config=dict(
                num_experts=512, num_experts_per_tok=10, num_hidden_layers=60, hidden_size=4096))))
        self.cfg = dict(image='pinned', judge=self.host, model_config=self.host,
                        seed=self.seed, seed_sha256=self.sha, schedule_objective=True,
                        workloads=[sha256(self.data).hexdigest()], host_profile=self.host,
                        collective_profile=self.host, fa3_profile=self.host)
        from bs128_frozen import IMAGE_ID
        self.image = IMAGE_ID

    def test_wrong_image_or_model_is_not_priced(self):
        wrong = 'sha256:f0eb7ee2d3b9' + '0'*52
        with patch.object(worker.subprocess, 'check_output', side_effect=[self.image, wrong]):
            with self.assertRaises(ValueError):
                worker.native_image('wrong-fixture')
        with self.assertRaises(ValueError):
            identity(self.tree, self.data, self.host, self.host, wrong, self.prompts)
        config = json.loads(self.host.read_text())
        config['architectures'] = ['Qwen3ForCausalLM']
        self.host.write_text(json.dumps(config))
        with self.assertRaises(ValueError):
            identity(self.tree, self.data, self.host, self.host, self.image, self.prompts)

    def test_reference_cannot_silently_import_candidate(self):
        from verify_bs128_native import check_source
        sources = dict(scheduler='a', implementation='b')
        row = dict(rank=0, phase='stock', scheduler='/stock/scheduler.py', implementation='/stock/qwen3_5.py',
                   scheduler_sha256='a', implementation_sha256='b', geometry=[60,512,4096,10],
                   architectures=['Qwen3_5MoeForConditionalGeneration'], load_format='auto',
                   model_path='/opt/researchboost/assets/Qwen3.5-397B-A17B', model_sha256='c')
        check_source(row, 'stock', 0, 'c', sources)
        for change in (dict(scheduler='/cand/scheduler.py'), dict(load_format='dummy'),
                       dict(implementation_sha256='other'), dict(model_path='/other')):
            with self.assertRaises(ValueError):
                check_source(dict(row, **change), 'stock', 0, 'c', sources)

    def edit(self):
        p = self.tree / SCHEDULER
        text = p.read_text()
        start = text.index('    def event_loop_overlap(self)')
        stop = text.index('    def is_disable_overlap_for_batch(', start)
        loop = text[start:stop].replace('if self.last_batch:',
            'if self.last_batch and len(self.result_queue) > (batch is not None):')
        loop = loop.replace('            self.last_batch = batch\n',
            '            self.last_batch = batch\n'
            '            if batch and batch.forward_mode.is_decode():\n'
            '                pop_and_process()\n')
        p.write_text(text[:start] + loop + text[stop:])

    def test_shared_workload(self):
        rows = json.loads(self.prompts)
        self.assertEqual(len(rows), 128)
        self.assertEqual([len(row['input_ids']) for row in rows], [32]*128)
        self.assertEqual(self.prompts, materialize_prompts(self.prompts))
        self.assertEqual(self.prompts, materialize_prompts(self.data))
        self.assertNotEqual(self.prompts, materialize_prompts(b'{"prompt_length":32,"seed":2}'))
        rows[5]['input_ids'][0] = False
        with self.assertRaises(ValueError):
            materialize_prompts(json.dumps(rows).encode())

    def test_source_and_layout_boundaries(self):
        self.assertTrue((self.tree / 'link').is_symlink())
        self.assertEqual(tree_digest(self.tree), self.sha)
        self.edit()
        self.assertNotEqual(tree_digest(self.tree), self.sha)
        check_coverage(self.tree, self.seed, self.sha, EXECUTED, EXECUTED)
        with self.assertRaises(ValueError):
            stage(self.tree, self.root / 'copy', self.sha)
        s = self.tree / 'switches.json'
        old = s.read_bytes()
        value = json.loads(old)
        value['server_args'] += ['--dp-size','2','--enable-dp-attention','--enable-dp-lm-head']
        s.write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            check_coverage(self.tree, self.seed, self.sha, EXECUTED, EXECUTED)
        s.write_bytes(old)
        p = self.tree / SCHEDULER
        p.write_text(p.read_text().replace('chunked_prefill_size = self.chunked_prefill_size',
                                           'chunked_prefill_size = min(6144, self.chunked_prefill_size)'))
        with self.assertRaises(ValueError):
            check_coverage(self.tree, self.seed, self.sha, EXECUTED, EXECUTED)

    def test_helper_extraction_equivalent_wait_and_unobserved_work(self):
        path = self.tree / SCHEDULER
        original = path.read_text()
        helper = path.with_name('batch_presence.py')
        helper.write_text('def has_batch(batch):\n    return bool(batch)\n')
        (self.tree / 'unseen.txt').write_text('not imported')
        for expression in ('from .batch_presence import has_batch\n            if has_batch(self.last_batch):',
                           'if bool(self.last_batch) is True:'):
            path.write_text(original.replace('if self.last_batch:', expression))
            self.assertNotEqual(path.read_text(), original)
            check_coverage(self.tree, self.seed, self.sha, EXECUTED, EXECUTED)
        # Replaced launchers must not pass on the strength of CPU stubs.
        path.write_text(original.replace('def run_batch(', 'def deleted_batch('))
        with self.assertRaisesRegex(ValueError, 'Unobserved worker operation'):
            check_coverage(self.tree, self.seed, self.sha, EXECUTED, EXECUTED)
        path.write_text(original)
        model = path.parent.parent / 'models' / 'qwen3_5.py'
        model.parent.mkdir()
        model.write_text('def forward(): return None')
        with self.assertRaisesRegex(ValueError, 'unobserved'):
            check_coverage(self.tree, self.seed, self.sha, EXECUTED, EXECUTED)

    def test_numerical_frontier_tracks_ownership_and_split(self):
        baseline = trace(32, 's', self.prompts)
        lengths = [32] * 128
        graph = worker.numeric_graph(baseline, lengths)
        self.assertEqual(graph['ends'], [[32], [32]])
        plans = baseline['replicas'][0]
        split = []
        for owner in range(2):
            rows = [dict(mode='extend', rows=[[owner, 0, 16]])]
            for plan in plans:
                rows.append(dict(mode=plan['mode'], rows=deepcopy(plan['rows'][owner::2][::-1])))
            rows[1]['rows'][-1][1] = 16
            split.append(rows)
        dp = dict(baseline, topology=[2,16,16,2], replicas=split,
                  attention_mesh=[[r%8,8,r//8,2] for r in range(16)])
        worker.validate_trace(dp, lengths, 2, 's')
        actual = worker.numeric_graph(dp, lengths)
        self.assertEqual(actual['ends'], [[16,32], [16,32]])
        self.assertEqual(actual['prefill'][1][-1], 1)
        self.assertEqual(actual['decode'][0][0], 126)
        dp['attention_mesh'][8][2] = 0
        with self.assertRaises(worker.Unsupported):
            worker.numeric_graph(dp, lengths)

    def test_pricer_consumes_events_not_claims(self):
        self.edit()
        def replay(tree, prompts, cfg, options, image, **kw):
            sig = sha256((tree / SCHEDULER).read_bytes()).hexdigest()
            value = trace(32, sig, prompts, drain=tree == self.tree)
            if kw.get('trusted'):
                self.assertEqual(tree, self.seed)
                value.update(covered_device_us=10., control_us=[10.]*7)
            else:
                value.update(covered_device_us=.1, valid=True)
            return value
        with patch.object(worker.subprocess, 'check_output', return_value=self.image), patch.object(worker, 'replay', replay):
            a = worker.check(self.seed, self.data, self.cfg)
            b = worker.check(self.tree, self.data, self.cfg)
            self.assertAlmostEqual(a['elapsed_ms'], .010)
            self.assertAlmostEqual(b['elapsed_ms'], .015)
            self.assertNotEqual(a['tree_sha256'], b['tree_sha256'])
            with self.assertRaises(worker.Unsupported):
                worker.check(self.tree, self.data, dict(self.cfg, schedule_objective=False))

    def test_missing_cost_does_not_erase_equivalence_or_create_a_score(self):
        path = self.tree / SCHEDULER
        path.with_name('batch_presence.py').write_text('def has_batch(batch): return bool(batch)\n')
        path.write_text(path.read_text().replace('if self.last_batch:',
                        'from .batch_presence import has_batch\n            if has_batch(self.last_batch):'))
        sidecar = self.root / 'missing.trace.json'
        def replay(tree, prompts, cfg, options, image, **kw):
            self.assertTrue(kw['device'])
            self.assertFalse(kw.get('trusted'))
            return trace(32, sha256((tree / SCHEDULER).read_bytes()).hexdigest(), prompts)
        with patch.object(worker.subprocess, 'check_output', return_value=self.image), patch.object(worker, 'replay', replay):
            with self.assertRaisesRegex(worker.Unsupported, 'timing inputs'):
                worker.check(self.tree, self.data, dict(self.cfg, fa3_profile=None), trace_path=sidecar)
        record = json.loads(sidecar.read_text())
        self.assertTrue(all(record['observed_equivalence'].values()))
        self.assertIsNone(record['elapsed_ms'])
        self.assertIsNone(record['kl'])

    def test_tape_never_mounted_without_an_external_pin(self):
        bad = {sha256(self.data).hexdigest():dict(path=self.host, sha256='0'*64)}
        with patch.object(worker.subprocess, 'run') as run:
            with self.assertRaisesRegex(worker.Unsupported, 'operator pin'):
                worker.numeric_audit(dict(self.cfg, numeric_profiles=bad), self.data, self.image, [])
            run.assert_not_called()

    def test_coverage_and_fences(self):
        original = trace(32, 's', self.prompts)
        original.update(covered_device_us=10., control_us=[10.]*7)
        for key in ('requests','ranks'):
            changed = deepcopy(original)
            changed['device'][key][0] = 'changed'
            with self.assertRaises(ValueError):
                worker.price(changed, original, [32]*128, self.cfg)
        changed = deepcopy(original)
        changed['replicas'][0][1]['rows'].pop()
        with self.assertRaises(worker.Unsupported):
            worker.validate_trace(changed, [32]*128, 1, 's')
        for kind in ('war', 'sample', 'launch', 'wait'):
            removed = deepcopy(original)
            removed['effects'][0].remove([kind, 48])
            with self.assertRaises(ValueError):
                worker.price(removed, original, [32]*128, self.cfg)
        changed = deepcopy(original)
        changed['replicas'][0][1]['sampled'][0] += 1
        with self.assertRaises(ValueError):
            worker.price(changed, original, [32]*128, self.cfg)
        with self.assertRaises(ValueError):
            check_order(original['replicas'][0], original['events'][0][:-1], original['effects'][0])
        with self.assertRaises(ValueError):
            windows([], 0, [], 1.)

    def test_forcing_separates_chunk_samples_from_commits(self):
        plans = [dict(mode='extend', rows=[[0, 0, 8]], sampled=[9], committed=[[]])]
        for step in range(128):
            tokens = [9 + ((step+1)*13) % 128, 9 + (17+step*13) % 128]
            plans.append(dict(mode='decode' if step else 'extend', sampled=tokens,
                              rows=[[0, 8, 16+step], [1, 0, 16+step]], committed=[[t] for t in tokens]))
        record = dict(replicas=[plans])
        report = worker.forcing_audit(record, [16,16])
        self.assertEqual(report['split_mismatch_requests'], 1)
        self.assertEqual(report['unsplit_mismatch_requests'], 0)
        self.assertEqual(report['synthetic_forcing_mismatches'], 128)
        plans[0]['committed'] = [[9]]
        with self.assertRaises(worker.Unsupported):
            worker.forcing_audit(record, [16,16])

    def test_calibration_not_mounted_with_candidate(self):
        with patch.object(worker.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '{}')) as call:
            worker.replay(self.tree, self.prompts, self.cfg, worker.launch(self.tree), self.image, device=True)
            args = call.call_args.args[0]
            self.assertFalse(any('/trusted/' in a or '/gpu_unit/data' in a for a in args))
        with self.assertRaises(worker.Unsupported):
            worker.replay(self.tree, self.prompts, self.cfg, worker.launch(self.tree), self.image, trusted=True)

    def test_grid_cannot_extrapolate_or_substitute_dtype(self):
        from bs128_fa3 import LAYOUT, cost
        from types import SimpleNamespace
        rows = [dict(rows=128, q_heads=2, kv_heads=1, page_size=64, decode_steps=step,
                     sequence_lengths=[64+step]*128, max_length=64+step,
                     page_geometry=[64, 128*((127+step)//64), 128],
                     samples_us=[float(step)]*11, median_us=float(step)) for step in range(1, 128)]
        report = dict(layout=dict(LAYOUT), capability=[9, 0], prompts_sha256='a', probe_sha256='b', entries=rows)
        pages = SimpleNamespace(allocated_pages=lambda lens, size, step: step,
                                page_geometry=lambda step, lens, size: (64, 128*((127+step)//64), 128))
        with patch.dict(sys.modules, decode_page_table=pages):
            def price_grid():
                return cost(report, 'a', [64]*128, (64, 256, 128), 'b')
            self.assertEqual(price_grid(), 64.)
            report['layout']['dtype'] = 'bf16'
            with self.assertRaises(ValueError):
                price_grid()
            report['layout'] = dict(LAYOUT)
            rows[10]['sequence_lengths'][9] += 1
            with self.assertRaises(ValueError):
                price_grid()
            rows.pop()
            with self.assertRaises(ValueError):
                price_grid()

    def test_native_prefill_layout_is_observed_not_a_verdict(self):
        cpu = trace(32, 's', self.prompts)
        file = self.root / 'prefill-spans-node0.jsonl'
        rows = [json.dumps([i, [[0, 32]]]) for i in range(127)]
        file.write_text('\n'.join(rows))
        with self.assertRaises(worker.Unsupported):
            worker.compare_prefill(self.root, cpu, 1)
        rows.append(json.dumps([127, [[0, 16], [16, 32]]]))
        file.write_text('\n'.join(rows))
        self.assertEqual(worker.compare_prefill(self.root, cpu, 1),
                         dict(native_prompt_matches=128, changed_prefill_requests=1, changed_replica_requests=0))

    def test_native_stage_uses_cpu_trace_and_identical_prompt_bytes(self):
        self.edit()
        expected = identity(self.tree, self.data, self.host, self.host, self.image, self.prompts)
        cpu_trace = self.root / 'trace.json'
        cpu_trace.write_text(json.dumps(dict(identity=expected)))
        workload = self.root / 'workload.json'
        workload.write_bytes(self.data)
        receipt = self.root / 'receipt.json'
        stage_path = self.root / 'native'
        launcher = [sys.executable, str(ROOT / 'eval/bs128_frozen.py')]
        inputs = ['--workload', workload, '--judge', self.host, '--model', self.host,
                  '--image', self.image, '--receipt', receipt]
        result = subprocess.run([*launcher, self.tree, '--stage', stage_path, '--sha256',
                                 expected['tree_sha256'], '--cpu-trace', cpu_trace, *inputs],
                                check=True, capture_output=True)
        self.assertEqual(result.stdout.strip(), b'1')
        self.assertEqual(json.loads(receipt.read_bytes()), expected)
        self.assertEqual((self.root / 'prompts.json').read_bytes(), self.prompts)
        self.assertEqual(tree_digest(stage_path), tree_digest(self.tree))
        verify = [*launcher, stage_path, '--verify-staged', *inputs]
        subprocess.run(verify, check=True)
        (self.root / 'prompts.json').write_bytes(b'[]')
        self.assertNotEqual(subprocess.run(verify, capture_output=True).returncode, 0)

    def test_native_binds_both_nodes_to_token_digest(self):
        expected = identity(self.tree, self.data, self.host, self.host, self.image, self.prompts)
        for rank in (0, 1):
            record = dict(expected)
            if rank:
                record['prompts_sha256'] = 'wrong'
            (self.root / f'completed-r{rank}.json').write_text(json.dumps(record))
        with self.assertRaises(worker.Unsupported):
            worker.measured(self.root, expected, {})

    def test_dp4_launch_trace_and_price_layout(self):
        from bs128_fa3 import decode_orders, layout as fa3_layout
        from bs128_frozen import launch as bs128_launch
        from bs128_timing import price_layout

        s = self.tree / 'switches.json'
        s.write_text(json.dumps(dict(
            environment={'SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED': '1', 'SGLANG_OPT_SHARDED_SAMPLER': '1'},
            server_args=['--page-size', '64', '--ep-size', '16', '--enable-dp-attention', '--dp-size', '4'],
        )))
        opts = bs128_launch(self.tree)
        self.assertEqual((opts['dp'], opts['ep'], opts['dp_lm_head']), (4, 16, False))
        self.assertEqual(fa3_layout(4)['tp'], 4)
        self.assertEqual(fa3_layout(4)['rows'], 32)
        self.assertEqual(fa3_layout(4)['q_heads'], 8)

        # Also accept --enable-dp-lm-head with dp=4
        s.write_text(json.dumps(dict(
            environment={},
            server_args=['--page-size', '64', '--ep-size', '16', '--enable-dp-attention', '--dp-size', '4', '--enable-dp-lm-head'],
        )))
        self.assertTrue(bs128_launch(self.tree)['dp_lm_head'])

        lengths = [32] * 128
        replicas, evs, effs = [], [], []
        for owner in range(4):
            rids = list(range(owner, 128, 4))
            plans = [dict(mode='extend', rows=[[r, 0, 32] for r in rids])]
            plans.extend(dict(mode='decode', rows=[[r, 32 + i, 33 + i] for r in rids]) for i in range(127))
            for i, plan in enumerate(plans):
                plan['sampled'] = [9 + (r * 17 + i * 13) % 128 for r in rids]
                plan['committed'] = [[t] for t in plan['sampled']]
            calls = events(128, False)
            replicas.append(plans)
            effs.append(calls)
            evs.append([e for e in calls if e[0] not in ('war', 'sample')])
        mesh = [[r % 4, 4, r // 4, 4] for r in range(16)]
        orders = [list(range(owner, 128, 4)) for owner in range(4)]
        dp4_trace = dict(
            replicas=replicas, topology=[2, 16, 16, 4], effects=effs, executed=EXECUTED,
            attention_mesh=mesh, events=evs, scheduler_sha256='s',
            prompts_sha256=sha256(self.prompts).hexdigest(),
            device=dict(requests=[str(r) for r in range(128)], ranks=list(range(16)), orders=orders, dp_lm_head=False),
        )
        worker.validate_trace(dp4_trace, lengths, 4, 's', ep=16)
        self.assertEqual(decode_orders(dp4_trace, lengths), orders)
        g = worker.numeric_graph(dp4_trace, lengths)
        self.assertEqual(len(g['prefill']), 4)
        self.assertEqual(len(g['decode']), 4)

        timeline = dict(
            steps_us=[20000.0] * 127,
            rank_kernel_work_us=[10000.0] * 16,
            collectives_per_rank=[dict(all_gather=121, reduce_scatter=120, all_reduce=1)] * 16,
            rank_comm_total_us=[9000.0] * 16,
            rank_comm_xnode_us=[7500.0] * 16,
            rank_comm_intranode_us=[1500.0] * 16,
        )
        host = dict(dp=4, interval=1, ranks=[[[[10.0, 20.0]] * 32 for _ in range(7)] for _ in range(16)])
        out = price_layout(dp4_trace, dict(device=dp4_trace['device'], timeline=timeline), lengths, host, opts)
        self.assertEqual((out['dp'], out['attn_tp'], out['ep']), (4, 4, 16))
        self.assertFalse(out['dp_lm_head'])
        self.assertAlmostEqual(out['comm_xnode_us'], 7500.0, places=3)
        self.assertAlmostEqual(out['comm_intranode_us'], 1500.0, places=3)
        self.assertEqual(out['comm_ops_per_step'], 242)


if __name__ == '__main__':
    unittest.main()
