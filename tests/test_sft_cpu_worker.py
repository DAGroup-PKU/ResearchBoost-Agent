"""Exercise native revisions through the production SFT CLI, never a reduced mesh."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'eval'))
from sft_source import (BUCKETS, MOE, PIPELINE, CORE, GROUPED_MM, stage_candidate, IllegalRevision,
                        IncorrectWork, UnsupportedRevision, checked_settings, edit_footprint)
from sft_split_replay import check_execution
from sft_work_check import _program, _reconcile_rank
from transfer_revision import tree_digest


# Prefetch a bounded chain before the first bucket becomes ready. No edits to
# Megatron's collective implementation or to the launcher are required.
PREFETCH = (BUCKETS,
            '        if not self.param_gather_dispatched:\n            self.start_param_sync()',
            '''        def prefetch_window(head):
            for depth in range(3):
                if head is None:
                    break
                if not head.param_gather_dispatched:
                    head.start_param_sync()
                head = head.next_param_gather_bucket_group
        prefetch_window(self)
        skip_next_bucket_dispatch = True''')

DUAL_SITE = (MOE, '((layer_number - 1) % _moe_every == 0)',
             '((layer_number - 1) % _moe_every < 3)')
BAD_CONSTRUCTOR = (MOE, '        self.router = self.submodules.router(',
                   '        self.router = self.submodules.experts(')

# Swap two local checkpoint positions on each rank relative to three-of-four.
RECOMPUTE = (MOE, '        self.router.set_layer_number(layer_number)',
             '''        self.router.set_layer_number(layer_number)
        if layer_number is not None and hasattr(self, 'moe_layer_recompute'):
            local = (layer_number - 1) % 24
            frontier = [i for i in range(24) if i % 4 < 3]
            frontier[-1] = 19
            self.moe_layer_recompute = local in frontier
            return''')

# Reach the production mesh even though the separate numeric job has only 3
# microbatches. Dropping a gradient is not a valid speedup.
DROP_BACKWARD = (PIPELINE, '        backward_func = backward_step\n\n    recv_tensor_shapes',
                 '''        backward_func = backward_step
        if num_microbatches == 8:
            backward_func = lambda *args: None

    recv_tensor_shapes''')

BAD_PRIMITIVE = (CORE / 'pipeline_parallel/schedules.py',
                 '        torch.autograd.backward(output_tensor[0], grad_tensors=output_tensor_grad[0])',
                 '        return None')


HELPER = PIPELINE.with_name('windowed_pass.py')
SELECTOR = (PIPELINE, '            forward_backward_func = forward_backward_pipelining_without_interleaving',
            '''            from .windowed_pass import selected_pass
            forward_backward_func = selected_pass''')
REORDER = (PIPELINE, '''    input_tensors = None
    output_tensors = None
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")''',
           '''    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")
    output_tensors, input_tensors = (None, None)''')
KERNEL = (GROUPED_MM, 'class DeviceTorch:', '')  # Entire pinned asset, not the schedule that invokes it.
UNSEEN = (CORE / 'not_loaded.py', '', 'def unused(): return 42\n')


def revision(seed, dest, edit):
    name, old, new = edit
    shutil.copytree(seed, dest, symlinks=True)
    path = dest / name
    if edit is UNSEEN:
        path.write_text(new)
        return tree_digest(dest)
    path.chmod(0o644)
    text = path.read_text()
    if edit is KERNEL:
        path.write_text(text + '\nraise AssertionError("modified kernel")\n')
        return tree_digest(dest)
    if text.count(old) != (2 if edit is DUAL_SITE else 1):
        raise AssertionError(f'Unexpected edit anchors in {path}')
    path.write_text(text.replace(old, new))
    if edit is SELECTOR:
        # Extract both backward call sites to a previously unknown module. Its
        # import of backward_step must see the same phase hook as the caller.
        path.write_text(path.read_text().replace('        backward_func = backward_step\n\n    recv_tensor_shapes',
                                                '        from .windowed_pass import run_backward as backward_func\n\n    recv_tensor_shapes'))
        (dest / HELPER).write_text('''from . import schedules
from .schedules import backward_step

def selected_pass(**kw):
    return schedules.forward_backward_pipelining_without_interleaving(**kw)

def run_backward(*tensors):
    for phase in (backward_step,):
        return phase(*tensors)
''')
    if edit in (PREFETCH, SELECTOR, REORDER):
        # Exercise framework edits with a fitting checkpoint policy.
        moe = dest / MOE
        moe.chmod(0o644)
        moe.write_text(moe.read_text().replace(*DUAL_SITE[1:]))
    return tree_digest(dest)


class SourcePartition(unittest.TestCase):
    def test_opaque_methods_and_pinned_primitive(self):
        seed = ROOT / 'public-seed'
        if os.getenv('SFT_WORKER_CONFIG'):
            seed = Path(json.loads(Path(os.environ['SFT_WORKER_CONFIG']).read_text())['trusted_seed'])
        if not (seed / PIPELINE).exists():
            self.skipTest('Pinned public seed not installed')
        digest = tree_digest(seed)
        for edit in (DUAL_SITE, PREFETCH, RECOMPUTE, DROP_BACKWARD, BAD_PRIMITIVE, BAD_CONSTRUCTOR,
                     SELECTOR, REORDER, KERNEL, UNSEEN):
            with self.subTest(path=edit[0]), tempfile.TemporaryDirectory() as tmp:
                parent = Path(tmp).resolve()
                src, dst = parent / 'candidate', parent / 'staged'
                identity = revision(seed, src, edit)
                if edit is KERNEL:
                    with self.assertRaises(IllegalRevision):
                        stage_candidate(src, seed, dst, identity, digest)
                else:
                    stage_candidate(src, seed, dst, identity, digest)
                    self.assertEqual((dst / edit[0]).read_bytes(), (src / edit[0]).read_bytes())
                    self.assertNotEqual(identity, digest)
                    self.assertEqual(identity, tree_digest(dst))


class IndependentChecks(unittest.TestCase):
    def test_worker_status_and_unchanged_full_tree(self):
        from sft_cpu_worker import score
        from blind_loop import Observation
        payload = b'synthetic-geometry'
        identity = sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            seed = root / 'seed'
            seed.mkdir()
            initial = dict(environment={}, train_args=[])
            (seed / 'switches.json').write_text(json.dumps(initial))
            (seed / GROUPED_MM).parent.mkdir(parents=True)
            (seed / GROUPED_MM).write_text('pinned = True\n')
            digest = tree_digest(seed)
            config = dict(trusted_seed=str(seed), trusted_seed_sha256=digest,
                          paths=dict(numerical_reference=str(root)), image='unused',
                          workloads={identity: dict(paths={}, router_seed=122)})
            tree = root / 'proposal'
            shutil.copytree(seed, tree)
            (tree / 'new_module.py').write_text('raise RuntimeError("do not import on host")\n')
            edits = edit_footprint(tree, seed)
            module = '/seed/new_module.py'
            empty = dict(lines=[], guarded=[], bodies=[], defines_functions=False)
            with self.assertRaises(UnsupportedRevision):
                check_execution(edits, [{module: empty}])
            check_execution(edits, [{module: dict(empty, lines=[1])}])
            with self.assertRaises(UnsupportedRevision):
                check_execution(edits, [{module: dict(empty, lines=[1], defines_functions=True)}])
            for flags in (dict(environment={'SLIME_NEW_POLICY': '1'}), dict(train_args=['--novel-pp-policy'])):
                (tree / 'switches.json').write_text(json.dumps({**initial, **flags}))
                result = score(tree, payload, config)
                self.assertEqual(result.pop('workload_sha256'), identity)
                observed = Observation(**result)
                self.assertEqual(observed.failure, 'unsupported')
                self.assertFalse(observed.valid)
                self.assertIsNone(observed.elapsed_ms)
            (tree / 'switches.json').write_text(json.dumps(dict(initial, train_args=[
                '--decoder-first-pipeline-num-layers', '21'])))
            checked_settings(tree, seed)
            (tree / GROUPED_MM).write_text('pinned = False\n')
            self.assertEqual(score(tree, payload, config)['failure'], 'invalid_candidate')
            (tree / GROUPED_MM).write_bytes((seed / GROUPED_MM).read_bytes())
            (tree / 'sitecustomize.py').write_text('pass\n')
            self.assertEqual(score(tree, payload, config)['failure'], 'invalid_candidate')

    def test_missing_phase_and_dependency(self):
        row = dict(layers=list(range(1, 22)), rank=0, checkpoint=[], microbatches=8,
                   pipeline_trace=[], phase_spans=[])
        stream = []
        for i in range(8):
            for op in ('forward', 'backward'):
                if op == 'backward':
                    stream.extend([dict(peer=8, send_mb=i), dict(peer=8, recv_mb=i)])
                row['pipeline_trace'].append([op, i, int(op == 'forward'), 0])
                row['phase_spans'].append([len(stream), len(stream)+1])
                stream.append(dict(primitive=op))
        self.assertEqual(len(_program(stream, row, 0)['steps']), 32)
        with self.assertRaises(UnsupportedRevision):
            _program(stream, dict(row, pipeline_trace=row['pipeline_trace'][:-1]), 0)
        with self.assertRaises(IncorrectWork):
            _program(stream, dict(row, pipeline_trace=row['pipeline_trace'][:-1],
                                  phase_spans=row['phase_spans'][:-1]), 0)
        stream[1], stream[2] = stream[2], stream[1]
        with self.assertRaises(IncorrectWork):
            _program(stream, row, 0)

    def test_ddp_relocation_and_unknown_tensor_effect(self):
        gather = dict(launch=0, op='gather', async_op=True, bucket=[1, 0])
        wait = dict(wait=0)
        op = dict(primitive='compute')
        expected = [op, gather, wait, op]
        moved = [gather, op, wait, op]
        row = dict(phase_spans=[[0, 4]], saved_peak_bytes=1, schedule_peak_delta_bytes=2,
                   device_work_sha256='tensor-work')
        actual, _ = _reconcile_rank(moved, row, expected, row.copy())
        self.assertEqual(actual, moved)
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank(moved, dict(row, device_work_sha256='unmodeled'), expected, row.copy())
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank([gather, op, op, wait], row, expected, row.copy())

    def test_checked_settings_hybrid_optimizer_and_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            seed = root / 'seed'
            seed.mkdir()
            initial = dict(
                environment={
                    'SLIME_RECOMPUTE_GDN': '1',
                    'SLIME_RECOMPUTE_MOE_EVERY': '4',
                    'SLIME_SKIP_INTERSTEP_EMPTY_CACHE': '1',
                    'SLIME_TORCH_GROUPED_MM': '1',
                    'SLIME_FAST_CONV1D_CP': '1',
                },
                train_args=['--recompute-granularity', 'selective', '--recompute-modules', 'moe_act', 'layernorm'],
            )
            (seed / 'switches.json').write_text(json.dumps(initial))
            (seed / 'model.py').write_text('x = 1\n')
            tree = root / 'cand'
            shutil.copytree(seed, tree)

            # Removing SLIME_RECOMPUTE_GDN under selective recompute must fail closed.
            bad_env = dict(initial['environment'])
            bad_env.pop('SLIME_RECOMPUTE_GDN')
            (tree / 'switches.json').write_text(json.dumps(dict(environment=bad_env, train_args=initial['train_args'])))
            with self.assertRaises(UnsupportedRevision):
                checked_settings(tree, seed)

            # Full recompute + --use-precision-aware-optimizer + OMP_NUM_THREADS + candidate SLIME_* referenced in code.
            (tree / 'model.py').write_text("import os\nx = os.environ.get('SLIME_CUSTOM_RESERVE', '0')\n")
            good_env = {
                'SLIME_CUSTOM_RESERVE': '42',
                'OMP_NUM_THREADS': '8',
                'SLIME_SKIP_INTERSTEP_EMPTY_CACHE': '1',
                'SLIME_TORCH_GROUPED_MM': '1',
                'SLIME_FAST_CONV1D_CP': '1',
            }
            good_args = [
                '--recompute-granularity', 'full',
                '--recompute-method', 'uniform',
                '--recompute-num-layers', '1',
                '--optimizer-cpu-offload',
                '--use-precision-aware-optimizer',
                '--overlap-cpu-optimizer-d2h-h2d',
            ]
            (tree / 'switches.json').write_text(json.dumps(dict(environment=good_env, train_args=good_args)))
            checked_settings(tree, seed)

            # Invalid OMP_NUM_THREADS fails closed.
            (tree / 'switches.json').write_text(json.dumps(dict(
                environment=dict(good_env, OMP_NUM_THREADS='0'), train_args=good_args)))
            with self.assertRaises(UnsupportedRevision):
                checked_settings(tree, seed)

            # Unreferenced SLIME_* key fails closed even when other Python files are edited.
            (tree / 'switches.json').write_text(json.dumps(dict(
                environment=dict(good_env, SLIME_UNREFERENCED='1'), train_args=good_args)))
            with self.assertRaises(UnsupportedRevision):
                checked_settings(tree, seed)

    def test_hybrid_grid_pricing_and_coverage_bounds(self):
        sys.path.insert(0, str(ROOT / 'gpu_unit'))
        sys.path.insert(0, str(ROOT / 'pkg'))
        from price_sft_optimizer import price_hybrid_optimizer

        grid = dict(
            schema='sft_hybrid_opt_grid_v1',
            workers=8,
            entries=[
                dict(actual_fraction=f, pin_fp32_master=True, omp_threads=8, batched_16m=True,
                     us_per_gparam=12_000.0 + 300_000.0 * f)
                for f in (0.0, 0.25, 0.5, 0.75, 1.0)
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / 'train_hybrid_opt_grid_sm90.json').write_text(json.dumps(grid))
            # 20M CPU (batched 2x10M) + 20M GPU = 40M total (fraction 0.5)
            trace = [
                ['stream', 0], ['stream', 1], ['stream', 2],
                ['host_elements', 20_000_000],
                ['launch', 1, 'd2h_fp32', [10_000_000]],
                ['launch', 1, 'd2h_fp32', [10_000_000]],
                ['record', 6, 1],
                ['launch', 0, 'cuda', [10_000_000, 10_000_000]],
                ['launch', 0, 'cast', [10_000_000]],
                ['launch', 0, 'cast', [10_000_000]],
                ['synchronize', 6],
                ['launch', 0, 'cpu', [10_000_000, 10_000_000]],
                ['launch', 2, 'h2d', [10_000_000]],
                ['launch', 2, 'h2d', [10_000_000]],
            ]
            placement = dict(
                fraction=0.5, actual_fraction=0.5, gradient_dtype='torch.float32',
                overlap=True, pin_grad=True, pin_param=True,
                pin_fp32_master=True, omp_threads=8, batched_16m=True,
            )
            us, summary = price_hybrid_optimizer(trace, placement, data, 8, 40_000_000)
            self.assertAlmostEqual(us, (12_000.0 + 150_000.0) * 0.04, places=3)
            self.assertEqual(summary['gpu_elements'], 20_000_000)
            self.assertEqual(summary['max_h2d_numel'], 10_000_000)

            # Uncalibrated omp_threads fails closed.
            with self.assertRaises(ValueError):
                price_hybrid_optimizer(trace, dict(placement, omp_threads=4), data, 8, 40_000_000)

            # Missing GPU cast fails closed.
            with self.assertRaises(ValueError):
                price_hybrid_optimizer([r for r in trace if not (r[0] == 'launch' and r[2] == 'cast')],
                                       placement, data, 8, 40_000_000)

            # Claiming batched_16m=False on batched trace fails closed.
            with self.assertRaises(ValueError):
                price_hybrid_optimizer(trace, dict(placement, batched_16m=False), data, 8, 40_000_000)

            # Full-offload unpinned 1-thread per-param mode MUST use HybridGridCost (with full-scale
            # NUMA/DRAM validation anchor) rather than legacy 16 GiB price_trace when the grid is present.
            full_offload_trace = [
                ['stream', 0], ['stream', 1], ['stream', 2],
                ['host_elements', 7_631_970_624],
                ['launch', 1, 'd2h_fp32', [7_631_970_624]],
                ['record', 5, 1],
                ['synchronize', 5],
                ['launch', 0, 'cpu', [7_631_970_624]],
                ['launch', 2, 'h2d', [7_631_970_624]],
            ]
            full_offload_placement = dict(
                fraction=1.0, actual_fraction=1.0, gradient_dtype='torch.float32',
                overlap=True, pin_grad=True, pin_param=True,
                pin_fp32_master=False, omp_threads=1, batched_16m=False,
            )
            real_data = ROOT / 'gpu_unit' / 'data'
            full_us, full_summary = price_hybrid_optimizer(
                full_offload_trace, full_offload_placement, real_data, 8, 7_631_970_624
            )
            self.assertEqual(full_summary['host_elements'], 7_631_970_624)
            # Full-scale 7.63B H200 anchor is ~4.986 s/Gparam (~38.05s), NOT legacy 16 GiB ~12.95s!
            self.assertGreater(full_us, 35_000_000.0)
            self.assertLess(full_us, 42_000_000.0)

    def test_reconcile_rank_optimizer_diff_checks_omp(self):
        op = dict(primitive='compute')
        base = dict(phase_spans=[[0, 1]], saved_peak_bytes=1, schedule_peak_delta_bytes=2,
                    device_work_sha256='ok', optimizer_elements=100,
                    optimizer_placement=dict(fraction=1.0, omp_threads=1),
                    optimizer_trace=[], optimizer_live_bytes=dict(cuda={}, cpu={}),
                    optimizer_step_peak=dict(cuda=dict(extra_peak_bytes=0)))
        prop = dict(base, optimizer_placement=dict(fraction=0.5, omp_threads=8),
                    optimizer_live_bytes=dict(cuda=dict(master=200), cpu=dict(master=200)))
        _, reconciled = _reconcile_rank([op], prop, [op], base.copy(),
                                        allow_optimizer_diff=True, expected_omp_threads=8)
        self.assertEqual(reconciled['optimizer_placement']['fraction'], 0.5)
        self.assertEqual(reconciled['optimizer_live_bytes']['cuda']['master'], 200)
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank([op], prop, [op], base.copy(),
                            allow_optimizer_diff=True, expected_omp_threads=1)

    def test_edit_footprint_skips_docstring_only_hunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            seed, cand = root / 'seed', root / 'cand'
            seed.mkdir()
            (seed / 'mod.py').write_text('def f():\n    """Old doc."""\n    return 1\n')
            shutil.copytree(seed, cand)
            (cand / 'mod.py').write_text('def f():\n    """New doc.\n\n    More details.\n    """\n    return 1\n')
            self.assertEqual(edit_footprint(cand, seed), {})
            (cand / 'mod.py').write_text('def f():\n    """New doc."""\n    return 2\n')
            self.assertEqual(edit_footprint(cand, seed), {'/seed/mod.py': dict(intervals=[[3, 3]], added=False)})

    def test_streamed_cuda_adam_trace_verification_and_pricing(self):
        sys.path.insert(0, str(ROOT / 'gpu_unit'))
        sys.path.insert(0, str(ROOT / 'pkg'))
        from price_sft_optimizer import price_hybrid_optimizer, verify_hybrid_trace

        grid = dict(
            schema='sft_hybrid_opt_grid_v1',
            workers=8,
            entries=[
                dict(actual_fraction=f, pin_fp32_master=True, omp_threads=8, batched_16m=True,
                     us_per_gparam=12_000.0 + 800_000.0 * f)
                for f in (0.0, 0.25, 0.5, 0.75, 1.0)
            ],
            streamed_cuda_adam=dict(
                workers=8,
                entries=[
                    dict(actual_fraction=f, pin_fp32_master=True, batched_16m=True, streamed_depth=3,
                         us_per_gparam=12_000.0 + 400_000.0 * f)
                    for f in (0.0, 0.25, 0.5, 0.75, 1.0)
                ],
                depth_controls=[
                    dict(actual_fraction=f, pin_fp32_master=True, batched_16m=True, streamed_depth=2,
                         us_per_gparam=12_000.0 + 450_000.0 * f)
                    for f in (0.5, 1.0)
                ],
                full_scale_validation=[
                    dict(actual_fraction=0.5, pin_fp32_master=True, batched_16m=True, streamed_depth=3,
                         total_numel=7_634_681_856, us_per_gparam=(12_000.0 + 200_000.0) * 1.25),
                    dict(actual_fraction=1.0, pin_fp32_master=True, batched_16m=True, streamed_depth=3,
                         total_numel=7_634_681_856, us_per_gparam=(12_000.0 + 400_000.0) * 1.20),
                ],
            ),
        )

        # Build a 4-batch streamed trace with depth=3: 80M host (4 batches of 2x10M) + 80M GPU = 160M total.
        trace = [
            ['stream', 0], ['stream', 1], ['stream', 2],
            ['host_elements', 80_000_000],
            ['launch', 0, 'cuda', [40_000_000, 40_000_000]],
            ['launch', 0, 'cast', [40_000_000]],
            ['launch', 0, 'cast', [40_000_000]],
        ]
        done = [None, None, None]
        for i in range(4):
            j = i % 3
            if done[j] is not None:
                trace.append(['wait', done[j], 2])
            for _ in range(2):
                trace.append(['launch', 2, 'h2d_fp32', [10_000_000]])
                trace.append(['launch', 2, 'h2d_fp32', [1]])
                trace.append(['launch', 2, 'h2d_fp32', [10_000_000]])
                trace.append(['launch', 2, 'h2d_fp32', [10_000_000]])
            trace.append(['wait_stream', 0, 2])
            trace.append(['launch', 0, 'cuda', [10_000_000, 10_000_000]])
            trace.append(['launch', 0, 'cast', [10_000_000]])
            trace.append(['launch', 0, 'cast', [10_000_000]])
            trace.append(['wait_stream', 1, 0])
            for _ in range(2):
                trace.append(['launch', 1, 'd2h_fp32', [10_000_000]])
                trace.append(['launch', 1, 'd2h_fp32', [1]])
                trace.append(['launch', 1, 'd2h_fp32', [10_000_000]])
                trace.append(['launch', 1, 'd2h_fp32', [10_000_000]])
            ev = len(trace)
            trace.append(['record', ev, 1])
            done[j] = ev
        end_ev = len(trace)
        trace.append(['record', end_ev, 1])
        trace.append(['synchronize', end_ev])

        summary = verify_hybrid_trace(trace, 160_000_000)
        self.assertEqual(summary['update_mode'], 'streamed_cuda_adam')
        self.assertEqual(summary['observed_streamed_depth'], 3)
        self.assertTrue(summary['observed_batched_16m'])
        self.assertEqual(summary['max_streamed_batch_numel'], 20_000_000)

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / 'train_hybrid_opt_grid_sm90.json').write_text(json.dumps(grid))
            placement = dict(
                fraction=0.5, actual_fraction=0.5, gradient_dtype='torch.float32',
                overlap=True, pin_grad=True, pin_param=True,
                pin_fp32_master=True, pin_host_state=True, omp_threads=8,
                batched_16m=True, update_mode='streamed_cuda_adam', streamed_depth=3,
            )
            us, _ = price_hybrid_optimizer(trace, placement, data, 8, 160_000_000)
            self.assertAlmostEqual(us, (12_000.0 + 200_000.0) * 0.16, places=3)

            # Unpinned host moments fail closed.
            with self.assertRaises(ValueError):
                price_hybrid_optimizer(trace, dict(placement, pin_host_state=False), data, 8, 160_000_000)
            # Mismatched depth fails closed.
            with self.assertRaises(ValueError):
                price_hybrid_optimizer(trace, dict(placement, streamed_depth=2), data, 8, 160_000_000)
            # Mismatched update_mode fails closed.
            with self.assertRaises(ValueError):
                price_hybrid_optimizer(trace, dict(placement, update_mode='cpu_adam'), data, 8, 160_000_000)
            # Incomplete H2D (skipping moments) fails closed.
            short_h2d = [r for r in trace if not (r[0] == 'launch' and r[2] == 'h2d_fp32' and r[3] == [10_000_000])]
            with self.assertRaises(ValueError):
                verify_hybrid_trace(short_h2d, 160_000_000)

    def test_package_relative_import_loader_and_stream_events(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest('PyTorch not installed locally')
        sys.path.insert(0, str(ROOT / 'pkg'))
        from megatron_optimizer_worker import Streams, load_hybrid_optimizer, infer_streamed_depth

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tag, val in (('a', 11), ('b', 22)):
                pkg = root / tag / 'megatron/core/optimizer/cpu_offloading'
                pkg.mkdir(parents=True)
                (pkg / 'helper.py').write_text(f'VALUE = {val}\n')
                (pkg / 'hybrid_optimizer.py').write_text(
                    'import torch\n'
                    'from .helper import VALUE\n'
                    'class HybridDeviceOptimizer:\n'
                    '    value = VALUE\n'
                )
                streams = Streams()
                cls = load_hybrid_optimizer(pkg / 'hybrid_optimizer.py', streams)
                self.assertEqual(cls.value, val)

        # Verify Stream.wait_event and Stream.synchronize record valid trace events.
        trace = []
        streams = Streams(trace)
        s1 = streams.Stream()
        ev = s1.record_event()
        streams.current_stream().wait_event(ev)
        s1.synchronize()
        self.assertEqual([row[0] for row in trace], ['stream', 'stream', 'record', 'wait', 'record', 'synchronize'])
        self.assertEqual(infer_streamed_depth(trace), 0)

    def test_new_file_env_and_early_return_fallback_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            seed, cand = root / 'seed', root / 'cand'
            seed.mkdir()
            initial = dict(
                environment={
                    'SLIME_RECOMPUTE_GDN': '1',
                    'SLIME_RECOMPUTE_MOE_EVERY': '4',
                    'SLIME_SKIP_INTERSTEP_EMPTY_CACHE': '1',
                    'SLIME_TORCH_GROUPED_MM': '1',
                    'SLIME_FAST_CONV1D_CP': '1',
                },
                train_args=['--recompute-granularity', 'full', '--recompute-method', 'uniform', '--recompute-num-layers', '1'],
            )
            (seed / 'switches.json').write_text(json.dumps(initial))
            (seed / 'opt.py').write_text(
                'class Opt:\n'
                '    def step(self):\n'
                '        return 1\n'
                '    def existing(self):\n'
                '        return 42\n'
            )
            shutil.copytree(seed, cand)
            (cand / 'helper.py').write_text(
                'import os\n'
                'def run_fast():\n'
                '    return os.getenv("SLIME_NEW_STREAM_MODE") == "1"\n'
            )
            (cand / 'opt.py').write_text(
                'class Opt:\n'
                '    def _fallback(self):\n'
                '        return 99\n'
                '    def step(self):\n'
                '        if True:\n'
                '            return 2\n'
                '        return self._fallback()\n'
                '    def existing(self):\n'
                '        return 42\n'
                '    def _dead(self):\n'
                '        return 0\n'
            )
            env = dict(initial['environment'], SLIME_NEW_STREAM_MODE='1')
            (cand / 'switches.json').write_text(json.dumps(dict(environment=env, train_args=initial['train_args'])))
            checked_settings(cand, seed)
            edits = edit_footprint(cand, seed)
            self.assertIn('/seed/helper.py', edits)
            self.assertTrue(edits['/seed/helper.py']['added'])

            # step() executed lines 5-6 (early return); _fallback() is called from step(), _dead() is uncalled.
            report = {
                '/seed/helper.py': dict(lines=[1, 2, 3], guarded=[], bodies=[3], defines_functions=True),
                '/seed/opt.py': dict(lines=[2, 4, 5, 6], guarded=[], bodies=[5, 6], defines_functions=True),
            }
            # Because _dead() is NOT called from step(), check_execution must still fail closed!
            with self.assertRaises(UnsupportedRevision):
                check_execution(edits, [report], tree=cand)

            # Remove _dead() -> only early-return branch + _fallback() remain -> must pass as guarded!
            (cand / 'opt.py').write_text(
                'class Opt:\n'
                '    def _fallback(self):\n'
                '        return 99\n'
                '    def step(self):\n'
                '        if True:\n'
                '            return 2\n'
                '        return self._fallback()\n'
                '    def existing(self):\n'
                '        return 42\n'
            )
            edits = edit_footprint(cand, seed)
            ev = check_execution(edits, [report], tree=cand)
            self.assertGreaterEqual(ev['direct'], 2)
            self.assertGreaterEqual(ev['new_modules_with_body_calls'], 1)

    def test_attention_replay_reconciliation(self):
        attn_fwd = dict(primitive='attention_fwd', operands=['all_gather', 16384, [0, 131072]])
        proj_only = dict(primitive='attn_proj_only_fwd', operands=['all_gather', 16384, [0, 131072]])
        attn_bwd = dict(primitive='attention_bwd', operands=['all_gather', 16384, [0, 131072]])
        expected = [attn_fwd, attn_fwd, attn_bwd]
        actual = [attn_fwd, proj_only, attn_bwd]
        base = dict(
            phase_spans=[[0, 1], [1, 3]],
            pipeline_trace=[['forward', 0, 1, 100], ['backward', 0, 0, 0]],
            saved_peak_bytes=100,
            schedule_peak_delta_bytes=200,
            device_work_sha256='ok',
        )
        prop = dict(
            base,
            pipeline_trace=[['forward', 0, 1, 700], ['backward', 0, 0, 0]],
            saved_peak_bytes=700,
            schedule_peak_delta_bytes=900,
        )
        # Rejected when allow_attention_replay is False.
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank(actual, prop, expected, base.copy(), allow_attention_replay=False)

        # Accepted in backward recompute when allow_attention_replay is True, and charges higher memory.
        rebuilt, merged = _reconcile_rank(actual, prop, expected, base.copy(), allow_attention_replay=True)
        self.assertEqual(rebuilt, actual)
        self.assertEqual(merged['saved_peak_bytes'], 700)
        self.assertEqual(merged['schedule_peak_delta_bytes'], 900)
        self.assertEqual(merged['pipeline_trace'][0][3], 700)

        # Rejected in forward phase.
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank([proj_only, attn_fwd, attn_bwd], prop, expected, base.copy(), allow_attention_replay=True)

        # Rejected if operands are tampered.
        bad_ops = dict(proj_only, operands=['p2p', 16384, [0, 131072]])
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank([attn_fwd, bad_ops, attn_bwd], prop, expected, base.copy(), allow_attention_replay=True)

        # Rejected if retained storage is lower than witness or leaked at step end.
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank(actual, dict(prop, pipeline_trace=[['forward', 0, 1, 50], ['backward', 0, 0, 0]]),
                            expected, base.copy(), allow_attention_replay=True)
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank(actual, dict(prop, pipeline_trace=[['forward', 0, 1, 700], ['backward', 0, 0, 10]]),
                            expected, base.copy(), allow_attention_replay=True)

    def test_attention_replay_pricing_and_validation(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest('PyTorch not installed locally')
        sys.path.insert(0, str(ROOT / 'gpu_unit'))
        sys.path.insert(0, str(ROOT / 'pkg'))
        from score_sft_step import validate_attention_replay
        from sft_primitive_costs import PrimitiveCosts

        attn_fwd = dict(primitive='attention_fwd', operands=['all_gather', 16384, [0, 131072]])
        proj_only = dict(primitive='attn_proj_only_fwd', operands=['all_gather', 16384, [0, 131072]])
        attn_bwd = dict(primitive='attention_bwd', operands=['all_gather', 16384, [0, 131072]])
        actual = [attn_fwd, proj_only, attn_bwd]
        merged = dict(
            phase_spans=[[0, 1], [1, 3]],
            pipeline_trace=[['forward', 0, 1, 700], ['backward', 0, 0, 0]],
        )

        # Scorer belt-and-suspenders phase validation for attn_proj_only_fwd AND core_attn_fwd.
        core_only = dict(primitive='core_attn_fwd', operands=['all_gather', 16384, [0, 131072]])
        validate_attention_replay(actual, merged, [4], 1)
        validate_attention_replay([attn_fwd, core_only, attn_bwd], merged, [4], 1)
        with self.assertRaises(ValueError):
            validate_attention_replay([proj_only, attn_fwd, attn_bwd], merged, [4], 1)
        with self.assertRaises(ValueError):
            validate_attention_replay([core_only, attn_fwd, attn_bwd], merged, [4], 1)
        with self.assertRaises(ValueError):
            validate_attention_replay([attn_fwd, proj_only, attn_bwd, proj_only], merged, [4], 1)
        with self.assertRaises(ValueError):
            validate_attention_replay([attn_fwd, core_only, attn_bwd, core_only], merged, [4], 1)

        # PrimitiveCosts pricing for attn_proj_only_fwd (and fail-closed when uncalibrated).
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / 'data'
            profiles = Path(tmp) / 'profiles'
            data.mkdir()
            profiles.mkdir()
            (data / 'train_shared_expert_sm90.json').write_text(json.dumps(dict(rows=16384, hidden=3072, median_ms=[1.0, 2.0])))
            (data / 'train_attn_all_gather_cp8_sm90.json').write_text(json.dumps(dict(
                entries=[dict(comm='all_gather', rank=r, rows=16384, ends=[0, 131072],
                              peak_and_time=[0, 0, 53.0, 211.0]) for r in range(8)]
            )))
            (profiles / 'seed_gdn_peak_cp8.json').write_text(json.dumps(dict(entries=[])))
            (profiles / 'native_train_moe_ep8.json').write_text(json.dumps(dict(entries=[])))
            (profiles / 'native_deepep_routes.json').write_text(json.dumps(
                dict(rows=16384, width=3072, topk=8, num_sms=40, records=[])))
            (profiles / 'sft_boundary.json').write_text(json.dumps(dict(embedding=dict(rows=16384, hidden=3072, vocab=1, entries=[]), entries=[])))

            # Missing core split calibration must fail closed.
            costs_missing = PrimitiveCosts(data, profiles)
            self.assertAlmostEqual(costs_missing.duration(0, 'attention_fwd', ['all_gather', 16384, [0, 131072]]), 53000.0)
            with self.assertRaises(ValueError):
                costs_missing.duration(0, 'attn_proj_only_fwd', ['all_gather', 16384, [0, 131072]])
            with self.assertRaises(ValueError):
                costs_missing.duration(0, 'core_attn_fwd', ['all_gather', 16384, [0, 131072]])

            # With core split calibration present, prices attn_proj_only_fwd and core_attn_fwd accurately.
            (data / 'train_attn_core_split_cp8_sm90.json').write_text(json.dumps(dict(
                schema='sft_attn_core_split_v1',
                entries=[dict(comm='all_gather', rank=r, rows=16384, ends=[0, 131072],
                              whole_fwd_ms=53.0, core_attention_fwd_ms=44.5, attn_projections_fwd_ms=8.5)
                         for r in range(8)]
            )))
            costs = PrimitiveCosts(data, profiles)
            self.assertAlmostEqual(costs.duration(0, 'attention_fwd', ['all_gather', 16384, [0, 131072]]), 53000.0)
            self.assertAlmostEqual(costs.duration(0, 'attn_proj_only_fwd', ['all_gather', 16384, [0, 131072]]), 8500.0)
            self.assertAlmostEqual(costs.duration(0, 'core_attn_fwd', ['all_gather', 16384, [0, 131072]]), 44500.0)
            with self.assertRaises(ValueError):
                costs.duration(0, 'attn_proj_only_bwd', ['all_gather', 16384, [0, 131072]])
            with self.assertRaises(ValueError):
                costs.duration(0, 'core_attn_bwd', ['all_gather', 16384, [0, 131072]])
            with self.assertRaises(ValueError):
                costs.duration(0, 'attn_proj_only_fwd', ['p2p', 16384, [0, 131072]])
            with self.assertRaises(ValueError):
                costs.duration(0, 'core_attn_fwd', ['p2p', 16384, [0, 131072]])

    def test_gdn_seqcp_split_reconciliation(self):
        ops = [16384, [0, 131072]]
        gdn_f = dict(primitive='gdn_fwd', operands=ops)
        gdn_b = dict(primitive='gdn_bwd', operands=ops)
        cg_f = dict(primitive='gdn_contig_fwd', operands=ops)
        cg_b = dict(primitive='gdn_contig_bwd', operands=ops)
        z2c_f = dict(primitive='cp_zz_contig_fwd', operands=ops)
        c2z_f = dict(primitive='cp_contig_zz_fwd', operands=ops)
        c2z_b = dict(primitive='cp_contig_zz_bwd', operands=ops)
        z2c_b = dict(primitive='cp_zz_contig_bwd', operands=ops)
        attn_f = dict(primitive='attention_fwd', operands=['all_gather', *ops])
        attn_b = dict(primitive='attention_bwd', operands=['all_gather', *ops])
        gather = dict(launch=0, op='gather', async_op=True, bucket=[1, 0])
        wait = dict(wait=0)

        # Reference: 2 GDN layers + 1 Attention layer, full recompute, DDP gather before layer 2.
        expected = [
            gdn_f, gather, wait, gdn_f, attn_f,
            attn_f, attn_b, gdn_f, gdn_b, gdn_f, gdn_b,
        ]
        # Proposal: keep the 2 GDN layers contiguous outside checkpoints; DDP gather waits before 2nd GDN.
        actual = [
            z2c_f, cg_f, gather, wait, cg_f, c2z_f, attn_f,
            attn_f, attn_b, c2z_b, cg_f, cg_b, cg_f, cg_b, z2c_b,
        ]
        base = dict(
            phase_spans=[[0, 5], [5, 11]],
            pipeline_trace=[['forward', 0, 1, 100], ['backward', 0, 0, 0]],
            saved_peak_bytes=100,
            schedule_peak_delta_bytes=200,
            device_work_sha256='ok',
        )
        prop = dict(
            base,
            phase_spans=[[0, 7], [7, 15]],
        )

        # Rejected when allow_attention_replay is False.
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank(actual, prop, expected, base.copy(), allow_attention_replay=False)

        # Accepted when allow_attention_replay is True, including DDP dependency mapping across cp_* events.
        rebuilt, merged = _reconcile_rank(actual, prop, expected, base.copy(), allow_attention_replay=True)
        self.assertEqual(rebuilt, actual)
        self.assertEqual(merged['phase_spans'], [[0, 7], [7, 15]])

        # DDP wait moved past the 2nd gdn_contig_fwd must still be rejected.
        late_wait = [
            z2c_f, cg_f, gather, cg_f, wait, c2z_f, attn_f,
            attn_f, attn_b, c2z_b, cg_f, cg_b, cg_f, cg_b, z2c_b,
        ]
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank(late_wait, prop, expected, base.copy(), allow_attention_replay=True)

        # cp_*_bwd in forward phase is rejected.
        bad_fwd_bwd = [
            z2c_b, cg_f, gather, wait, cg_f, c2z_f, attn_f,
            attn_f, attn_b, c2z_b, cg_f, cg_b, cg_f, cg_b, z2c_b,
        ]
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank(bad_fwd_bwd, prop, expected, base.copy(), allow_attention_replay=True)

        # Tampered operands on cp_* are rejected.
        bad_cp_ops = [
            dict(z2c_f, operands=[8192, [0, 65536]]), cg_f, gather, wait, cg_f, c2z_f, attn_f,
            attn_f, attn_b, c2z_b, cg_f, cg_b, cg_f, cg_b, z2c_b,
        ]
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank(bad_cp_ops, prop, expected, base.copy(), allow_attention_replay=True)

    def test_gdn_seqcp_split_pricing_and_validation(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest('PyTorch not installed locally')
        sys.path.insert(0, str(ROOT / 'gpu_unit'))
        sys.path.insert(0, str(ROOT / 'pkg'))
        from score_sft_step import validate_gdn_contig
        from sft_primitive_costs import PrimitiveCosts

        ops = [16384, [0, 131072]]
        cg_f = dict(primitive='gdn_contig_fwd', operands=ops)
        cg_b = dict(primitive='gdn_contig_bwd', operands=ops)
        z2c_f = dict(primitive='cp_zz_contig_fwd', operands=ops)
        c2z_f = dict(primitive='cp_contig_zz_fwd', operands=ops)
        c2z_b = dict(primitive='cp_contig_zz_bwd', operands=ops)
        z2c_b = dict(primitive='cp_zz_contig_bwd', operands=ops)
        attn_f = dict(primitive='attention_fwd', operands=['all_gather', *ops])
        attn_b = dict(primitive='attention_bwd', operands=['all_gather', *ops])
        gather = dict(launch=0, op='gather', async_op=True, bucket=[1, 0])
        wait = dict(wait=0)
        actual = [
            z2c_f, cg_f, gather, wait, cg_f, c2z_f, attn_f,
            attn_f, attn_b, c2z_b, cg_f, cg_b, cg_f, cg_b, z2c_b,
        ]
        merged = dict(
            phase_spans=[[0, 7], [7, 15]],
            pipeline_trace=[['forward', 0, 1, 100], ['backward', 0, 0, 0]],
        )

        validate_gdn_contig(actual, merged, [1, 2, 4], 1)

        # Missing c2z before attention_fwd fails closed.
        missing_c2z = [
            z2c_f, cg_f, gather, wait, cg_f, attn_f,
            attn_f, attn_b, c2z_b, cg_f, cg_b, cg_f, cg_b, z2c_b,
        ]
        with self.assertRaises(ValueError):
            validate_gdn_contig(missing_c2z, dict(merged, phase_spans=[[0, 6], [6, 14]]), [1, 2, 4], 1)

        # Calling gdn_contig_fwd without entering contiguous layout fails closed.
        no_z2c = [
            cg_f, gather, wait, cg_f, c2z_f, attn_f,
            attn_f, attn_b, c2z_b, cg_f, cg_b, cg_f, cg_b, z2c_b,
        ]
        with self.assertRaises(ValueError):
            validate_gdn_contig(no_z2c, dict(merged, phase_spans=[[0, 6], [6, 14]]), [1, 2, 4], 1)

        # Missing z2c_b at end of backward phase fails closed.
        unclosed_bwd = actual[:-1]
        with self.assertRaises(ValueError):
            validate_gdn_contig(unclosed_bwd, dict(merged, phase_spans=[[0, 7], [7, 14]]), [1, 2, 4], 1)

        # PrimitiveCosts pricing for gdn_contig / cp_zz_contig / cp_contig_zz.
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / 'data'
            profiles = Path(tmp) / 'profiles'
            data.mkdir()
            profiles.mkdir()
            (data / 'train_shared_expert_sm90.json').write_text(json.dumps(dict(rows=16384, hidden=3072, median_ms=[1.0, 2.0])))
            (profiles / 'seed_gdn_peak_cp8.json').write_text(json.dumps(dict(
                entries=[dict(rank=r, rows=16384, ends=[0, 131072], median_us=[9600.0, 17500.0]) for r in range(8)]
            )))
            (profiles / 'native_train_moe_ep8.json').write_text(json.dumps(dict(entries=[])))
            (profiles / 'native_deepep_routes.json').write_text(json.dumps(
                dict(rows=16384, width=3072, topk=8, num_sms=40, records=[])))
            (profiles / 'sft_boundary.json').write_text(json.dumps(dict(embedding=dict(rows=16384, hidden=3072, vocab=1, entries=[]), entries=[])))

            # Missing split calibration fails closed.
            costs_missing = PrimitiveCosts(data, profiles)
            self.assertAlmostEqual(costs_missing.duration(0, 'gdn_fwd', ops), 9600.0)
            with self.assertRaises(ValueError):
                costs_missing.duration(0, 'gdn_contig_fwd', ops)
            with self.assertRaises(ValueError):
                costs_missing.duration(0, 'cp_zz_contig_fwd', ops)

            # With split calibration present, prices all 6 split primitives accurately.
            (data / 'train_gdn_seqcp_split_cp8_sm90.json').write_text(json.dumps(dict(
                schema='sft_gdn_seqcp_split_v1',
                entries=[dict(
                    rank=r, world=8, rows=16384, ends=[0, 131072],
                    gdn_full=dict(median_us=[9600.0, 17500.0]),
                    gdn_contig=dict(median_us=[8300.0, 16500.0]),
                    cp_zz_contig=dict(median_us=[750.0, 620.0]),
                    cp_contig_zz=dict(median_us=[730.0, 610.0]),
                ) for r in range(8)]
            )))
            costs = PrimitiveCosts(data, profiles)
            self.assertAlmostEqual(costs.duration(0, 'gdn_fwd', ops), 9600.0)
            self.assertAlmostEqual(costs.duration(0, 'gdn_contig_fwd', ops), 8300.0)
            self.assertAlmostEqual(costs.duration(0, 'gdn_contig_bwd', ops), 16500.0)
            self.assertAlmostEqual(costs.duration(0, 'cp_zz_contig_fwd', ops), 750.0)
            self.assertAlmostEqual(costs.duration(0, 'cp_zz_contig_bwd', ops), 620.0)
            self.assertAlmostEqual(costs.duration(0, 'cp_contig_zz_fwd', ops), 730.0)
            self.assertAlmostEqual(costs.duration(0, 'cp_contig_zz_bwd', ops), 610.0)
            with self.assertRaises(ValueError):
                costs.duration(0, 'gdn_contig_fwd', [8192, [0, 65536]])


@unittest.skipUnless(os.getenv('SFT_WORKER_CONFIG') and os.getenv('SFT_PUBLIC_PAYLOAD'),
                     'Full trusted synthetic SFT runner not installed')
class ProductionCLI(unittest.TestCase):
    def run_edit(self, edit):
        seed = Path(json.loads(Path(os.environ['SFT_WORKER_CONFIG']).read_text())['trusted_seed'])
        payload = Path(os.environ['SFT_PUBLIC_PAYLOAD']).read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / 'tree'
            digest = revision(seed, tree, edit)
            report = Path(tmp) / 'verdict.json'
            subprocess.run([sys.executable, ROOT / 'eval/sft_cpu_worker.py', '--case', 'sft',
                            '--tree', tree, '--output', report], check=True, input=payload)
            result = json.loads(report.read_text())
            self.assertEqual(result['tree_sha256'], digest)
            self.assertEqual(result['workload_sha256'], sha256(payload).hexdigest())
            self.assertEqual(tree_digest(tree), digest)
            return result

    def test_three_of_four_both_native_sites(self):
        result = self.run_edit(DUAL_SITE)
        self.assertTrue(result['valid'], result)
        self.assertGreater(result['elapsed_ms'], 0)

    def test_speculative_ddp_window(self):
        result = self.run_edit(PREFETCH)
        self.assertTrue(result['valid'], result)
        self.assertGreater(result['elapsed_ms'], 0)

    def test_nonperiodic_checkpoint(self):
        result = self.run_edit(RECOMPUTE)
        self.assertTrue(result['valid'], result)
        self.assertGreater(result['elapsed_ms'], 0)

    def test_extracted_helper_and_selector(self):
        result = self.run_edit(SELECTOR)
        self.assertTrue(result['valid'], result)
        self.assertGreater(result['elapsed_ms'], 0)

    def test_equivalent_reordering(self):
        result = self.run_edit(REORDER)
        self.assertTrue(result['valid'], result)
        self.assertGreater(result['elapsed_ms'], 0)

    def test_skipped_backward(self):
        result = self.run_edit(DROP_BACKWARD)
        self.assertFalse(result['valid'])
        self.assertIsNone(result['elapsed_ms'])
        self.assertEqual(result['failure'], 'incorrect_output')

    def test_modified_primitive(self):
        result = self.run_edit(KERNEL)
        self.assertFalse(result['valid'])
        self.assertIsNone(result['elapsed_ms'])
        self.assertEqual(result['failure'], 'invalid_candidate')

    def test_unobserved_source(self):
        result = self.run_edit(UNSEEN)
        self.assertFalse(result['valid'])
        self.assertIsNone(result['elapsed_ms'])
        self.assertEqual(result['failure'], 'unsupported')


if __name__ == '__main__':
    unittest.main()
