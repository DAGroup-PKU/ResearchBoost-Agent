import os
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SEED = Path(os.environ.get('BS8_SEED', ROOT/'public-seed'))
sys.path.insert(0, str(ROOT/'eval'))
from bs8_framework import example_patch, Unsupported, MODEL, LOADER, PACKAGE
from bs8_storage import placement
from transfer_revision import tree_digest, revision, checkout

STRIPE = '[8*(i%64)+(i//64) for i in range(512)] if bs_layer%3 == 0 else list(range(512))'


@unittest.skipUnless(SEED.is_dir(), 'requires original SGLang seed')
class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.digest = tree_digest(SEED)

    def source(self, order=STRIPE, **options):
        diff = example_patch(SEED, order, **options)
        self.enterContext(patch.object(tempfile, 'tempdir', str(ROOT)))
        return self.enterContext(checkout(SEED, self.digest, revision(self.digest, diff)))

    def edit(self, tree, path, old, new):
        file = tree/path
        source = file.read_text()
        self.assertEqual(source.count(old), 1)
        file.write_text(source.replace(old, new))

    def test_new_source(self):
        records = placement(SEED, self.source())
        self.assertEqual(len(records), 8)
        for r, rec in enumerate(records):
            self.assertEqual(len(rec['layers']), 60)
            self.assertEqual(rec['layers'][0], list(range(r,512,8)))
            self.assertEqual(rec['layers'][1], list(range(64*r,64*(r+1))))
            self.assertEqual(rec['transfers']['receive_bytes'], 60*448*24*2**20)

    def test_seed(self):
        result = placement(SEED, SEED)
        self.assertEqual(result[7]['layers'][-1], list(range(448,512)))

    def test_mismatch(self):
        with self.assertRaisesRegex(Unsupported, 'placement'):
            placement(SEED, self.source(dispatch='list(range(512))'))

    def test_missing_gather(self):
        tree = self.source()
        self.edit(tree, LOADER, 'bs_dist.all_gather_into_tensor(', 'if False: bs_dist.all_gather_into_tensor(')
        with self.assertRaisesRegex(Unsupported, 'uninitialized'):
            placement(SEED, tree)

    def test_sandbox(self):
        tree = self.source()
        self.edit(tree, MODEL, 'bs_gate = bs_block', 'import socket; bs_gate = bs_block')
        with self.assertRaisesRegex(Unsupported, 'unsupported import'):
            placement(SEED, tree)

    def test_fixed_kernel(self):
        tree = self.source()
        file = tree/PACKAGE/'kernels/ops/moe/gate_topk.py'
        file.chmod(0o644)
        file.write_text(file.read_text().replace('return N_PAD - idx', 'return N_PAD + idx'))
        from bs8_framework import Illegal
        with self.assertRaisesRegex(Illegal, 'fixed device'):
            placement(SEED, tree)

    def test_unknown_algorithm_and_dead_code(self):
        tree = self.source('sorted(range(512), key=lambda x: (x % 8, x // 8))')
        self.edit(tree, MODEL, 'bs_gate = bs_block',
                  'if False: return\n            bs_gate = bs_block')
        rec = placement(SEED, tree)
        self.assertEqual(rec[3]['layers'][-1], list(range(3,512,8)))

    def test_service_primary(self):
        tree = self.source()
        self.edit(tree, MODEL, 'bs_gate = bs_block',
                  'from bs8_device import install\n            install(bs_block.mlp)\n            bs_gate = bs_block')
        rec = placement(SEED, tree)
        self.assertEqual(rec[0]['backends'], ['ep8']*60)

    def test_skip_graph(self):
        tree = self.source()
        self.edit(tree, MODEL, 'bs_gate = bs_block', 'return; bs_gate = bs_block')
        with self.assertRaisesRegex(Unsupported, 'skipped graph'):
            placement(SEED, tree)

    @unittest.skipUnless(os.environ.get('BS8_WORKER_CONFIG'), 'cluster split CLI gate')
    def test_cli_public_heldout(self):
        from hashlib import sha256
        # A previously unseen physical ownership change. Freeze before opening
        # either workload. Keep the edit sparse to avoid changing BF16 cutoff ties.
        tree = self.source('[64 if i == 0 else 0 if i == 64 else i for i in range(512)] '
                           'if bs_layer == 7 else list(range(512))')
        digest = tree_digest(tree)
        self.assertNotEqual(digest, self.digest)
        self.assertEqual(placement(SEED, tree)[0]['layers'][7][0], 64)
        seen = set()
        for name in ('BS8_PUBLIC', 'BS8_HELDOUT'):
            payload = Path(os.environ[name]).read_bytes()
            identity = sha256(payload).hexdigest()
            self.assertNotIn(identity, seen)
            seen.add(identity)
            out = tree.parent/name
            subprocess.run([sys.executable, ROOT/'eval/bs8_cpu_worker.py', '--case', 'bs8',
                            '--tree', tree, '--output', out], check=True, input=payload,
                           env=dict(os.environ, BS8_SEED=str(SEED.resolve())), timeout=1800)
            verdict = json.loads(out.read_text())
            self.assertEqual(verdict['tree_sha256'], digest)
            self.assertEqual(verdict['workload_sha256'], identity)
            self.assertTrue(verdict['valid'], name)
            self.assertGreater(verdict['elapsed_ms'], 0)

    def test_rotation_pinned_cutoff_ties(self):
        import torch
        sys.path[:0] = [str(ROOT/'pkg'), str(ROOT/'gpu_unit')]
        from bs8_device import Replay, physical_topk
        from price_bs8_forward import validate_expert_work, validate_token_dispatch
        tree = self.source('[(i + 17 * (bs_layer + 1)) % 512 for i in range(512)]')
        records = placement(SEED, tree)
        service = Replay(records)
        # A changed tied cutoff must fail: it selects different logical weights.
        tied = torch.zeros((8,512), dtype=torch.bfloat16)
        tied[:, :9] = torch.arange(9, 0, -1)
        shifted = physical_topk(tied.index_select(1, service.order[0]), 10)
        self.assertFalse(torch.equal(service.order[0][shifted], physical_topk(tied, 10)))
        # Distinct scores retain the ordered logical IDs after the rotation.
        scores = torch.zeros((60,8,512), dtype=torch.bfloat16)
        scores[:, :, :10] = torch.arange(10, 0, -1)
        expected = scores.argsort(dim=-1, descending=True, stable=True)[..., :10]
        physical, traces = [[] for _ in range(8)], [[] for _ in range(8)]
        for layer in range(60):
            logits = scores[layer].index_select(1, service.order[layer])
            ids = physical_topk(logits, 10)
            self.assertTrue(torch.equal(service.order[layer][ids], expected[layer]))
            for rank in range(8):
                slots = (ids-64*rank).masked_fill(ids//64 != rank, -1)
                hist = torch.bincount(slots[slots >= 0], minlength=64).tolist()
                physical[rank].append(slots.tolist())
                traces[rank].append(('expert_geometry', layer, ((8,4096,1024,64,10), hist, True)))
        validate_expert_work(traces, [[8]*10+[0]*502]*60, records)
        validate_token_dispatch(traces, physical, expected.tolist(), records)

    def test_forward_helper_relocation(self):
        from bs8_framework import ROUTER, Incorrect
        tree = self.source('list(range(512))')
        (tree/ROUTER).chmod(0o644)
        old = '        router_logits, _ = self.gate(hidden_states)\n        topk_output = self.topk(hidden_states, router_logits)\n        if defer_finalize:'
        self.edit(tree, ROUTER, old, '''        from sglang.srt.bs8_refactor import route
        topk_output = route(self, hidden_states)
        if defer_finalize:''')
        (tree/PACKAGE/'srt/bs8_refactor.py').write_text('''def route(layer, activation):
    scores = layer.gate(activation)[0]
    return layer.topk(activation, scores)
''')
        self.assertEqual(placement(SEED, tree)[0]['layers'][2], list(range(64)))
        self.edit(tree, ROUTER, 'topk_output = route(self, hidden_states)', 'return hidden_states')
        with self.assertRaisesRegex(Incorrect, 'primitive inputs|lost expert work'):
            placement(SEED, tree)

    def test_open_admission_is_not_an_award(self):
        from bs8_framework import check_boundary, rejection, Illegal, Incorrect
        tree = self.source()
        file = PACKAGE/'srt/layers/moe/topk.py'
        (tree/file).chmod(0o644)
        with (tree/file).open('a') as stream:
            stream.write('\nnew_framework_constant = 2\n')
        self.assertIn(file, check_boundary(SEED, tree))
        with self.assertRaises(Unsupported) as result:
            placement(SEED, tree)
        self.assertEqual(rejection(result.exception), 'unsupported')
        self.assertEqual(rejection(Illegal()), 'invalid_candidate')
        self.assertEqual(rejection(Incorrect()), 'incorrect_output')

    def test_scheduler_and_dispatch_switches(self):
        from bs8_framework import Illegal, rejection
        from bs8_switches import read
        path = Path('switches.json')
        tree = self.source()
        switch = tree/path
        switch.chmod(0o644)
        original = json.loads(switch.read_bytes())
        for args, updates in [(['--scheduler-recv-interval', '17'], {}),
                              (['--num-continuous-decode-steps=4'], {}),
                              (['--schedule-policy', 'fcfs'], {}),
                              ([], dict(SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_DECODE='5')),
                              ([], dict(SGLANG_OPT_SM90_BF16_SMALLM_GEMM='0'))]:
            manifest = dict(server_args=args or original['server_args'], environment=dict(original['environment'], **updates))
            switch.write_text(json.dumps(manifest))
            read(switch, original['environment'])
            with self.assertRaises(Unsupported) as exc:
                placement(SEED, tree)
            self.assertEqual(rejection(exc.exception), 'unsupported')
        for args, env in [(['--tp', '1'], {}), (['--model-path', '/tmp'], {}),
                          (['--dtype', 'float16'], {}), (['--scheduler-recv-interval', False], {}),
                          (['--scheduler-recv-interval=1', '--scheduler-recv-interval=2'], {}),
                          (['--scheduler-recv-interval', '1 --port 80'], {}),
                          ([], dict(PYTHONPATH='1')), ([], dict(LD_PRELOAD='1')),
                          ([], dict(SGLANG_OPT_SM90_BF16_FULL_MOE='not-a-bool'))]:
            switch.write_text(json.dumps(dict(environment=env, server_args=args)))
            with self.assertRaises(Illegal):
                placement(SEED, tree)

    def test_host_sources_and_build_syntax(self):
        from bs8_framework import Illegal, check_boundary, rejection
        tree = self.source()
        # Presence of new source is not a forbidden device change, and is
        # not sufficient to receive the seed's measured time either.
        extras = [(Path('runtime/host.cpp'), 'int scheduler() { return 0; }\n'),
                  (Path('launch.sh'), '#!/bin/sh\nexit 0\n'),
                  (Path('config/scheduler.json'), '{}'),
                  (PACKAGE/'kernels/ops/moe/host_dispatch.py', 'def choose(x): return x\n')]
        for rel, text in extras:
            (tree/rel).parent.mkdir(parents=True, exist_ok=True)
            (tree/rel).write_text(text)
        self.assertTrue(set(dict(extras)).issubset(check_boundary(SEED, tree)))
        with self.assertRaises(Unsupported) as result:
            placement(SEED, tree)
        self.assertEqual(rejection(result.exception), 'unsupported')
        (tree/'runtime/driver.py').write_text('def broken(:\n')
        with self.assertRaisesRegex(Illegal, 'Invalid syntax'):
            check_boundary(SEED, tree)
