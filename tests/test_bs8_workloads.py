"""Synthetic, network-free checks of benchmark preflight and request provenance."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'eval'), str(ROOT/'gpu_unit')]
from bs8_workloads import native_image, inventory, verified_package, prompt_file
from bs8_prompts import timed, check_requests, digest, synthetic, canonical, witness
from bs8_client import parse_stream
from bs8_preflight import GEOMETRY, check_model
from transfer_revision import tree_digest


class Provenance(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=ROOT)))
        self.rows = synthetic(37, 16)
        self.env = dict(os.environ, PYTHONPATH=str(self.root), PYTHONDONTWRITEBYTECODE='1')

    @unittest.skipUnless((ROOT/'native-source/tpot8.py').exists(), 'needs pinned judge source')
    def test_real_client_subprocess_without_network(self):
        # Launch the actual stock timed() -> Server.client() -> tpot8.py
        # subprocess. Replace HTTP transport only; never use synthetic timing.
        sys.path.insert(0, str(ROOT/'native-source'))
        import bench
        shutil.copyfile(ROOT/'gpu_unit/bs8_boot.py', self.root/'sitecustomize.py')
        shutil.copyfile(ROOT/'gpu_unit/bs8_client.py', self.root/'bs8_client.py')
        (self.root/'requests.py').write_text('''import json as codec
from types import SimpleNamespace
class Response:
    def __init__(self, request): self.request = request
    def raise_for_status(self): pass
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def iter_lines(self):
        rid = str(codec.loads(self.request.body)['input_ids'][0])
        for i in range(1024):
            yield b'data: '+codec.dumps(dict(meta_info=dict(id=rid, prompt_tokens=16,
                completion_tokens=i+1, output_token_logprobs=[[0., 500+i]]))).encode()
        yield b'data: [DONE]'
class Session:
    def send(self, request, **kwargs): return Response(request)
    def post(self, url, json=None, **kwargs):
        return self.send(SimpleNamespace(method='POST', url=url, body=codec.dumps(json)), **kwargs)
def post(*a, **kw): return Session().post(*a, **kw)
''')
        server = bench.Server(self.root, self.root, 'dry', candidate=False)
        (self.root/'prompts_visible.json').write_bytes(prompt_file(self.rows, 'requests'))
        with patch.dict(os.environ, self.env), patch('tempfile.tempdir', str(self.root)), \
                patch.object(bench, 'PY', sys.executable), patch.object(bench, 'TASK', self.root):
            _, run, responses = timed(bench, server, self.root, self.rows, capture=True)
        self.assertTrue(run['valid'])
        self.assertEqual(responses[str(self.rows[2][0])]['tokens'], list(range(500,1524)))
        from torch import tensor
        for i in range(4):
            record = dict(rids=list(responses), input_ids=tensor([500+i]*8), positions=tensor([16+i]*8),
                          sequence_lengths=tensor([17+i]*8))
            self.assertEqual(len(witness(record, responses, i)), 64)
            record['input_ids'][1] += 1
            with self.assertRaises(ValueError):
                witness(record, responses, i)
        with self.assertRaises(ValueError):
            check_requests([], self.rows, 5, 1)
        with self.assertRaises(ValueError):
            parse_stream([b'data: [DONE]'])

    def test_pinned_397b(self):
        cfg = self.root/'config.json'
        cfg.write_bytes(canonical(dict(model_type='qwen3_5_moe', text_config=GEOMETRY)))
        sig = sha256(cfg.read_bytes()).hexdigest()
        image = 'sha256:503a80d28767'+'0'*52
        config = dict(paths=dict(model_config=str(cfg)), native=dict(model=str(self.root), config_sha256=sig))
        with patch('bs8_workloads.local_image', return_value=image):
            self.assertEqual(native_image(config), image)
        with patch('bs8_workloads.local_image', return_value='sha256:f0eb7ee2d3b9'+'0'*52):
            with self.assertRaises(RuntimeError):
                native_image(config)
        cfg.write_bytes(canonical(dict(model_type='qwen3_5_moe', text_config=dict(GEOMETRY, hidden_size=2048))))
        with self.assertRaises(RuntimeError):
            check_model(cfg, sha256(cfg.read_bytes()).hexdigest())

    def test_native_rank_proof(self):
        import torch
        from prepare_bs8_trace_inputs import check_native_slots
        selected = torch.arange(4800).view(60,8,10)%512
        slots = torch.stack([(selected%64).masked_fill(selected//64 != rank, -1) for rank in range(8)])
        check_native_slots(slots, selected)
        slots[7, 0, 0, 0] = 0
        with self.assertRaises(ValueError):
            check_native_slots(slots, selected)

    def registered_package(self):
        from bs8_framework import LOADER, MODEL, PACKAGE, ROUTER
        package = self.root/'package'
        inputs, ref, seed = package/'inputs', package/'reference', self.root/'seed'
        for d in (inputs, ref, seed):
            d.mkdir(parents=True)
        for rel in (LOADER, MODEL, ROUTER, PACKAGE/'srt/scheduler.py'):
            (seed/rel).parent.mkdir(parents=True, exist_ok=True)
            (seed/rel).write_text('def priority(request): return request.age\n')
        (seed/'switches.json').write_bytes(canonical(dict(environment={}, server_args=[])))
        cfg = self.root/'config.json'
        cfg.write_bytes(canonical(dict(model_type='qwen3_5_moe', text_config=GEOMETRY)))
        config = dict(paths=dict(model_config=str(cfg), seed=str(seed)), seed_sha256=tree_digest(seed),
                      native=dict(model=str(self.root), config_sha256=sha256(cfg.read_bytes()).hexdigest()))
        for name in ('timing_visible.json', 'ref_self_kl.json', 'forced_ref1', 'forced_ref2'):
            (ref/name).write_bytes(b'synthetic')
        (package/'rows.json').write_bytes(canonical(self.rows))
        (package/'prompts.json').write_bytes(prompt_file(self.rows, 'requests'))
        steps = []
        for i in range(4):
            data = canonical(i)
            (inputs/f'router-step{i}-rank0.pt').write_bytes(data)
            steps.append(dict(input_sha256=digest(i), file_sha256=digest(i), alignment_sha256=digest(i)))
        (inputs/'hashes.json').write_bytes(canonical([digest(i) for i in range(4)]))
        (inputs/'responses.json').write_bytes(canonical([]))
        (package/'witness.json').write_bytes(canonical(dict(steps=steps, prompt_rows_sha256=digest(self.rows),
                                                              responses_sha256=digest([]))))
        manifest = inventory(package, config, 37, 16)
        manifest.update(seed_sha256=tree_digest(seed), image='sha256:503a80d28767'+'0'*52)
        payload = canonical(manifest)
        (package/'workload.json').write_bytes(payload)
        config['workloads'] = {digest(manifest):dict(package=str(package))}
        return seed, package, payload, config

    def test_tamper_reference_or_trace(self):
        seed, package, payload, config = self.registered_package()
        self.assertEqual(verified_package(config, payload, seed), package)
        for path in (package/'inputs/router-step3-rank0.pt', package/'reference/forced_ref1', package/'prompts.json'):
            original = path.read_bytes()
            path.write_bytes(b'changed')
            with self.assertRaises((RuntimeError, ValueError)):
                verified_package(config, payload, seed)
            path.write_bytes(original)

    def native_adapter(self):
        from bs8_framework import PACKAGE
        seed, package, payload, config = self.registered_package()
        tree = shutil.copytree(seed, self.root/'submission')
        (tree/PACKAGE/'srt/scheduler.py').write_text(
            'def priority(request): return request.age, -request.pending_tokens\n')
        self.enterContext(patch('tempfile.tempdir', str(self.root)))
        self.enterContext(patch('bs8_workloads.local_image', return_value=json.loads(payload)['image']))
        run = self.enterContext(patch('bs8_gpu_worker.native_run'))
        return tree, payload, config, run

    def test_native_open_admission(self):
        from bs8_framework import PACKAGE, Unsupported, rejection
        from bs8_gpu_worker import score
        from bs8_storage import placement
        tree, payload, config, run = self.native_adapter()
        with self.assertRaises(Unsupported) as gap:
            placement(Path(config['paths']['seed']), tree)
        self.assertEqual(rejection(gap.exception), 'unsupported')
        before = tree_digest(tree)

        def verify(image, gpu, mounts, out, command, *, device):
            self.assertFalse(device)
            mounted = {target: source for source, target in mounts}
            self.assertNotIn('/device', mounted)
            self.assertEqual(tree_digest(mounted['/submission']), before)
            self.assertEqual(mounted['/rows.json'].read_bytes(), canonical(self.rows))
            self.assertEqual(command, ['/runner/verify_bs8_native.py', '/submission/qwen35moe_bs8/sglang',
                                       '/submission/switches.json', '/reference', '/out/native', '--prompts', '/rows.json'])
            (out/'native').mkdir()
            (out/'native/verification.json').write_bytes(canonical(dict(
                valid=True, elapsed_ms=12.5, problems=[], forcing=dict(status='PASS'), samples=dict(status='PASS'))))

        run.side_effect = verify
        result = score(tree, payload, config)
        run.assert_called_once()
        self.assertEqual(result, dict(valid=True, elapsed_ms=12.5, profile={}, tree_sha256=before,
                                      workload_sha256=sha256(payload).hexdigest()))
        # The same host file cannot introduce a protected JIT kernel.
        with (tree/PACKAGE/'srt/scheduler.py').open('a') as stream:
            stream.write('@triton.jit\ndef new_kernel(x): return x\n')
        rejected = score(tree, payload, config)
        self.assertEqual(rejected['failure'], 'invalid_candidate')
        self.assertIsNone(rejected['elapsed_ms'])
        run.assert_called_once()

    def test_native_device_pin_and_failure(self):
        from bs8_gpu_worker import score
        tree, payload, config, run = self.native_adapter()
        archive = self.root/'device'
        archive.mkdir()
        wrapper = archive/'hopper_bf16_moe_smallm.py'
        header = archive/'hopper_bf16_moe_ep8_h4096.cuh'
        wrapper.write_bytes(b'synthetic wrapper')
        header.write_bytes(b'synthetic header')
        config['paths']['device'] = str(archive)
        with self.assertRaises(RuntimeError):
            score(tree, payload, config)  # no pin
        config['native']['device_sha256'] = tree_digest(archive)
        wrapper.write_bytes(b'changed wrapper')
        with self.assertRaises(RuntimeError):
            score(tree, payload, config)
        wrapper.write_bytes(b'synthetic wrapper')
        header.unlink()
        with self.assertRaises(RuntimeError):
            score(tree, payload, config)
        run.assert_not_called()
        header.write_bytes(b'synthetic header')

        def fail_gate(image, gpu, mounts, out, command, *, device):
            self.assertTrue(device)
            self.assertIn((archive, '/device'), mounts)
            self.assertIn((ROOT/'pkg/bs8_device.py', '/operators/bs8_device.py'), mounts)
            (out/'native').mkdir()
            (out/'native/verification.json').write_bytes(canonical(dict(valid=False, failure='incorrect_output')))

        run.side_effect = fail_gate
        verdict = score(tree, payload, config)  # no placement record or timing fit
        self.assertFalse(verdict['valid'])
        self.assertEqual(verdict['failure'], 'incorrect_output')
        self.assertIsNone(verdict['elapsed_ms'])
        run.side_effect = subprocess.CalledProcessError(125, 'docker')
        with self.assertRaises(subprocess.CalledProcessError):
            score(tree, payload, config)

    @unittest.skipUnless((ROOT/'native-source/bench.json').exists(), 'requires original bench files')
    def test_native_judge_preflight(self):
        import bs8_preflight
        sys.path.insert(0, str(ROOT/'native-source'))
        import bench
        from verify_bs8_native import configure
        cfg = self.root/'config.json'
        cfg.write_bytes(canonical(dict(model_type='qwen3_5_moe', text_config=GEOMETRY)))
        self.enterContext(patch.dict(os.environ, BS8_CONFIG_SHA256=sha256(cfg.read_bytes()).hexdigest()))
        self.enterContext(patch.object(bs8_preflight, 'MODEL', self.root))
        self.enterContext(patch.dict(bench.CFG['assets'], model=str(self.root)))
        self.enterContext(patch.dict(bench.CFG))
        self.enterContext(patch.dict(bench.SRV))
        self.enterContext(patch.dict(bench.CFG['audit']))
        self.enterContext(patch.dict(bench.TIMEOUT))
        configure()
        self.assertEqual(bench.CFG['world_size'], 8)
        self.assertEqual(bench.SRV['recipe_args'][:4], ['--tp','8','--ep','8'])
        with patch.dict(bench.SRV, served_model_name='Qwen/Qwen3.5-Flash-Next'):
            with self.assertRaises(RuntimeError):
                configure()

    def test_neutral_coverage_and_infrastructure(self):
        from bs8_framework import Unsupported, Illegal, Incorrect
        from bs8_cpu_worker import score
        config = dict(paths=dict(seed=str(self.root)), image='not-used', expert_grid=[], workloads={})
        payload = b'synthetic public bytes'
        config['workloads'][sha256(payload).hexdigest()] = dict(inputs='not-used', hashes='not-used')
        for error, expected in [(Unsupported(), 'unsupported'), (Illegal(), 'invalid_candidate'),
                                (Incorrect(), 'incorrect_output'), (MemoryError(), 'out_of_memory')]:
            with patch('bs8_cpu_worker.replay', side_effect=error), patch('tempfile.tempdir', str(self.root)):
                verdict = score(self.root, payload, config)
                self.assertEqual(verdict['failure'], expected)
                self.assertIsNone(verdict['elapsed_ms'])
        with patch('bs8_cpu_worker.replay', side_effect=subprocess.CalledProcessError(125, 'docker')), \
                patch('tempfile.tempdir', str(self.root)), self.assertRaises(subprocess.CalledProcessError):
            score(self.root, payload, config)
