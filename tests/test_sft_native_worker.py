"""Synthetic offline regressions only; never start Docker or Ray."""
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
import sft_gpu_worker as gpu
from sft_cpu_worker import input_profile
from sft_inputs import BATCH, SHAPE, TOTAL, RESPONSE, encode_row, registered


def synthetic_evidence(base, node, job, rows, judge):
    reference = {}
    for name in job['modules']:
        root = 'reference' if name.startswith('slime.') else 'reference-Megatron-LM'
        reference[name] = ['/opt/researchboost/ws/targets/' + root + '/' + name.replace('.', '/') + '.py', 'ref']
    text = ''.join(f'{i//8}:{i%8}:{v}\n' for i, v in enumerate(rows))
    for phase in ('ref', 'cand_transfer'):
        for cp in range(8):
            rank = 8*node+cp
            actor = dict(rank=rank, job=job['nonce'], node=node, phase=phase, device=f'uuid{rank}',
                         shape=SHAPE, mesh=[16, 1, 2, 8, 8, 1, node, cp, cp], environment=job['environment'],
                         files=job['modules'] if phase != 'ref' else reference)
            path = base / 'witness' / f'{phase}-{rank}.json'
            gpu.publish(path, actor)
            path.with_suffix('.rows').write_text(text)
    if node:
        return
    out = base / 'work/out'
    summary = dict(rc=0, status='ok', n_steps_logged=5, losses=[1.]*5, grad_norms=[2.]*5,
                   actor_train_times_s=[9., 1., 2., 3., 4.])
    log = ''
    for i, time in enumerate(summary['actor_train_times_s']):
        log += 'step %d: ' % i + json.dumps({'train/loss': 1., 'train/grad_norm': 2.}) + '\n'
        log += 'perf %d: ' % i + json.dumps({'perf/actor_train_time': time}) + '\n'
    for phase in ('ref', 'cand_transfer'):
        (out / phase).mkdir(parents=True)
        (out / phase / 'train.log').write_text(log)
    gpu.publish(out / 'ref_summary.json', summary)
    cand = dict(summary, correctness=judge.check_correctness(summary, summary))
    gpu.publish(out / 'result_122b_16gpu_sft.json',
                dict(reference=summary, candidate_direct=cand, cand_env=job['environment'], cand_args=job['train_args']))


def fake_docker():
    config = gpu.read(Path(os.environ['SFT_WORKER_CONFIG']))
    if sys.argv[1] == 'image':
        print(config['native_pins']['image'])
        return
    if sys.argv[1] == 'rm':
        return
    assert sys.argv[1:3] == ['run', '--pull=never']
    assert sys.argv[-3:] == ['--cpu-offload', '--data', '/synthetic.jsonl']
    base = Path(os.environ['EVIDENCE'])
    node = int(os.environ['NODE_RANK'])
    stage = Path(os.environ['P'])
    job = gpu.read(stage / 'observer/job.json')
    assert job == gpu.read(base / 'staged.json') and not job['capture']
    assert job['hosts'][node] == os.environ['NODE_IP']
    assert gpu.tree_digest(Path(os.environ['CAND'])) == job['tree_sha256']
    assert gpu.file_digest(stage / 'chat.jsonl') == job['chat']
    rows = gpu.read(Path(config['workloads'][job['workload_sha256']]['inputs']) / 'payload.json')['rows']
    synthetic_evidence(base, node, job, rows, gpu.checked_code(config)[1])


class Native(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run_dir = Path(self.tmp.name)
        # Fixture-only pin computation. The production CLI has no inspection
        # directory fallback and never derives pins from the files it executes.
        inspection = ROOT / 'native-source'
        base = Path(os.environ.get('SFT_TEST_ORIGINALS', inspection if inspection.is_dir() else gpu.DEFAULT_SOURCE_DIR))
        if not base.is_dir():
            base = self.run_dir / 'originals'
            base.mkdir()
            (base / gpu.LAUNCH).write_text(
                '#!/bin/bash\n'
                'set -euo pipefail\n'
                'DATA_HOST_FILE=/path/to/sft_128k_64.jsonl\n'
                'CAND_TAR=/path/to/submission.tar.gz\n'
                f'IMG={gpu.IMAGE}\n'
                'docker run --rm --name "$CN" \\\n'
                '  --gpus all \\\n'
                '  -v "$LA:/opt/researchboost/assets:ro" \\\n'
                '  -e PYTHONDONTWRITEBYTECODE=1 \\\n'
                '  "$IMG" -c \'\n'
                'if [ "$NODE_RANK" = "0" ]; then\n'
                '  ray start --head --node-ip-address "$HEAD_IP" --port "$RAY_PORT"\n'
                'else\n'
                '  ray start --address="$HEAD_IP:$RAY_PORT" --node-ip-address "$NODE_IP"\n'
                'fi\n'
                '\' -- "${EXTRA_ARGS[@]}"\n'
                'rc=$?\n'
                'exit $rc\n'
            )
            (base / gpu.JUDGE).write_text(
                'import json, re, statistics\n'
                'def parse_train_log(log_path):\n'
                '    steps = {}\n'
                '    for ln in log_path.read_text(errors="replace").splitlines():\n'
                '        for pat in (r"perf\\s+(\\d+):\\s*(\\{.*\\})", r"step\\s+(\\d+):\\s*(\\{.*\\})"):\n'
                '            m = re.search(pat, ln)\n'
                '            if m:\n'
                '                steps.setdefault(int(m.group(1)), {}).update(json.loads(m.group(2)))\n'
                '    return steps\n'
                'def check_correctness(ref_res, cand_res):\n'
                '    rl, cl = ref_res.get("losses") or [], cand_res.get("losses") or []\n'
                '    rg, cg = ref_res.get("grad_norms") or [], cand_res.get("grad_norms") or []\n'
                '    n = min(len(rl), len(cl))\n'
                '    if n < 3:\n'
                '        return {"passed": False, "reason": f"too few logged loss steps ({n})"}\n'
                '    loss_rel = [abs(cl[i] - rl[i]) / max(abs(rl[i]), 1e-6) for i in range(n)]\n'
                '    loss_abs = [abs(cl[i] - rl[i]) for i in range(n)]\n'
                '    gn_rel = [abs(cg[i] - rg[i]) / max(abs(rg[i]), 1e-6) for i in range(min(len(rg), len(cg)))]\n'
                '    ok = loss_rel[0] <= 0.005 and max(loss_rel) <= 0.015 and max(loss_abs) <= 0.02 and (not gn_rel or statistics.mean(gn_rel) <= 0.15)\n'
                '    return {"passed": ok, "steps_compared": n, "ref_losses": rl[:n], "cand_losses": cl[:n],\n'
                '            "loss_rel_diffs": [round(x, 6) for x in loss_rel], "max_loss_rel": round(max(loss_rel), 6),\n'
                '            "max_loss_abs": round(max(loss_abs), 6), "grad_norm_rel_mean": round(statistics.mean(gn_rel), 5) if gn_rel else None}\n'
            )
            (base / gpu.MODEL_SH).write_text('MODEL_ARGS=()\n')
        self.config = dict(native_source_dir=str(base))
        if base == inspection and not (base / gpu.MODEL_SH).is_file():
            model = self.run_dir / gpu.MODEL_SH
            model.write_text('MODEL_ARGS=()\n')
            self.config['model_script'] = str(model)
        else:
            model = base / gpu.MODEL_SH
        self.pins = {p.name: gpu.file_digest(p) for p in (base / gpu.LAUNCH, base / gpu.JUDGE, model)}
        self.config['native_pins'] = self.pins
        code, self.judge = gpu.checked_code(self.config)
        self.script = code[gpu.LAUNCH].decode()

    def test_launcher_and_pins(self):
        body = gpu.container_script(self.script)
        subprocess.run(['bash', '-n'], input=body, text=True, check=True)
        self.assertNotIn('DATA_HOST_FILE', body)
        self.assertNotIn('CAND_TAR', body)
        self.assertIn('--pull=never', body)
        self.assertIn('ray start --address=', body)
        for name in self.pins:
            pins = self.pins.copy()
            pins[name] = 'wrong'
            with self.assertRaises(ValueError):
                gpu.checked_code(dict(self.config, native_pins=pins))
        with self.assertRaises(ValueError):
            gpu.checked_code(dict(self.config, native_source_dir=str(self.run_dir / 'missing')))

    def test_arbitrary_framework_submission_and_frozen_identity(self):
        seed = self.run_dir / 'seed'
        seed.mkdir()
        (seed / 'switches.json').write_text(json.dumps(dict(environment=dict(), train_args=[])))
        from sft_source import GROUPED_MM, IllegalRevision
        for rel in (gpu.PIPELINE, GROUPED_MM):
            (seed / rel).parent.mkdir(parents=True, exist_ok=True)
            (seed / rel).write_text('pass\n')
        digest = gpu.tree_digest(seed)
        config = dict(trusted_seed=str(seed), trusted_seed_sha256=digest)
        with gpu.admitted(seed, config) as (tree, actual):
            self.assertEqual(gpu.tree_digest(tree), actual)
            self.assertEqual(actual, digest)
        candidate = self.run_dir / 'candidate'
        shutil.copytree(seed, candidate)
        (candidate / 'extra.py').write_text('pass\n')
        config['reviewed_trees'] = [digest]  # legacy registry lacking the new candidate
        candidate_digest = gpu.tree_digest(candidate)
        with gpu.admitted(candidate, config, expected_digest=candidate_digest) as (tree, actual):
            self.assertEqual((tree / 'extra.py').read_bytes(), b'pass\n')
            self.assertEqual(actual, gpu.tree_digest(candidate))
        with self.assertRaisesRegex(ValueError, 'differs from frozen'):
            with gpu.admitted(candidate, config, expected_digest=digest):
                self.fail('The frozen source changed')
        for flags in (dict(environment={'SLIME_FAST_CONV1D_CP': '0'}),
                      dict(environment={'WITNESS_NODE': '1'}),
                      dict(train_args=['--optimizer=sgd']), dict(megatron_args=['--seed', '9'])):
            switches = dict(environment={}, train_args=[])
            switches.update(flags)
            (candidate / 'switches.json').write_text(json.dumps(switches))
            with self.assertRaises(IllegalRevision):
                with gpu.admitted(candidate, config):
                    self.fail('Changed protected invocation')
        shutil.copyfile(seed / 'switches.json', candidate / 'switches.json')
        (candidate / GROUPED_MM).write_text('modified = True\n')
        with self.assertRaisesRegex(ValueError, 'Protected kernel'):
            with gpu.admitted(candidate, config):
                self.fail('Protected device source changed')

    def test_deadlines(self):
        with self.assertRaises(TimeoutError):
            gpu.wait(self.run_dir / 'missing', 0)
        for limit in (0, -1, True, gpu.TIMEOUTS['launch'] + 1):
            with self.assertRaises(ValueError):
                gpu.timeouts(dict(native_timeouts=dict(launch=limit)))

    def payload(self, seed='tree', hf=None):
        folder = self.run_dir
        payload = dict(schema='synthetic-qwen35-v1', split='hidden', shape=SHAPE, seed_tree=seed, hf_sha256=hf,
                       response=RESPONSE, total=TOTAL, steps=5, rows=[])
        with (folder / 'rows.bin').open('wb') as f:
            for i in range(5*BATCH):
                row = encode_row([i]*TOTAL, [1]*RESPONSE)
                f.write(row)
                payload['rows'].append(sha256(row).hexdigest())
        (folder / 'chat.jsonl').write_text('synthetic')
        for name in ('rows.bin', 'chat.jsonl'):
            payload[name] = gpu.file_digest(folder / name)
        return payload

    def test_registration(self):
        folder = self.run_dir
        payload = self.payload()
        data = json.dumps(payload).encode()
        self.assertEqual(registered(data, folder, 'tree'), payload)
        with self.assertRaises(ValueError):
            input_profile(data, dict(), dict(), dict())
        legacy = input_profile(b'geometry', dict(), dict(), dict())
        self.assertTrue(legacy['surrogate'])
        self.assertEqual(legacy['calibration_scope'], 'legacy_geometry_control')
        generated = input_profile(data, dict(inputs=folder, routing='synthetic'),
                                  dict(trusted_seed_sha256='tree'), dict())
        self.assertEqual(generated['calibration_scope'], 'registered_input_synthetic_route_control')
        self.assertFalse(generated['native_equivalent'])
        (folder / 'chat.jsonl').write_text('changed')
        with self.assertRaises(ValueError):
            registered(data, folder, 'tree')
        with self.assertRaises(ValueError):
            encode_row([0]*TOTAL, [1]*(RESPONSE-1)+[0])

    def test_frozen_pair_with_fake_docker_and_normal_verifier(self):
        from blind_loop import Observation
        from run_transfer_blind import select, trusted_worker, verify
        from sft_native_verify import selections
        from unittest.mock import patch

        root = self.run_dir.resolve()
        seed, store, registry = root / 'seed', root / 'store', root / 'registry.json'
        seed.mkdir()
        gpu.publish(seed / 'switches.json', dict(train_args=[], environment={}))
        for name in (gpu.PIPELINE, gpu.DDP, gpu.BUCKETS, gpu.MOE,
                     Path('moe_sft/slime/slime/backends/megatron_utils/model.py')):
            (seed / name).parent.mkdir(parents=True, exist_ok=True)
            (seed / name).write_text('policy = 1\n')
        digest = gpu.tree_digest(seed)
        hf, dist = root / gpu.MODEL, root / (gpu.MODEL + '_torch_dist')
        hf.mkdir()
        dist.mkdir()
        (dist / 'latest_checkpointed_iteration.txt').write_text('0')
        self.pins.update(hf=gpu.tree_digest(hf), dist=gpu.tree_digest(dist), image='sha256:' + '1'*64)
        plan = self.payload(digest, self.pins['hf'])
        payload = json.dumps(plan).encode()
        holdout = root / 'payload.json'
        holdout.write_bytes(payload)
        workload = dict(inputs=str(root), routing='synthetic')
        self.config.update(trusted_seed=str(seed), trusted_seed_sha256=digest, assets=str(root), scratch=str(root),
                           native_store=str(store), hosts=['127.0.0.1', '127.0.0.2'], native_timeouts={'peer': 20},
                           workloads={gpu.file_digest(holdout): workload})
        gpu.publish(registry, dict(self.config, hosts=['127.0.0.1']))
        diff = f'--- a/{gpu.PIPELINE}\n+++ b/{gpu.PIPELINE}\n@@ -1 +1 @@\n-policy = 1\n+policy = 2\n'

        def cpu(tree, data):
            profile = input_profile(data, workload, self.config, {}) if data == payload else {}
            return Observation(True, 1 if (tree / gpu.PIPELINE).read_text() == 'policy = 2\n' else 2, profile)

        result = select('sft', seed, digest, b'public', payload, cpu, 1, 30,
                        proposal=lambda *a, **kw: dict(hypothesis='policy', source=json.dumps(dict(patch=diff))))
        frozen = root / 'frozen.json'
        gpu.publish(frozen, result)
        selected = result['selected']
        candidate = selected['candidate_tree_sha256']
        self.assertNotEqual(candidate, digest)
        for change in (dict(sha256='wrong'), dict(public=selected['public'][:1]),
                       dict(hidden=dict(selected['hidden'], tree_sha256=digest))):
            with self.assertRaises(ValueError):
                selections(dict(result, selected=dict(selected, **change)), digest, payload)
        with self.assertRaises(ValueError):
            selections(result, digest, payload+b'\n')

        # No system Docker on PATH. The Python workers still execute the pinned
        # launcher through Bash, stage the full trees and independently rescore.
        tools = root / 'bin'
        tools.mkdir()
        (tools / 'bash').symlink_to(shutil.which('bash'))
        def executable(name, body):
            program = tools / name
            program.write_text(f'#!{sys.executable}\nimport os, sys\n' + body)
            program.chmod(0o700)
            return program
        executable('docker', f'sys.path.insert(0, {str(ROOT / "tests")!r})\n'
                   'from test_sft_native_worker import fake_docker\nfake_docker()\n')
        worker = executable('gpu-worker', f'os.execv(sys.executable, [sys.executable, {gpu.__file__!r}, *sys.argv[1:]])')
        env = dict(os.environ, SFT_WORKER_CONFIG=str(registry), PATH=str(tools))
        cmd = [sys.executable, ROOT / 'eval/sft_native_verify.py', '--seed', seed, '--seed-sha256', digest,
               '--frozen', frozen, '--holdout', holdout]
        def invoke(*args):
            return json.loads(subprocess.check_output([*cmd, *args], env=env, timeout=60))
        report = invoke('--preflight')
        self.assertEqual(report['status'], 'requires_two_gpu_nodes')
        self.assertEqual(report['missing'], [digest, candidate])
        self.assertFalse(store.exists())
        registry.write_text(json.dumps(self.config))
        missing = subprocess.run([sys.executable, gpu.__file__, '--case', 'sft', '--tree', seed,
                                  '--output', root / 'no-score'], input=payload, env=env,
                                 stderr=subprocess.PIPE, timeout=30)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn(b'Native measurement required', missing.stderr)
        self.assertFalse((root / 'no-score').exists())
        with subprocess.Popen([*cmd, '--node', '1', '--attempt-id', 'first'], env=env,
                              stdout=subprocess.PIPE) as peer:
            self.assertEqual(invoke('--node', '0', '--attempt-id', 'first')['status'], 'receipts_available')
            self.assertEqual(peer.wait(timeout=30), 0)
        self.assertEqual(invoke('--preflight')['missing'], [])
        before = gpu.tree_digest(store)
        self.assertEqual(invoke('--node', '0', '--attempt-id', 'retry')['status'], 'receipts_available')
        self.assertEqual(gpu.tree_digest(store), before)
        with patch.dict(os.environ, SFT_WORKER_CONFIG=str(registry)):
            verified = verify('sft', seed, digest, result, payload, cpu, trusted_worker(worker, 'sft', 30))
        self.assertEqual(verified['gpu']['candidate']['elapsed_ms'], 2500)
        self.assertEqual(verified['gpu']['candidate']['tree_sha256'], candidate)
        self.assertEqual(verified['gpu']['baseline']['tree_sha256'], digest)
        receipts = list(store.glob('*.json'))
        self.assertEqual(len(receipts), 2)
        receipt = gpu.read(receipts[0])
        job = receipt['job']
        with self.assertRaises(ValueError):
            gpu.measurement(self.config, dict(job, capture=True))
        run, seal = gpu.measurement(self.config, job)
        (run / '0/launcher.log').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'Frozen native evidence changed'):
            gpu.sealed_score(run, job, plan, self.judge, seal)
        receipts[0].write_bytes(receipts[1].read_bytes())
        with self.assertRaisesRegex(ValueError, 'Mismatched native receipt'):
            gpu.measurement(self.config, job)

    def test_all_actors_and_five_steps(self):
        run = self.run_dir
        job = dict(environment=dict(), train_args=[], modules=dict(module=['/cand/module.py', 'sha']))
        rows = [str(i) for i in range(40)]
        plan = dict(rows=rows)
        gpu.publish(run / 'nonce.json', 'nonce')
        for node in range(2):
            base = run / str(node)
            witness = base / 'witness'
            witness.mkdir(parents=True)
            gpu.publish(base / 'staged.json', dict(job, nonce='nonce'))
            gpu.publish(base / 'completed.json', 'nonce')
            synthetic_evidence(base, node, dict(job, nonce='nonce'), rows, self.judge)
        path = witness / 'cand_transfer-15.json'
        actor = gpu.read(path)
        text = path.with_suffix('.rows').read_text()
        out = run / '0/work/out'
        log = (out / 'cand_transfer/train.log').read_text()
        result = gpu.score(run, job, plan, self.judge)
        self.assertTrue(result['valid'])
        self.assertEqual(result['steady_actor_ms'], 2500)
        for node in range(2):
            (run / str(node) / 'staged.json').write_text(json.dumps(dict(job, nonce='nonce', capture=True)))
        self.assertEqual(gpu.score(run, dict(job, capture=True), plan, self.judge), {'valid': True})
        with self.assertRaises(ValueError):
            gpu.score(run, dict(job, capture=False), plan, self.judge)
        for node in range(2):
            (run / str(node) / 'staged.json').write_text(json.dumps(dict(job, nonce='nonce')))
        for change in (dict(files=dict()), dict(shape=dict()), dict(node=0), dict(rank=13)):
            path.write_text(json.dumps(dict(actor, **change)))
            with self.assertRaises(ValueError):
                gpu.score(run, job, plan, self.judge)
        path.write_text(json.dumps(actor))
        path.with_suffix('.rows').write_text(text[:-4])
        with self.assertRaises(ValueError):
            gpu.score(run, job, plan, self.judge)
        path.with_suffix('.rows').write_text(text)
        (out / 'cand_transfer/train.log').write_text(log.replace('train/grad_norm', 'other'))
        with self.assertRaises(ValueError):
            gpu.score(run, job, plan, self.judge)
        result_path = out / 'result_122b_16gpu_sft.json'
        report = gpu.read(result_path)
        report['candidate_direct'].update(status='ERROR', rc=-9)
        result_path.write_text(json.dumps(report))
        (out / 'cand_transfer/train.log').write_text('RuntimeError: CUDA out of memory\n')
        with self.assertRaises(TimeoutError):
            gpu.score(run, job, plan, self.judge)


if __name__ == '__main__':
    unittest.main()
