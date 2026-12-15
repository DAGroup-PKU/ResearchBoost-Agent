#!/usr/bin/env python3
"""Two-host native SFT launch, freeze, and offline trusted_worker rescoring."""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'pkg'), str(ROOT / 'gpu_unit')]
from sft_inputs import BATCH, SHAPE, file_digest, registered, require
from sft_source import BUCKETS, DDP, MOE, PIPELINE, stage_candidate
from transfer_revision import tree_digest
from verify_sft_native import verify

LAUNCH = 'run_122b_16gpu_moesft.sh'
JUDGE = 'bench_moe_sft_122b_16gpu.py'
MODEL = 'Qwen3.5-122B-A10B'
MODEL_SH = 'qwen3.5-122B-A10B.sh'
IMAGE = os.environ.get(
    'SFT_NATIVE_IMAGE',
    'registry.example.internal/rbb/slime_grpo-main:59d106cb6b8f4edb9210b8012b95d64217d637da2a504feaaa1b83854596b04a',
)
ORIGINALS = (LAUNCH, JUDGE, MODEL_SH)
DEFAULT_SOURCE_DIR = ROOT.parent / 'moe_sft_122b'
TIMEOUTS = dict(peer=2400, docker=60, launch=8400, total=14400)
OBSERVER = [ROOT / 'eval/sft_native' / name for name in ('driver.py', 'sitecustomize.py')] + [ROOT / 'pkg/sft_inputs.py']


def read(path):
    return json.loads(path.read_bytes())


def publish(path, obj):
    tmp = path.with_suffix('.partial')
    with tmp.open('x') as f:
        json.dump(obj, f, allow_nan=False, sort_keys=True)
    tmp.rename(path)


def checked_code(config):
    # No search path, candidate imports, or unchecked fallback. Use the exact
    # bytes verified here for both the host judge and read-only Docker mounts.
    base = Path(config.get('native_source_dir', DEFAULT_SOURCE_DIR))
    paths = {name: base / name for name in ORIGINALS}
    if 'model_script' in config:
        paths[MODEL_SH] = Path(config['model_script'])
    code = {}
    for name, path in paths.items():
        require(path.is_absolute() and path.is_file(), f'Missing trusted original: {name}')
        code[name] = path.read_bytes()
        require(code[name] and sha256(code[name]).hexdigest() == config['native_pins'][name],
                f'Unpinned original: {name}')
    judge = types.ModuleType('original_judge')
    exec(compile(code[JUDGE], JUDGE, 'exec'), judge.__dict__)
    return code, judge


def timeouts(config):
    limits = {**TIMEOUTS, **config.get('native_timeouts', {})}
    require(limits.keys() == TIMEOUTS.keys() and all(type(v) is int and 0 < v <= TIMEOUTS[k]
            for k, v in limits.items()), 'Invalid native timeout')
    return limits


@contextmanager
def deadline(seconds):
    # Bound input, admission, asset hashing and staging as well as Ray. Raise
    # through subprocess.run so its child and the named container are cleaned up.
    def stop(signum, frame):
        raise TimeoutError('Native worker deadline or cancellation')
    old = {sig: signal.signal(sig, stop) for sig in (signal.SIGALRM, signal.SIGTERM)}
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        for sig, handler in old.items():
            signal.signal(sig, handler)


@contextmanager
def admitted(tree, config, scratch=None, expected_digest=None):
    # A control and a new RBA submission use the same source partition.
    digest = tree_digest(tree)
    if expected_digest is not None:
        require(digest == expected_digest, 'Source differs from frozen submission')
    seed = Path(config['trusted_seed']).resolve(strict=True)
    seed_hash = config['trusted_seed_sha256']
    require(tree_digest(seed) == seed_hash, 'Seed drift')
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        staged = Path(tmp).resolve() / 'cand'
        stage_candidate(tree, seed, staged, digest, seed_hash)
        require(tree_digest(seed) == seed_hash, 'Seed changed during admission')
        yield staged, digest
        require(tree_digest(staged) == tree_digest(tree) == digest, 'Native source drift')


def container_script(original):
    # Keep the pinned Docker options, CUDA compatibility, both Ray branches
    # and argument forwarding. Never run its host staging or fallback paths.
    body = original[original.index('docker run --rm'):original.index('\nrc=$?')]
    before = body[:body.index('  -v "$LA:')]
    after = body[body.index('  -e PYTHONDONTWRITEBYTECODE=1'):]
    require('IMG=' + IMAGE + '\n' in original and '"$IMG" -c' in after, 'Wrong original container')
    before = before.replace('docker run --rm', 'exec docker run --pull=never --rm')
    mounts = r'''  -v "$HF:/opt/researchboost/assets/Qwen3.5-122B-A10B:ro" \
  -v "$DIST:/opt/researchboost/assets/Qwen3.5-122B-A10B_torch_dist:ro" \
  -v "$P/model.sh:/opt/researchboost/qwen3.5-122B-A10B.sh:ro" \
  -v "$P/observer/driver.py:/opt/researchboost/bench_moe_sft_122b_16gpu.py:ro" \
  -v "$P/observer:/observer:ro" -v "$CAND:/cand:ro" \
  -v "$P/chat.jsonl:/synthetic.jsonl:ro" -v "$P/scratch:/tmp" \
  -v "$EVIDENCE/work:/work" -v "$EVIDENCE/witness:/witness" -v "$SYNC_DIR:/sync" \
  -e WITNESS_NODE="$NODE_RANK" \
'''
    return 'set -euo pipefail\nEXTRA_ARGS=("$@")\n' + before + mounts + after


def identify(tree, digest, payload, config, capture, *, preflight=False):
    key = sha256(payload).hexdigest()
    require(key in config['workloads'], 'Unregistered native SFT workload')
    workload = config['workloads'][key]
    pins = config['native_pins']
    seed_hash = config['trusted_seed_sha256']
    directory = Path(workload['inputs'])
    plan = registered(payload, directory, seed_hash)
    require(plan['hf_sha256'] == pins['hf'], 'Wrong tokenizer or model')
    require(re.fullmatch('[0-9a-f]{64}', pins['hf']), 'Require original asset digest')
    dist_pin = pins['dist']
    if isinstance(dist_pin, list):
        require(len(dist_pin) == 2 and all(isinstance(h, str) and re.fullmatch('[0-9a-f]{64}', h) for h in dist_pin),
                'Require original asset digest')
    else:
        require(isinstance(dist_pin, str) and re.fullmatch('[0-9a-f]{64}', dist_pin), 'Require original asset digest')
    require(re.fullmatch('sha256:[0-9a-f]{64}', pins['image']), 'Require immutable Docker ID')
    hosts = [str(IPv4Address(addr)) for addr in config.get('hosts', [])]
    if not preflight or len(hosts) >= 2:
        require(len(hosts) == len(set(hosts)) == 2, 'Need two distinct GPU hosts')
    modules = {}
    # Import provenance anchors, not a list of files allowed to change.
    for path in (PIPELINE, BUCKETS, DDP, MOE, Path('moe_sft/slime/slime/backends/megatron_utils/model.py')):
        name = '.'.join(path.with_suffix('').parts[2:])
        modules[name] = ['/cand/' + path.as_posix(), file_digest(tree / path)]
    switches = read(tree / 'switches.json')
    job = dict(workload_sha256=key, tree_sha256=digest, seed=seed_hash, capture=capture, chat=plan['chat.jsonl'],
               hosts=hosts, pins=pins, modules=modules, environment=switches['environment'],
               train_args=switches['train_args'],
               observer={p.name: file_digest(p) for p in OBSERVER})
    return job, plan, directory


def wait(path, seconds):
    until = time.monotonic() + seconds
    delay = 0.1
    while not path.is_file():
        remaining = until - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f'Peer did not publish {path.name}')
        time.sleep(min(remaining, delay))
        delay = min(2, 2 * delay)
    return read(path)


def launch(node, run, tree, directory, job, config, code, limits):
    script = container_script(code[LAUNCH].decode())
    require(node in (0, 1), 'Invalid synthetic worker rank')
    pins = job['pins']
    run.mkdir(exist_ok=True)
    evidence = run / str(node)
    evidence.mkdir()
    if node == 0:
        (run / 'sync').mkdir()
        publish(run / 'nonce.json', uuid.uuid4().hex)
    nonce = wait(run / 'nonce.json', limits['peer'])
    require(re.fullmatch('[0-9a-f]{32}', nonce), 'Unexpected run identity')
    job = dict(job, nonce=nonce)
    assets = Path(config['assets']).resolve(strict=True)
    hf, dist = assets / MODEL, assets / (MODEL + '_torch_dist')
    expected_dist = pins['dist'][node] if isinstance(pins['dist'], list) else pins['dist']
    require((dist / 'latest_checkpointed_iteration.txt').is_file() and tree_digest(hf) == pins['hf']
            and tree_digest(dist) == expected_dist, 'Unpinned local model asset')
    image = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', IMAGE],
                                    text=True, timeout=limits['docker']).strip()
    require(image == pins['image'], 'Local original image does not match pin')
    with tempfile.TemporaryDirectory(dir=config['scratch']) as tmp:
        p = Path(tmp).resolve()
        (p / 'observer').mkdir()
        for source in OBSERVER:
            target = p / 'observer' / source.name
            shutil.copyfile(source, target)
            require(file_digest(target) == job['observer'][source.name], 'Observer changed during staging')
        publish(p / 'observer/job.json', job)
        (p / 'observer' / JUDGE).write_bytes(code[JUDGE])
        (p / 'model.sh').write_bytes(code[MODEL_SH])
        shutil.copyfile(directory / 'chat.jsonl', p / 'chat.jsonl')
        require(file_digest(p / 'chat.jsonl') == job['chat'], 'Input changed during staging')
        (p / 'scratch').mkdir()
        (evidence / 'work/out').mkdir(parents=True)
        (evidence / 'witness/routes').mkdir(parents=True)
        publish(evidence / 'staged.json', job)
        require(wait(run / str(1-node) / 'staged.json', limits['peer']) == job, 'Peer staged a different job')
        require(tree_digest(tree) == job['tree_sha256'], 'Staged source changed before launch')
        name = f'tl-sft-{nonce}-{node}'
        env = dict(os.environ, IMG=image, P=str(p), CAND=str(tree), CN=name, EVIDENCE=str(evidence),
                   HF=str(hf), DIST=str(dist),
                   NODE_RANK=str(node), NODE_IP=job['hosts'][node], HEAD_IP=job['hosts'][0], RAY_PORT='6379',
                   SYNC_DIR=str(run / 'sync'))
        command = ['bash', '-c', script, '--', '--tp', '1', '--pp', '2', '--cp', '8', '--ep', '8',
                   '--steps', '5', '--gbs', '8', '--max-toks', '16384', '--cpu-offload', '--data', '/synthetic.jsonl']
        try:
            with (evidence / 'launcher.log').open('xb') as log:
                subprocess.run(command, env=env, check=True, timeout=limits['launch'], stdout=log, stderr=subprocess.STDOUT)
        finally:
            subprocess.run(['docker', 'rm', '-f', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=limits['docker'])
    return nonce


def check_actors(run, job, plan, phase, oom=False):
    rows = [f'{i//BATCH}:{i%BATCH}:{value}' for i, value in enumerate(plan['rows'])]
    seen, devices, sources = set(), set(), dict()
    for node in range(2):
        witness = run / str(node) / 'witness'
        records = list(witness.glob(phase + '-*.json'))
        require(len(records) == 8, 'Missing eight training actors on host')
        stages = set()
        for path in records:
            actor = read(path)
            rank = actor['rank']
            pp, cp = divmod(rank, 8)
            require(type(rank) is int and 0 <= rank < 16 and rank not in seen and
                    path.name == f'{phase}-{rank}.json' and actor['phase'] == phase and
                    actor['node'] == node and actor['job'] == job['nonce'], 'Actor identity mismatch')
            seen.add(rank)
            stages.add(pp)
            require(len(stages) == 1, 'EP8 must be intra-host')
            require(actor['device'] and actor['device'] not in devices, 'Repeated GPU')
            devices.add(actor['device'])
            require(actor['mesh'] == [16, 1, 2, 8, 8, 1, pp, cp, cp] and actor['shape'] == SHAPE,
                    'Effective native shape changed')
            if phase == 'cand_transfer':
                require(actor['files'] == job['modules'] and actor['environment'] == job['environment'],
                        'Actor did not load staged candidate code or switches')
            else:
                require(actor['files'].keys() == job['modules'].keys(), 'Missing reference module')
                for module, (name, digest) in actor['files'].items():
                    root = 'reference' if module.startswith('slime.') else 'reference-Megatron-LM'
                    expected = '/opt/researchboost/ws/targets/' + root + '/' + module.replace('.', '/') + '.py'
                    require(name == expected and sources.setdefault(module, digest) == digest,
                            'Stock reference not loaded consistently across hosts')
            actual = path.with_suffix('.rows').read_text().splitlines()
            require(actual == rows or (oom and actual and actual == rows[:len(actual)]),
                    'Wrong per-rank training token IDs, mask or step order')
    return devices


def score(run, job, plan, judge):
    nonce = read(run / 'nonce.json')
    job = dict(job, nonce=nonce)
    for node in range(2):
        evidence = run / str(node)
        require(read(evidence / 'staged.json') == job and read(evidence / 'completed.json') == nonce,
                'Missing matching peer completion')
    out = run / '0/work/out'
    result = read(out / 'result_122b_16gpu_sft.json')
    ref, cand = result['reference'], result['candidate_direct']
    require(ref == read(out / 'ref_summary.json') and result['cand_env'] == job['environment']
            and result['cand_args'] == job['train_args'], 'Wrong reference or candidate invocation')
    if ref['rc'] == -9 or cand['rc'] == -9:
        raise TimeoutError('Original Ray submission timed out or was killed')
    verdict = verify(judge, out / 'ref/train.log', ref, out / 'cand_transfer/train.log', cand)
    oom = verdict.get('failure') == 'out_of_memory'
    require(check_actors(run, job, plan, 'ref') == check_actors(run, job, plan, 'cand_transfer', oom),
            'Native phases used different GPUs')
    if not oom:
        require(cand['correctness'] == verdict['correctness'], 'Original verdict disagrees with rescoring')
    if job.get('capture'):
        return dict(valid=verdict['valid'])  # route calibration never supplies a benchmark time
    return verdict


def receipt_key(job):
    # Includes both hosts, pins, observer, seed, complete tree and payload.
    require(job['capture'] is False, 'Calibration is not a measurement')
    return sha256(json.dumps(job, sort_keys=True, allow_nan=False).encode()).hexdigest()


def native_store(config):
    store = Path(config.get('native_store', ''))
    require(store.is_absolute(), 'Use an absolute private shared native_store')
    return store.resolve()


def measurement(config, job):
    key = receipt_key(job)
    # Preserve explicit historical evidence pins. Never fall back on drift.
    entries = config['workloads'][job['workload_sha256']].get('frozen', {})
    if job['tree_sha256'] in entries:
        entry = entries[job['tree_sha256']]
        require(re.fullmatch('[0-9a-f]{64}', entry['sha256']), 'Invalid native seal')
        return Path(entry['run']), entry['sha256']
    if 'native_store' not in config:
        return None
    store = native_store(config)
    path = store / (key + '.json')
    try:
        receipt = read(path)
    except FileNotFoundError:
        return None
    require(receipt['job'] == job and re.fullmatch('[0-9a-f]{64}', receipt['attempt'])
            and re.fullmatch('[0-9a-f]{64}', receipt['sha256']), 'Mismatched native receipt')
    return store / receipt['attempt'] / key, receipt['sha256']


def sealed_score(run, job, plan, judge, expected=None):
    frozen = tree_digest(run)
    if expected is not None:
        require(frozen == expected, 'Frozen native evidence changed')
    verdict = score(run, job, plan, judge)
    require(tree_digest(run) == frozen, 'Native evidence changed during scoring')
    return frozen, verdict


def export_routes(run, job, frozen, dest):
    dest.mkdir()
    routes = dest / 'routes'
    routes.mkdir()
    geometry = dest / 'geometry'
    geometry.mkdir()
    layouts = [set() for _ in range(16)]
    for layer in range(1, 49):
        for mb in range(BATCH):
            counts = Counter()
            for rank in range(8):
                name = f'{layer}-{mb}-{rank}.bin'
                paths = [run / str(node) / 'witness/routes' / name for node in range(2)]
                source, = [p for p in paths if p.is_file() and not p.is_symlink()]
                require(source.stat().st_size == 16384*8, 'Incomplete route plan')
                shutil.copyfile(source, routes / name)
                counts.update((routes / name).read_bytes())
            for rank in range(8):
                layouts[8*((layer-1)//24)+rank].add(tuple(counts[32*rank+i] for i in range(32)))
    for rank, values in enumerate(layouts):
        publish(geometry / f'rank-{rank}.json', sorted(values))
    manifest = dict(workload_sha256=job['workload_sha256'], tree_sha256=job['tree_sha256'],
                    evidence_sha256=frozen, routes_sha256=tree_digest(routes))
    publish(dest / 'manifest.json', manifest)
    print('route_manifest_sha256:', file_digest(dest / 'manifest.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=['sft'], required=True)
    parser.add_argument('--tree', type=Path, required=True)
    parser.add_argument('--expected-tree-sha256', help='Digest of the specific submission selected for this run')
    parser.add_argument('--run', type=Path, help='Fresh shared cluster directory, launch or seal only')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--node', type=int, choices=[0, 1])
    action.add_argument('--preflight', action='store_true', help='Check source integrity and registered inputs without Docker')
    action.add_argument('--seal', action='store_true')
    action.add_argument('--output', type=Path, help='Trusted worker interface; only accepts frozen measurements')
    parser.add_argument('--capture', action='store_true', help='Untimed calibration launch only')
    parser.add_argument('--export-routes', type=Path, help='Seal a calibration and export its route plan')
    a = parser.parse_args()
    config = read(Path(os.environ['SFT_WORKER_CONFIG']))
    limits = timeouts(config)
    with deadline(limits['total']):
        execute(a, config, limits)


def execute(a, config, limits):
    scratch = config['scratch'] if a.node is not None else None
    with admitted(a.tree, config, scratch, a.expected_tree_sha256) as (tree, digest):
        job, plan, directory = identify(tree, digest, sys.stdin.buffer.read(), config, a.capture,
                                        preflight=a.preflight)
        code, judge = checked_code(config)
        if a.node is not None:
            require(a.run and not a.export_routes, 'Need a fresh run path')
            nonce = launch(a.node, a.run.resolve(), tree, directory, job, config, code, limits)
    if a.node is not None:
        publish(a.run.resolve() / str(a.node) / 'completed.json', nonce)
        return
    if a.preflight:
        require(not (a.run or a.export_routes), 'Preflight is not a run')
        container_script(code[LAUNCH].decode())
        print(json.dumps(dict(source_admitted=True, tree_sha256=digest, workload_sha256=job['workload_sha256'],
                              native_measured=False, status='requires_two_gpu_nodes',
                              required_nodes=2, gpus_per_node=8)))
        return
    if a.seal:
        require(a.run and a.capture == bool(a.export_routes), 'Missing run path or calibration flag')
        run = a.run.resolve(strict=True)
        expected = None
    else:
        require(not (a.run or a.capture or a.export_routes), 'Unregistered run or calibration is not a score')
        entry = measurement(config, job)
        if entry is None:
            raise RuntimeError('Native measurement required: schedule eval/sft_native_verify.py on two GPU nodes')
        run, expected = entry
    frozen, verdict = sealed_score(run, job, plan, judge, expected)
    if a.export_routes:
        require(verdict['valid'], 'Calibration failed correctness')
        export_routes(run, job, frozen, a.export_routes)
    require(tree_digest(a.tree) == job['tree_sha256'], 'Native source drift')
    if a.seal:
        print(json.dumps(dict(sha256=frozen, valid=verdict['valid'], calibration=a.capture,
                              tree_sha256=job['tree_sha256'], workload_sha256=job['workload_sha256'])))
        return
    valid = verdict['valid']
    output = dict(valid=valid, elapsed_ms=verdict['steady_actor_ms'] if valid else None,
                  failure=None if valid else verdict.get('failure', 'incorrect_output'),
                  tree_sha256=job['tree_sha256'], workload_sha256=job['workload_sha256'],
                  profile=dict(native_five_step=int('steps' in verdict), surrogate=0,
                               native_evidence_sha256=frozen, correctness=verdict.get('correctness')))
    with a.output.open('x') as f:
        json.dump(output, f, allow_nan=False)


if __name__ == '__main__':
    main()
