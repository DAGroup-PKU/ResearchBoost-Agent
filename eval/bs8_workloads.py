"""Create and verify paired synthetic BS8 packages on the benchmark cluster."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from transfer_revision import tree_digest

ROOT = Path(__file__).resolve().parents[1]
UNIT = ROOT/'gpu_unit'
sys.path.insert(0, str(UNIT))
from bs8_prompts import canonical, digest, synthetic


def local_image(name):
    image = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', name], text=True).strip()
    if not image.startswith('sha256:') or len(image) != 71:
        raise RuntimeError('Expected a local benchmark image')
    return image


def native_image(config):
    gpu = config['native']
    image = local_image(gpu.get('image', '503a80d28767'))
    if not image.startswith('sha256:503a80d28767'):
        raise RuntimeError('Expected pinned Qwen3.5 BS8 judge, not another serving image')
    from bs8_preflight import check_model
    for file in (Path(config['paths']['model_config']), Path(gpu['model'])/'config.json'):
        check_model(file, gpu['config_sha256'])
    return image


def native_run(image, gpu, mounts, out, command, *, device=False):
    options = ['docker', 'run', '--rm', '--pull=never', '--gpus', 'all', '--network=none',
               '--shm-size=32g', '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864',
               '--security-opt=no-new-privileges', '-e', 'HF_HUB_OFFLINE=1',
               '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'PYTHONPATH=/operators',
               '-e', 'LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/cuda/lib64:/opt/sglang/lib/python3.12/site-packages/torch/lib']
    if device:
        options.extend(['-e', 'BS8_DEVICE_DIR=/device'])
    gpu = dict(gpu, kl_method='kl', judge_sha256='b72645ada30fb275da50cf1f0388b610610e04dc05f5197bdff7eee4a4c007f5')
    options.extend(['-e', 'BS8_CONFIG_SHA256='+gpu['config_sha256'],
                    '-e', 'BS8_KL_METHOD='+gpu['kl_method'],
                    '-e', 'BS8_JUDGE_SHA256='+gpu['judge_sha256']])
    shared = [(Path(gpu['model']), '/opt/researchboost/assets/Qwen3.5-35B-A3B'),
              (UNIT/'bs8_boot.py', '/operators/sitecustomize.py'),
              (UNIT/'bs8_client.py', '/operators/bs8_client.py'),
              (UNIT/'bs8_preflight.py', '/runner/bs8_preflight.py'),
              (UNIT/'verify_bs8_native.py', '/runner/verify_bs8_native.py'),
              (UNIT/'bs8_prompts.py', '/runner/bs8_prompts.py')]
    if gpu.get('assets'):
        shared.insert(0, (Path(gpu['assets']), '/opt/researchboost/assets'))
    for path, destination in [*shared, *mounts]:
        options.extend(['-v', f'{path.resolve(strict=True)}:{destination}:ro'])
    subprocess.run([*options, '-v', f'{out.resolve()}:/out:rw', '--entrypoint', '/opt/sglang/bin/python3',
                    image, *command], check=True)


def prompt_file(rows, layout):
    if layout == 'rows':
        return canonical(rows)
    if layout == 'input_ids':
        return canonical(dict(input_ids=rows))
    if layout == 'requests':
        return canonical([dict(split='visible', index=i, input_ids=row) for i, row in enumerate(rows)])
    raise ValueError('Unknown native prompt layout')


def seed_path(config):
    return Path(config['paths'].get('seed') or config.get('seed') or os.environ['BS8_SEED'])


def inventory(package, config, number, length):
    """No independent raw-capture or reference paths are accepted for transfer."""
    rows = synthetic(number, length)
    prompts = prompt_file(rows, config['native'].get('prompt_format', 'requests'))
    if (package/'prompts.json').read_bytes() != prompts or (package/'rows.json').read_bytes() != canonical(rows):
        raise ValueError('Changed synthetic prompt stream')
    inputs = package/'inputs'
    witness = json.loads((package/'witness.json').read_text())
    hashes = json.loads((inputs/'hashes.json').read_text())
    if (witness['prompt_rows_sha256'] != digest(rows) or len(hashes) != 4 or len(set(hashes)) != 4
            or witness['responses_sha256'] != digest(json.loads((inputs/'responses.json').read_text()))):
        raise ValueError('Incomplete native request witness')
    for i, (step, signature) in enumerate(zip(witness['steps'], hashes, strict=True)):
        file = inputs/f'router-step{i}-rank0.pt'
        if (step['file_sha256'] != sha256(file.read_bytes()).hexdigest() or step['input_sha256'] != signature
                or len(step['alignment_sha256']) != 64):
            raise ValueError('Router capture differs from attested native run')
    reference = package/'reference'
    for name in ('ref_self_kl.json', 'forced_ref1', 'forced_ref2', 'timing_visible.json'):
        if not (reference/name).exists():
            raise ValueError('Incomplete stock reference package')
    return dict(format='bs8-native-v1', seed=number, length=length,
                model_sha256=sha256(Path(config['paths']['model_config']).read_bytes()).hexdigest(),
                prompts_sha256=sha256(prompts).hexdigest(), prompt_mount='/opt/researchboost/ws/task/prompts_visible.json',
                judge_sha256='b72645ada30fb275da50cf1f0388b610610e04dc05f5197bdff7eee4a4c007f5',
                reference_sha256=tree_digest(reference), witness=witness)


def verified_package(config, payload, seed, *, image=None):
    pinned = config['workloads'][sha256(payload).hexdigest()]
    package = Path(pinned['package']).resolve(strict=True)
    manifest = json.loads(payload)
    if payload != (package/'workload.json').read_bytes():
        raise RuntimeError('Worker received the wrong native workload')
    expected = inventory(package, config, manifest['seed'], manifest['length'])
    expected.update(seed_sha256=tree_digest(seed), image=image or manifest['image'])
    if (not expected['image'].startswith('sha256:503a80d28767') or len(expected['image']) != 71
            or expected['model_sha256'] != config['native']['config_sha256']):
        raise RuntimeError('Wrong native judge or model identity')
    if payload != canonical(expected):
        raise RuntimeError('Benchmark provenance mismatch')
    return package


def generate(config, root, number, length):
    root.mkdir()
    rows = synthetic(number, length)
    gpu = dict(config['native'], prompt_mount='/opt/researchboost/ws/task/prompts_visible.json', kl_method='kl')
    seed = seed_path(config)
    before = tree_digest(seed)
    if before != config['seed_sha256']:
        raise RuntimeError('Untrusted source for capture')
    (root/'rows.json').write_bytes(canonical(rows))
    (root/'prompts.json').write_bytes(prompt_file(rows, gpu.get('prompt_format', 'requests')))
    image = native_image(config)
    mounts = [(seed, '/submission'), (root/'prompts.json', gpu['prompt_mount'])]
    for script in ('produce_bs8_native', 'pin_bs8_workload', 'capture_seed_router', 'prepare_bs8_trace_inputs'):
        mounts.append((UNIT/(script+'.py'), '/runner/'+script+'.py'))
    native_run(image, gpu, mounts, root, ['/runner/produce_bs8_native.py', '--seed', str(number),
               '--length', str(length), '--kl-method', gpu['kl_method']])
    if tree_digest(seed) != before:
        raise RuntimeError('Capture source changed')
    manifest = inventory(root, config, number, length)
    manifest.update(seed_sha256=before, image=image)
    (root/'workload.json').write_bytes(canonical(manifest))
    return manifest


def produce(config, root, public, heldout, length):
    if public == heldout:
        raise ValueError('Expected two distinct synthetic seeds')
    root.mkdir(exist_ok=False)
    registered, used = {}, set()
    for name, number in [('public', public), ('heldout', heldout)]:
        package = root/name
        manifest = generate(config, package, number, length)
        signatures = set(s['input_sha256'] for s in manifest['witness']['steps'])
        signatures.add(manifest['prompts_sha256'])
        signatures.add(manifest['reference_sha256'])
        if used.intersection(signatures):
            raise ValueError('Overlapping native benchmark artifacts')
        used.update(signatures)
        registered[digest(manifest)] = dict(package=str(package.resolve()))
    # Publish a paired registration only after both runs finish successfully.
    with (root/'workers.json').open('x') as stream:
        json.dump(dict(config, workloads=registered), stream, indent=2)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--config', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--public', type=int, required=True)
    cli.add_argument('--heldout', type=int, required=True)
    cli.add_argument('--length', type=int, default=8192)
    args = cli.parse_args()
    produce(json.loads(args.config.read_text()), args.output, args.public, args.heldout, args.length)
