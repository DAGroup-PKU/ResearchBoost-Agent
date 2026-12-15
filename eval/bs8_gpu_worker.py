#!/usr/bin/env python3
"""Frozen BS8 verification using the benchmark image's actual timing and correctness gates."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from bs8_framework import Illegal, check_boundary
from bs8_workloads import ROOT, native_run, verified_package, seed_path, native_image
from transfer_revision import tree_digest


def native_device(config):
    """Pin the operator's complete device archive, independently of CPU pricing."""
    path = config['paths'].get('device')
    pin = config['native'].get('device_sha256')
    if path is None and pin is None:
        return None
    if not path or not pin:
        raise RuntimeError('Expected both paths.device and native.device_sha256')
    archive = Path(path).resolve(strict=True)
    required = ('hopper_bf16_moe_smallm.py', 'hopper_bf16_moe_ep8_h4096.cuh')
    if not all((archive/name).is_file() for name in required) or tree_digest(archive) != pin:
        raise RuntimeError('Incomplete or changed BS8 device archive')
    return archive


def measure(tree, package, config, image):
    gpu = config['native']
    mounts = [(tree, '/submission'),
              (package/'prompts.json', '/opt/researchboost/ws/task/prompts_visible.json'), (package/'rows.json', '/rows.json'),
              (package/'reference', '/reference')]
    archive = native_device(config)
    if archive is not None:
        mounts.extend([(ROOT/'pkg/bs8_device.py', '/operators/bs8_device.py'), (archive, '/device')])
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        out.chmod(0o777)
        native_run(image, gpu, mounts, out, ['/runner/verify_bs8_native.py', '/submission/qwen35moe_bs8/sglang',
                   '/submission/switches.json', '/reference', '/out/native', '--prompts', '/rows.json'],
                   device=archive is not None)
        result = json.loads((out/'native/verification.json').read_text())
    if archive is not None and tree_digest(archive) != gpu['device_sha256']:
        raise RuntimeError('BS8 device archive changed during native verification')
    if not result['valid']:
        return dict(valid=False, elapsed_ms=None, failure=result['failure'])
    ms = result['elapsed_ms']
    if (not math.isfinite(ms) or ms <= 0 or result['problems'] or result['forcing']['status'] != 'PASS'
            or result['samples']['status'] != 'PASS'):
        raise RuntimeError('Incomplete native verification')
    return dict(valid=True, elapsed_ms=ms)


def score(tree, payload, config):
    identity, before = sha256(payload).hexdigest(), tree_digest(tree)
    seed = seed_path(config)
    if tree_digest(seed) != config['seed_sha256']:
        raise RuntimeError('Trusted BS8 seed mismatch')
    image = native_image(config)
    package = verified_package(config, payload, seed, image=image)
    try:
        check_boundary(seed, tree)
    except Illegal:
        result = dict(valid=False, elapsed_ms=None, failure='invalid_candidate')
    else:
        # Mount the checked checkout read-only, even when CPU replay cannot observe it.
        result = measure(tree, package, config, image)
    if tree_digest(tree) != before:
        raise RuntimeError('Submission changed during native verification')
    return dict(**result, profile={}, tree_sha256=before, workload_sha256=identity)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case', choices=['bs8'], required=True)
    cli.add_argument('--tree', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cfg = json.loads(Path(os.environ['BS8_WORKER_CONFIG']).read_text())
    report = score(args.tree, sys.stdin.buffer.read(), cfg)
    with args.output.open('x') as stream:
        json.dump(report, stream, allow_nan=False)
