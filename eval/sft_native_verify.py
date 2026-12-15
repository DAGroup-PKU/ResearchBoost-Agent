#!/usr/bin/env python3
"""Acquire missing original SFT measurements for run_transfer_blind.py verify.

Run once per scheduler host with the same unique allocation/attempt ID. No
remote commands: each host stages and runs only its own original Docker role.
"""
import argparse
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path

import sft_gpu_worker as gpu
from blind_loop import Observation
from run_transfer_blind import save_new
from sft_inputs import require
from transfer_revision import checkout, revision, tree_digest


def selections(frozen, seed_hash, payload):
    require((frozen['case'], frozen['seed_sha256'], frozen['holdout_sha256']) ==
            ('sft', seed_hash, sha256(payload).hexdigest()), 'Frozen experiment identity changed')
    selected = frozen['selected']
    baseline = revision(seed_hash)
    source = selected['source']
    require(sha256(baseline.encode()).hexdigest() == selected['baseline_sha256'] and
            sha256(source.encode()).hexdigest() == selected['sha256'] and
            selected['baseline_tree_sha256'] == seed_hash, 'Frozen source identity changed')
    # The last accepted proposal (not necessarily the last attempt) won.
    first, *rounds = selected['public']
    winner, observation = selected['baseline_sha256'], first['baseline']
    for row in rounds:
        if row['accepted'] is True:
            winner, observation = row['candidate_sha256'], row['observation']
    require(winner == selected['sha256'] and observation['valid'] is True, 'Not the frozen public selection')
    require(selected['hidden'] is not None, 'Missing CPU holdout')
    hidden = Observation(**selected['hidden'])
    require(hidden.valid is True and hidden.tree_sha256 == selected['candidate_tree_sha256'],
            'Missing matching valid CPU holdout')
    plan = json.loads(payload)
    require(plan['split'] == 'hidden' and hidden.profile.get('registered_inputs') == 1 and
            hidden.profile.get('split') == 'hidden' and hidden.profile.get('row_store_sha256') == plan['rows.bin'],
            'Expected the registered hidden CPU workload')
    return [(baseline, seed_hash), (source, hidden.tree_sha256)]


def acquire(args, config, limits, frozen_digest, jobs, code, judge):
    store = gpu.native_store(config)
    store.mkdir(mode=0o700, exist_ok=True)
    node = args.node
    # The original Ray ports are fixed. Never overlap two roles on a host.
    with (store / (config['hosts'][node] + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for key, (tree, job, plan, directory) in jobs.items():
            entry = gpu.measurement(config, job)
            if entry is None:
                pending.append(key)
            else:
                run, expected = entry
                gpu.sealed_score(run, job, plan, judge, expected)
        if not pending:
            return
        # Do not allow a restarted rank to join a stale/incomplete attempt.
        identity = [args.attempt_id, frozen_digest, list(jobs)]
        attempt = sha256(json.dumps(identity).encode()).hexdigest()
        session = store / attempt
        session.mkdir(exist_ok=True)
        (session / str(node)).mkdir()
        gpu.publish(session / str(node) / 'ready.json', pending)
        require(gpu.wait(session / str(1-node) / 'ready.json', limits['peer']) == pending,
                'Peer selected a different set of measurements')
        for key in pending:
            tree, job, plan, directory = jobs[key]
            run = session / key
            with gpu.deadline(limits['total']):
                nonce = gpu.launch(node, run, tree, directory, job, config, code, limits)
                require(tree_digest(tree) == job['tree_sha256'], 'Native source drift')
                gpu.publish(run / str(node) / 'completed.json', nonce)
                receipt = store / (key + '.json')
                if node == 0:
                    require(gpu.wait(run / '1/completed.json', limits['peer']) == nonce,
                            'Peer completed another launch')
                    seal, _ = gpu.sealed_score(run, job, plan, judge)
                    # fsync + link, never replace a concurrent winner. The
                    # trusted verifier still rehashes and replays the evidence.
                    save_new(receipt, dict(job=job, attempt=attempt, sha256=seal))
                else:
                    require(gpu.wait(receipt, limits['peer'])['attempt'] == attempt,
                            'Unexpected receipt from another attempt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--seed', type=Path, required=True)
    parser.add_argument('--seed-sha256', required=True)
    parser.add_argument('--holdout', type=Path, required=True)
    role = parser.add_mutually_exclusive_group(required=True)
    role.add_argument('--preflight', action='store_true')
    role.add_argument('--node', type=int, choices=(0, 1))
    parser.add_argument('--attempt-id', help='Fresh shared scheduler attempt ID, required for --node')
    args = parser.parse_args()
    if bool(args.attempt_id) != (args.node is not None):
        parser.error('Use --attempt-id with --node only, once per scheduler attempt')
    config = gpu.read(Path(os.environ['SFT_WORKER_CONFIG']))
    limits = gpu.timeouts(config)
    with ExitStack() as stack:
        with gpu.deadline(limits['total']):
            frozen = args.frozen.read_bytes()
            payload = args.holdout.read_bytes()
            require(config['trusted_seed_sha256'] == args.seed_sha256 == tree_digest(args.seed), 'Seed drift')
            sources = selections(json.loads(frozen), args.seed_sha256, payload)
            code, judge = gpu.checked_code(config)
            gpu.container_script(code[gpu.LAUNCH].decode())
            # Admit BOTH revisions before scheduling even the first training job.
            jobs = {}
            scratch = None if args.preflight else config['scratch']
            for source, expected in sources:
                root = stack.enter_context(checkout(args.seed, args.seed_sha256, source))
                tree, digest = stack.enter_context(gpu.admitted(root, config, scratch, expected))
                job, plan, directory = gpu.identify(tree, digest, payload, config, False, preflight=args.preflight)
                jobs[gpu.receipt_key(job)] = tree, job, plan, directory
        if args.preflight:
            missing = [job['tree_sha256'] for _, job, _, _ in jobs.values() if not gpu.measurement(config, job)]
            report = dict(status='requires_two_gpu_nodes' if missing else 'receipts_available',
                          required_nodes=2 if missing else 0, gpus_per_node=8, missing=missing,
                          native_measured=False, source_admitted=True)
        else:
            acquire(args, config, limits, sha256(frozen).hexdigest(), jobs, code, judge)
            report = dict(status='receipts_available', node=args.node)
    print(json.dumps(dict(report, workload_sha256=sha256(payload).hexdigest(),
                          baseline_tree_sha256=sources[0][1], candidate_tree_sha256=sources[1][1])))


if __name__ == '__main__':
    main()
