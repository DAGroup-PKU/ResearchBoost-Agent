#!/usr/bin/env python3
"""Replay submitted SRT. Price executed rank graphs independently of paired GPU quality."""
import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from transfer_revision import tree_digest
from bs128_frozen import IllegalRevision, identity, launch, materialize_prompts, native_image, PYTHON
from bs128_timing import (check_coverage, price, price_layout, check_order, equivalence,
                          is_flat_all_reduce_plan, validate_collective_plan)
from bs128_evidence import consume, resolve_timing
from bs128_fa3 import decode_orders

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'gpu_unit'))
from verify_bs128_native import adjudicate


class Unsupported(RuntimeError):
    pass


def workload(prompts):
    return [len(r['input_ids']) for r in json.loads(prompts)]


def validate_trace(trace, lengths, dp, scheduler_sha, ep=16):
    """Validate continuity and replica ownership outside the submitted interpreter."""
    if (trace['scheduler_sha256'] != scheduler_sha or trace['topology'] != [2, 16, ep, dp]
            or len(trace['replicas']) != dp):
        raise Unsupported('Wrong scheduler or effective topology')
    ends = [0] * 128
    counts = [0] * 128
    prefill = decode = 0
    for replica, plans in enumerate(trace['replicas']):
        for plan in plans:
            rows = plan['rows']
            if not rows or len({row[0] for row in rows}) != len(rows):
                raise Unsupported('Empty or duplicate plan')
            for rid, start, end in rows:
                if (any(type(x) is not int for x in (rid, start, end)) or
                        not 0 <= rid < 128 or rid % dp != replica):
                    raise Unsupported('Foreign request')
                if plan['mode'] == 'extend':
                    if start != ends[rid] or not start < end <= lengths[rid]:
                        raise Unsupported('Noncontiguous prefill')
                    ends[rid] = end
                    counts[rid] += int(end == lengths[rid])
                elif plan['mode'] == 'decode':
                    if (ends[rid] != lengths[rid] or not counts[rid] or
                            start != lengths[rid] + counts[rid] - 1 or end != start + 1):
                        raise Unsupported('Out-of-order decode')
                    counts[rid] += 1
                else:
                    raise Unsupported('Unsupported plan')
            prefill += plan['mode'] == 'extend'
            decode += plan['mode'] == 'decode'
    if ends != lengths or counts != [128] * 128:
        raise Unsupported('Incomplete scheduler replay')
    return dict(prefill_batches=prefill, decode_batches=decode, input_tokens=sum(lengths))


def forcing_audit(trace, lengths):
    """A synthetic negative control. This is not native numerical quality evidence."""
    outputs = [[] for _ in lengths]
    middle = [0] * len(lengths)
    for plans in trace['replicas']:
        for plan in plans:
            for (rid, start, end), sampled, committed in zip(
                    plan['rows'], plan['sampled'], plan['committed'], strict=True):
                partial = plan['mode'] == 'extend' and end < lengths[rid]
                if (type(sampled) is not int or not 0 <= sampled < 256 or
                        committed != ([] if partial else [sampled])):
                    raise Unsupported('Malformed forced-sample commit')
                middle[rid] += int(partial)
                outputs[rid].extend(committed)
    if any(len(row) != 128 for row in outputs):
        raise Unsupported('Incomplete synthetic forcing trace')
    mismatches = []
    for rid, tokens in enumerate(outputs):
        mismatches.append(sum(token != 9 + (rid*17 + step*13) % 128
                              for step, token in enumerate(tokens)))
    first = min(((step, rid, token) for rid, row in enumerate(outputs) for step, token in enumerate(row)
                 if token != 9 + (rid*17 + step*13) % 128), default=None)
    witness = {}
    if first:
        step, rid, token = first
        witness = dict(first_force_step=step, first_force_rid=rid, first_force_token=token,
                       expected_force_token=9 + (rid*17 + step*13) % 128)
    return dict(**witness, middle_chunks=sum(middle), split_requests=sum(n > 0 for n in middle),
                synthetic_forcing_mismatches=sum(mismatches),
                split_mismatch_requests=sum(bool(n and m) for n, m in zip(middle, mismatches)),
                unsplit_mismatch_requests=sum(bool(not n and m) for n, m in zip(middle, mismatches)))


def replay(tree, prompts, cfg, options, image, *, device=False, trusted=False):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        folder.chmod(0o755)
        (folder / 'workload.json').write_bytes(prompts)
        if options.get('audit_forcing'):
            # Never expose the judge, native verdicts or calibrations to a candidate.
            source = ast.parse(Path(cfg['judge']).read_bytes())
            cls, = [n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'ForceAndRecord']
            (folder / 'processor.py').write_text(ast.unparse(cls))
        (folder / 'options.json').write_text(json.dumps(dict(options, device=device)))
        paths = [(tree / PYTHON, '/candidate'), (Path(cfg['model_config']), '/model/config.json'),
                 (folder, '/inputs'), (ROOT / 'gpu_unit/bs128_scheduler_replay.py', '/run.py'),
                 (ROOT / 'gpu_unit/check_bs128_prefill_forcing.py', '/check_bs128_prefill_forcing.py')]
        if device:
            observers = ('sglang_decode sglang_model_memory sglang_projection sglang_gdn_conv '
                         'sglang_gdn_state sglang_streams sglang_sampling sglang_linear_dispatch '
                         'sglang_fp8_attention fp8_store_dispatch decode_page_table dense_sampler sharded_sampler')
            if not trusted:
                paths += [(ROOT / 'pkg' / (name+'.py'), '/pkg/'+name+'.py') for name in observers.split()]
            paths += [(ROOT / 'gpu_unit/bs128_device.py', '/bs128_device.py'),
                      (ROOT / 'gpu_unit/bs128_fa3.py', '/bs128_fa3.py')]
        if trusted:
            if tree_digest(tree) != cfg['seed_sha256'] or tree.resolve() != Path(cfg['seed']).resolve():
                raise Unsupported('Only the trusted immutable seed can access calibration')
            if cfg.get('fa3_profile'):
                paths += [(Path(cfg['fa3_profile']), '/trusted/fa3.json'),
                          (ROOT / 'gpu_unit/decode_fa3.py', '/trusted/decode_fa3.py')]
            paths += [(ROOT / 'pkg', '/pkg'), (ROOT / 'gpu_unit/data', '/gpu_unit/data'),
                      (Path(cfg['collective_profile']), '/trusted/collectives.json')]
        cmd = ['docker', 'run', '--rm', '--pull=never', '--network=none', '--read-only',
               '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user=65534:65534',
               '--pids-limit=128', '--cpus=2', '--memory=6g', '--tmpfs=/tmp:rw,exec,size=512m',
               '-e', 'PYTHONPATH=/candidate:/pkg', '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'HOME=/tmp',
               '-e', 'HF_HUB_OFFLINE=1', '-e', 'OMP_NUM_THREADS=1', '-e', 'PYTHONDONTWRITEBYTECODE=1']
        if trusted:
            cmd += ['-e', 'BS128_IMAGE_ID='+image, '-e', 'BS128_SEED_SHA256='+cfg['seed_sha256'],
                    '-e', 'BS128_WORKLOAD_SHA256='+cfg.get('workload_sha256','')]
        for k, v in options['environment'].items():
            cmd += ['-e', f'{k}={v}']
        for path, dest in paths:
            cmd += ['-v', f'{path.resolve(strict=True)}:{dest}:ro']
        cmd += ['--entrypoint', '/opt/sglang/bin/python3', image, '/run.py']
        process = subprocess.run(cmd, stdout=subprocess.PIPE, check=True, text=True, timeout=300)
        return json.loads(process.stdout.splitlines()[-1])


def numeric_graph(trace, lengths):
    # Only project validated integral row coordinates into the trusted process.
    # Frontiers are ordered by the actual completion / first decode plans on
    # each replica. This is not a claim that both replicas arrive together.
    dp = len(trace['replicas'])
    attn_cp = trace.get('attn_cp_size', 1)
    dp_width = 16 // dp
    attn_tp = 16 // (dp * attn_cp)
    mesh = [[i % attn_tp, attn_tp, i // dp_width, dp] for i in range(16)]
    if trace['attention_mesh'] != mesh:
        raise Unsupported('Uncovered SRT attention placement')
    ends = [[], []]
    prefill, decode = [], []
    for replica, plans in enumerate(trace['replicas']):
        last, first = [], []
        for plan in plans:
            for rid, start, end in plan['rows']:
                if plan['mode'] == 'extend':
                    if rid < len(ends):
                        ends[rid].append(end)
                    if end == lengths[rid]:
                        last.append(rid)
                elif start == lengths[rid]:
                    first.append(rid)
        if sorted(last) != list(range(replica, 128, dp)) or sorted(first) != sorted(last):
            raise Unsupported('Incomplete first-prefix frontier')
        prefill.append(last)
        decode.append(first)
    return dict(ends=ends, mesh=mesh, prefill=prefill, decode=decode)


def numeric_audit(cfg, data, image, graphs):
    seed = Path(cfg['seed'])
    if tree_digest(seed) != cfg['seed_sha256']:
        raise Unsupported('Expected immutable numerical reference')
    with TemporaryDirectory() as tmp:
        graph = Path(tmp) / 'graphs.json'
        graph.write_text(json.dumps(graphs))
        graph.chmod(0o644)
        paths = [(seed, '/seed'), (ROOT / 'pkg', '/work/pkg'), (ROOT / 'eval', '/work/eval'),
                 (Path(cfg['judge']), '/judge.py'), (Path(cfg['model_config']), '/model/config.json'),
                 (graph, '/graphs.json')]
        for name in ('bs128_numeric.py', 'bs128_primitives.py'):
            paths.append((ROOT / 'gpu_unit' / name, '/work/'+name))
        cmd = ['docker', 'run', '--rm', '-i', '--pull=never', '--network=none', '--read-only',
               '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user=65534:65534',
               '--pids-limit=128', '--cpus=2', '--memory=6g', '--tmpfs=/tmp:rw,exec,size=512m',
               '-e', f'PYTHONPATH=/seed/{PYTHON}:/work/pkg:/work/eval', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
               '-e', 'HOME=/tmp', '-e', 'HF_HUB_OFFLINE=1', '-e', 'OMP_NUM_THREADS=1',
               '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'BS128_IMAGE_ID='+image,
               '-e', 'BS128_SEED_SHA256='+cfg['seed_sha256']]
        capture = cfg.get('numeric_profiles', {}).get(sha256(data).hexdigest())
        def pin():
            with Path(capture['path']).open('rb') as stream:
                from hashlib import file_digest
                if file_digest(stream, 'sha256').hexdigest() != capture['sha256']:
                    raise Unsupported('Primitive tape differs from operator pin')
        if capture is not None:
            pin()
            paths.append((Path(capture['path']), '/tape.pt'))
        for path, dest in paths:
            cmd += ['-v', f'{path.resolve(strict=True)}:{dest}:ro']
        cmd += ['--entrypoint', '/opt/sglang/bin/python3', image, '/work/bs128_numeric.py']
        if capture is not None:
            cmd += ['--tape', '/tape.pt']
        output = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, check=True, timeout=300).stdout
        if capture is not None:
            pin()
        if tree_digest(seed) != cfg['seed_sha256']:
            raise Unsupported('Numerical reference changed')
        result = json.loads(output.splitlines()[-1])
        result.update(graphs=graphs, tape_sha256=capture['sha256'] if capture is not None else None)
        return result


def calibration_identity(cfg):
    # Keep raw tables private. Commit both the calibration and the graph-generating
    # software so a later replay cannot silently use a different physical reference.
    paths = [Path(cfg['host_profile']), Path(cfg['collective_profile']),
             ROOT / 'eval/bs128_evidence.py', ROOT / 'gpu_unit/bs128_device.py',
             ROOT / 'gpu_unit/bs128_scheduler_replay.py', ROOT / 'gpu_unit/check_bs128_prefill_forcing.py',
             ROOT / 'eval/bs128_timing.py', ROOT / 'eval/bs128_cpu_worker.py',
             *sorted((ROOT / 'pkg').glob('*.py')), *sorted((ROOT / 'gpu_unit/data').glob('decode*.json'))]
    xnode = ROOT / 'gpu_unit/data/gpu_unit_xnode.json'
    if xnode.is_file():
        paths.append(xnode)
    if not cfg.get('fa3_profile'):
        raise ValueError('Exact workload-specific FP8 FA3 grid is required')
    paths += [Path(cfg['fa3_profile']), ROOT / 'gpu_unit/bs128_fa3.py', ROOT / 'gpu_unit/decode_fa3.py']
    return sha256(b''.join(sha256(p.read_bytes()).digest() for p in paths)).hexdigest()


def compare_prefill(folder, trace, dp):
    """Audit layout assumptions against the first completed span list per input.

    Arrival order, cache state and replica routing can differ in the real server.
    Report differences rather than declaring the candidate incorrect.
    """
    cpu = {}
    for replica, plans in enumerate(trace['replicas']):
        for plan in plans:
            if plan['mode'] == 'extend':
                for rid, start, end in plan['rows']:
                    cpu.setdefault(rid, (replica, []))[1].append([start, end])
    matched = set()
    boundaries = set()
    placement = set()
    for replica in range(dp):
        spans_file = folder / f'prefill-spans-node{replica}.jsonl'
        for line in spans_file.read_text().splitlines():
            rid, spans = json.loads(line)
            if (rid not in cpu or not spans or spans[-1][1] != cpu[rid][1][-1][1]
                    or any(not 0 <= a < b <= spans[-1][1] for a, b in spans)):
                raise Unsupported('Malformed native prefill trace')
            matched.add(rid)
            if cpu[rid][0] != replica:
                placement.add(rid)
            if cpu[rid][1] != spans:
                boundaries.add(rid)
    if len(matched) != 128:
        raise Unsupported('Missing native evidence for one or more distinct CPU prompts')
    return dict(native_prompt_matches=len(matched), changed_replica_requests=len(placement),
                changed_prefill_requests=len(boundaries))


def measured(folder, expected, profile, trace=None):
    # This directory must be supplied by the trusted operator, never by the
    # submission. Do not select a prior verdict by flags, layout or source.
    folder = Path(folder)
    for rank in (0, 1):
        actual = json.loads((folder / f'completed-r{rank}.json').read_text())
        if actual != expected:
            raise Unsupported('Native source, workload or execution inputs differ')
    if trace is not None:
        profile.update(compare_prefill(folder, trace, expected['dp']))
    topology = json.loads((folder / 'native_topologies.json').read_text())
    if topology.get('phase2_cand') != expected['native_layout']:
        raise Unsupported('Missing verified candidate topology')
    sources = json.loads((folder / 'native_sources.json').read_text())
    if (sources['model_sha256'] != expected['model_sha256'] or len(sources['phases']) < 2 or
            sources['phases']['phase2_cand']['scheduler'] != expected['scheduler_sha256']):
        raise Unsupported('Wrong model or scheduler loaded in native verification')
    raw = (folder / 'result_397b_ep16_bs128.json').read_bytes()
    report = json.loads(raw)
    verdict = adjudicate(report)
    recorded = json.loads((folder / 'native_verdict.json').read_text())
    if recorded != dict(**verdict, tree_sha256=expected['tree_sha256'], report_sha256=sha256(raw).hexdigest()):
        raise Unsupported('Native report changed after adjudication')
    profile = dict(profile, schedule_proxy=0, native_quality_measured=1, timing_windows=3,
                   forced_tokens=16384, ttft_ratio=report['candidate']['ttft_ratio'])
    return dict(**verdict, profile=profile, tree_sha256=expected['tree_sha256'],
                workload_sha256=expected['workload_sha256'])


def check(tree, data, cfg, *, trace_path=None, native_run=None):
    if sha256(data).hexdigest() not in cfg['workloads']:
        raise Unsupported('Unregistered workload')
    if isinstance(cfg.get('fa3_profile'), dict):
        cfg = dict(cfg, fa3_profile=cfg['fa3_profile'].get(sha256(data).hexdigest()))
    prompts = materialize_prompts(data)
    lengths = workload(prompts)
    image = native_image(cfg.get('image'))
    expected = identity(tree, data, cfg['judge'], cfg['model_config'], image, prompts)
    if native_run is not None:
        return measured(native_run, expected, dict(input_tokens=sum(lengths)))
    options = launch(tree)
    seed = Path(cfg['seed']) if cfg.get('seed') else None
    objective = cfg.get('schedule_objective') is True or cfg.get('measured_objective') is True
    numeric = cfg.get('numeric_audit') is True
    observe_device = objective and seed is not None
    strict = objective and (cfg.get('measured_objective') or 'timing_profiles' in cfg
                            or options['dp'] != 1 or options.get('ep', 16) != 16
                            or options.get('attn_cp', 1) != 1)
    pricing = observe_device
    calibration = gap = failure = quality_gap = None
    # Missing cost data must not block reference/candidate equivalence checks.
    if observe_device or numeric or (native_run is None and cfg.get('audit_forcing') is True):
        options['audit_forcing'] = True
    trace = replay(tree, prompts, cfg, options, image, device=observe_device)
    if isinstance(trace, dict) and 'invalid_candidate' in trace:
        raise IllegalRevision(trace['invalid_candidate'])
    if identity(tree, data, cfg['judge'], cfg['model_config'], image, prompts) != expected:
        raise Unsupported('Inputs changed during replay')
    if trace['prompts_sha256'] != expected['prompts_sha256']:
        raise Unsupported('Prompt identity mismatch')
    profile = validate_trace(trace, lengths, options['dp'], expected['scheduler_sha256'], ep=options.get('ep', 16))
    for plans, calls, effects in zip(trace['replicas'], trace['events'], trace['effects'], strict=True):
        check_order(plans, calls, effects)
    if options.get('audit_forcing'):
        profile.update(forcing_audit(trace, lengths))
    evidence = observed = None
    if observe_device or numeric:
        try:
            if seed is None or tree_digest(seed) != cfg['seed_sha256']:
                raise Unsupported('Missing fixed source')
            ref_opts = dict(launch(seed), audit_forcing=True)
            if observe_device:
                dp_width = 16 // options['dp']
                attn_tp = 16 // (options['dp'] * options.get('attn_cp', 1))
                expected_mesh = [[i % attn_tp, attn_tp, i // dp_width, options['dp']] for i in range(16)]
                if list(map(list, trace['attention_mesh'])) != expected_mesh:
                    raise Unsupported('Uncovered SRT attention placement')
                canonical_mesh = [[i % dp_width, dp_width, i // dp_width, options['dp']] for i in range(16)]
                orders = decode_orders(
                    dict(trace, topology=[2, 16, 16, options['dp']], attention_mesh=canonical_mesh),
                    lengths,
                )
                if strict:
                    # Only normalized switches and validated discrete descriptors cross to
                    # the immutable implementation. Never candidate callables or floats.
                    ref_opts = dict(options, orders=orders)
                    cand_dev = trace.get('device', {})
                    if 'collective_plan' in cand_dev:
                        plan = cand_dev['collective_plan']
                        validate_collective_plan(plan)
                        ps_rel = PYTHON / 'sglang/srt/distributed/parallel_state.py'
                        dc_rel = PYTHON / 'sglang/srt/distributed/device_communicators'
                        dist_changed = (
                            (seed / ps_rel).is_file() and (tree / ps_rel).is_file()
                            and (seed / ps_rel).read_bytes() != (tree / ps_rel).read_bytes()
                        ) or (
                            (tree / dc_rel).is_dir() and (
                                not (seed / dc_rel).is_dir()
                                or tree_digest(tree / dc_rel) != tree_digest(seed / dc_rel)
                            )
                        )
                        if not dist_changed and not is_flat_all_reduce_plan(plan):
                            raise Unsupported('Unexpected collective plan without distributed source change')
                        ref_opts['collective_plan'] = plan
                    if 'shared_clone' in cand_dev:
                        if type(cand_dev['shared_clone']) is not bool:
                            raise Unsupported('Invalid shared_clone flag')
                        q2_rel = PYTHON / 'sglang/srt/models/qwen2_moe.py'
                        q2_changed = (
                            (seed / q2_rel).is_file() and (tree / q2_rel).is_file()
                            and (seed / q2_rel).read_bytes() != (tree / q2_rel).read_bytes()
                        )
                        if not cand_dev['shared_clone'] and not q2_changed:
                            raise Unsupported('Unexpected clone skip without qwen2_moe source change')
                        ref_opts['shared_clone'] = cand_dev['shared_clone']
                    if 'dual_stream_swap' in cand_dev:
                        if cand_dev['dual_stream_swap'] not in (False, True, 'shared_first'):
                            raise Unsupported('Invalid dual_stream_swap flag')
                        q2_rel = PYTHON / 'sglang/srt/models/qwen2_moe.py'
                        q2_changed = (
                            (seed / q2_rel).is_file() and (tree / q2_rel).is_file()
                            and (seed / q2_rel).read_bytes() != (tree / q2_rel).read_bytes()
                        )
                        if cand_dev['dual_stream_swap'] and not q2_changed:
                            raise Unsupported('Unexpected dual-stream swap without qwen2_moe source change')
                        ref_opts['dual_stream_swap'] = cand_dev['dual_stream_swap']
                    if 'gdn_fused_in_proj' in cand_dev:
                        if type(cand_dev['gdn_fused_in_proj']) is not bool:
                            raise Unsupported('Invalid gdn_fused_in_proj flag')
                        q35_rel = PYTHON / 'sglang/srt/models/qwen3_5.py'
                        q35_changed = (
                            (seed / q35_rel).is_file() and (tree / q35_rel).is_file()
                            and (seed / q35_rel).read_bytes() != (tree / q35_rel).read_bytes()
                        )
                        if cand_dev['gdn_fused_in_proj'] and not q35_changed:
                            raise Unsupported('Unexpected GDN fused in_proj without qwen3_5 source change')
                        ref_opts['gdn_fused_in_proj'] = cand_dev['gdn_fused_in_proj']
                    if cfg.get('measured_objective') is True:
                        try:
                            failure, metrics = consume(cfg, expected, trace)
                            profile.update(metrics)
                        except (KeyError, TypeError, ValueError, OSError) as exc:
                            quality_gap = f'Missing frozen GPU numeric/TTFT evidence: {exc}'
                    else:
                        profile.update(schedule_proxy=1, native_quality_measured=0)
                try:
                    if strict:
                        cfg = resolve_timing(cfg, expected, options, orders)
                    else:
                        cfg = dict(cfg, workload_sha256=expected['workload_sha256'])
                    calibration = calibration_identity(cfg)
                except (KeyError, TypeError, OSError, ValueError) as exc:
                    gap = f'Unmeasured timing inputs: {exc}'
                    pricing = False
            try:
                reference = replay(seed, prompts, cfg, ref_opts, image, device=observe_device, trusted=pricing)
            except subprocess.CalledProcessError:
                if not pricing:
                    raise
                # A stale cost grid should not prevent observation. Retry the
                # immutable reference without any cost mounts, never price it.
                pricing = False
                gap = 'Trusted calibrated replay unavailable; queue matching timing producer'
                reference = replay(seed, prompts, cfg, ref_opts, image, device=True)
            if (tree_digest(seed) != cfg['seed_sha256'] or tree_digest(tree) != expected['tree_sha256'] or
                    reference['prompts_sha256'] != expected['prompts_sha256']):
                raise Unsupported('Source or workload changed')
            from bs128_frozen import SCHEDULER
            validate_trace(reference, lengths, ref_opts['dp'], sha256((seed / SCHEDULER).read_bytes()).hexdigest(),
                           ep=ref_opts.get('ep', 16))
            forcing_audit(reference, lengths)
            for plans, calls, effects in zip(reference['replicas'], reference['events'], reference['effects'], strict=True):
                check_order(plans, calls, effects)
            graphs = [numeric_graph(record, lengths) for record in (reference, trace)]
            observed = equivalence(trace, reference)
            if numeric:
                evidence = numeric_audit(cfg, data, image, graphs)
                profile['measured_prefix_transitions'] = len(evidence.get('inputs', []))
            if pricing:
                check_coverage(
                    tree, seed, cfg['seed_sha256'], trace['executed'], reference['executed'],
                    matched={
                        k: ref_opts[k]
                        for k in ('dp', 'dp_lm_head', 'ep', 'attn_cp', 'mm_enable_dp_encoder', 'interval', 'chunk', 'environment')
                        if k in ref_opts
                    } if strict else None,
                )
                if strict:
                    host = json.loads(Path(cfg['host_profile']).read_bytes())
                    profile.update(price_layout(trace, reference, lengths, host, options))
                    resolve_timing(cfg, expected, options, orders)
                else:
                    # Historical schedule-only library diagnostic, not a CLI verdict.
                    profile.update(price(trace, reference, lengths, cfg), schedule_proxy=1, native_quality_measured=0)
                if calibration_identity(cfg) != calibration:
                    raise Unsupported('Calibration changed during replay')
        except IllegalRevision:
            raise
        except (Unsupported, ValueError, KeyError, TypeError, SyntaxError, IndexError, OSError, subprocess.SubprocessError) as exc:
            gap = str(exc)
    if quality_gap:
        gap = '; '.join(filter(None, (gap,quality_gap)))
    if trace_path is not None:
        with trace_path.open('x') as stream:
            json.dump(dict(identity=expected, profile=profile, decisions=trace, numerical_witness=evidence,
                           observed_equivalence=observed,
                           coverage_gap=gap or (None if pricing or native_run else 'Unpriced layout or schedule'),
                           calibration_sha256=calibration, seed_sha256=cfg.get('seed_sha256'),
                           replay_output_tokens=128, kl=profile.get('kl_mean_ratio'), ttft=profile.get('ttft_ratio'),
                           output_valid=(failure != 'incorrect_output' if profile.get('native_quality_measured') else None),
                           elapsed_ms=None), stream, allow_nan=False)
    if gap is not None or not pricing:
        raise Unsupported(gap or 'CPU decisions observed; no calibrated schedule coverage')
    return dict(valid=failure is None, failure=failure,
                elapsed_ms=profile['covered_steady_step_us']/1000 if failure is None else None,
                profile=profile, tree_sha256=expected['tree_sha256'], workload_sha256=expected['workload_sha256'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=['bs128'], required=True)
    p.add_argument('--tree', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--trace', type=Path)
    p.add_argument('--native-run', type=Path, help='Explicit paired native verification, NOT CPU-only scoring')
    a = p.parse_args()
    data = sys.stdin.buffer.read()
    try:
        cfg = json.loads(Path(os.environ['BS128_WORKER_CONFIG']).read_text())
        result = check(a.tree, data, cfg, trace_path=a.trace or a.output.with_suffix('.trace.json'), native_run=a.native_run)
    except IllegalRevision as exc:
        print(f'BS128_INVALID: {exc}', file=sys.stderr)
        result = dict(valid=False, failure='invalid_candidate', elapsed_ms=None, profile={},
                      tree_sha256=tree_digest(a.tree), workload_sha256=sha256(data).hexdigest())
    except (Unsupported, ValueError, KeyError, TypeError, IndexError, OSError, subprocess.SubprocessError) as exc:
        print(f'BS128_UNCOVERED: {exc}', file=sys.stderr)
        result = dict(valid=False, failure='unsupported', elapsed_ms=None, profile={},
                      tree_sha256=tree_digest(a.tree), workload_sha256=sha256(data).hexdigest())
    with a.output.open('x') as stream:
        json.dump(result, stream, allow_nan=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
