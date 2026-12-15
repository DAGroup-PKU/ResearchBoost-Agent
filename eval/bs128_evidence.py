"""Operator-only commissioning of BS128 primitive timings and frozen judge evidence."""
import argparse
from hashlib import sha256, file_digest
import json
from pathlib import Path
import re
import sys

GPU = Path(__file__).resolve().parents[1] / 'gpu_unit'
sys.path.insert(0, str(GPU))
from verify_bs128_native import check_source, quality_failure
from bs128_frozen import IMAGE_ID, PYTHON


def digest(value):
    return sha256(json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def pin(path):
    path = Path(path).resolve(strict=True)
    with path.open('rb') as stream:
        return dict(path=str(path), sha256=file_digest(stream, 'sha256').hexdigest())


def read(ref):
    data = Path(ref['path']).read_bytes()
    if sha256(data).hexdigest() != ref['sha256']:
        raise ValueError('Operator evidence pin mismatch')
    return json.loads(data)


def primitive_root(device):
    # These are the original independently measured primitive tables, not
    # whole-job results. Freeze all files consulted by the lookup adapter.
    paths = sorted((GPU/'data').glob('decode*.json'))
    for name in ('projection','sampling','moe','gdn'):
        if json.loads((GPU/'data'/f'decode_{name}_sm90.json').read_bytes())['device'] != device:
            raise ValueError('Primitive measurement device differs')
    return digest([(p.name,pin(p)['sha256']) for p in paths])


def validate_timing(entry, grid, seed):
    # Legacy files have no build ID. Require an independent origin receipt;
    # never infer a historic image ID from the runtime of the current job.
    h,n,g,o = map(read,(entry['host'],entry['network'],grid,entry['origin']))
    dp = h['dp']
    if (dp not in (1, 2, 4) or h['interval'] not in (1, 16) or len(h['ranks']) != 16 or
            n['dp'] != dp or len(n['ranks']) != 16 or g['layout']['dp'] != dp or
            g['image'] != IMAGE_ID or g['seed_sha256'] != seed or n['device'] != g['device'] or
            any(not n[k] for k in ('torch','nccl')) or not o['source'] or
            o['host_sha256'] != entry['host']['sha256'] or o['network_sha256'] != entry['network']['sha256'] or
            o['geometry'] != [2,8,16,dp,128,h['interval']] or type(o['inside_graph']) is not bool or
            ('inside_graph' in n and o['inside_graph'] is not n['inside_graph'])):
        raise ValueError('Timing origin, runtime or topology mismatch')
    orders = g.get('orders', [list(range(128))])
    return f"{dp}:{h['interval']}", digest([g['prompts_sha256'],orders])


def resolve_timing(cfg, expected, options, orders):
    key = f"{options['dp']}:{options['interval']}"
    split = digest([expected['prompts_sha256'],orders])
    entry = cfg['timing_profiles'][key]
    grid = cfg['grids'][split]
    if (validate_timing(entry,grid,cfg['seed_sha256']) != (key,split) or
            cfg['primitive_sha256'] != primitive_root(read(grid)['device'])):
        raise ValueError('Timing inputs differ from actual split')
    return dict(cfg, host_profile=entry['host']['path'], collective_profile=entry['network']['path'],
                fa3_profile=grid['path'], workload_sha256=expected['workload_sha256'])


def binding(identity, trace, model_root):
    device = trace['device']
    ep = identity.get('native_layout', {}).get('ep_size', 16)
    if (not re.fullmatch('[0-9a-f]{64}', model_root) or identity['image'] != IMAGE_ID or
            trace['prompts_sha256'] != identity['prompts_sha256'] or
            trace['scheduler_sha256'] != identity['scheduler_sha256'] or
            trace['topology'] != [2,16,ep,identity['dp']] or len(device['ranks']) != 16 or
            len(device['requests']) != 128 or not all(re.fullmatch('[0-9a-f]{64}', h)
            for h in device['ranks']+device['requests'])):
        raise ValueError('Missing frozen model, workload or device execution identity')
    decisions = {k: trace[k] for k in ('topology','attention_mesh','replicas','effects','events','device')}
    tools = [GPU / name for name in ('run_bs128_native.sh','verify_bs128_native.py','bs128_native_observer.py',
                                    'bs128_scheduler_replay.py','bs128_device.py','check_bs128_prefill_forcing.py')]
    return dict(schema=1, identity=identity, checkpoint_sha256=model_root,
                decisions_sha256=digest(decisions), tools_sha256=digest([pin(p)['sha256'] for p in tools]))


def checkpoint(path):
    """Content identity, not a config hash or a sentinel. Only read on the GPU hosts."""
    files = {p.relative_to(path).as_posix():pin(p)['sha256'] for p in sorted(path.rglob('*'))
             if p.is_file() and p.name != 'VERIFIED'}
    if 'config.json' not in files or not any(k.endswith('.safetensors') for k in files):
        raise ValueError('Incomplete model checkpoint')
    return digest(files)


def pack(folder, record, tree, root):
    from bs128_cpu_worker import measured, tree_digest
    ident, trace = record['identity'], record['decisions']
    expected = binding(ident, trace, root)
    if tree_digest(tree) != ident['tree_sha256']:
        raise ValueError('Changed submission')
    for node in (0,1):
        if json.loads((folder/f'binding-r{node}.json').read_bytes()) != expected:
            raise ValueError('Frozen run did not use these model and execution inputs')
    # Reuse complete paired-judge checks, but never export its time or verdict.
    measured(folder, ident, {}, trace)
    phases = json.loads((folder/'native_sources.json').read_bytes())['phases']
    topology = json.loads((folder/'native_topologies.json').read_bytes())
    if set(phases) != {'phase1_ref','phase2_cand','phase3_gate3'} or set(topology) != set(phases):
        raise ValueError('Missing paired stock phases')
    observed = []
    for phase, sources in phases.items():
        candidate = phase == 'phase2_cand'
        expected_layout = ident['native_layout'] if candidate else dict(tp_size=16,ep_size=16,nnodes=2,attn_dp_size=1)
        if topology[phase] != expected_layout:
            raise ValueError('Incorrect native topology')
        for rank in range(16):
            row = json.loads((folder/f'source-{phase}-{rank}.json').read_bytes())
            check_source(row, phase, rank, ident['model_sha256'], sources)
            if phase != 'phase2_cand':
                continue
            srt = tree / PYTHON / 'sglang/srt'
            if (row['mesh'] != trace['attention_mesh'][rank] or
                    row['runner_sha256'] != pin(srt/'model_executor/model_runner.py')['sha256'] or
                    sources['implementation'] != pin(srt/'models/qwen3_5.py')['sha256']):
                raise ValueError('Native and replayed rank executable or mesh mismatch')
            calls = [json.loads(line) for line in (folder/f'bs128-forward-{rank}.jsonl').read_bytes().splitlines()]
            if (not any(c[0]=='extend' and c[1] > 0 for c in calls) or
                    not any(c[0]=='decode' and c[1] > 0 for c in calls) or
                    any(len(c)!=7 or type(c[6]) is not bool or not c[5] for c in calls)):
                raise ValueError('Missing actual native forward decisions')
            observed.append(digest([row,calls]))
    raw = (folder/'result_397b_ep16_bs128.json').read_bytes()
    c = json.loads(raw)['candidate']
    metrics = {k:c[k] for k in ('status','forcing','samples_gate3','ttft_ratio')}
    quality_failure(metrics)
    return dict(binding=expected, native_ranks=observed, report_sha256=sha256(raw).hexdigest(), metrics=metrics)


def consume(cfg, identity, trace):
    bound = binding(identity, trace, cfg['checkpoint_sha256'])
    capture = read(cfg['quality_profiles'][digest(bound)])
    if (bound != capture['binding'] or len(capture['native_ranks']) != 16 or
            not all(re.fullmatch('[0-9a-f]{64}',h) for h in capture['native_ranks']+[capture['report_sha256']])):
        raise ValueError('Unmatched frozen execution evidence')
    m = capture['metrics']
    failure = quality_failure(m)
    f = m['forcing']
    return failure, dict(native_quality_measured=1, forced_tokens=f['kl']['positions'],
                         matched_requests=f['meta']['matched_count'], kl_mean_ratio=f['kl_mean_ratio'],
                         kl_p99_ratio=f['kl_p99_ratio'], ttft_ratio=m['ttft_ratio'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('checkpoint'); m.add_argument('model',type=Path)
    b = sub.add_parser('bind'); b.add_argument('trace',type=Path); b.add_argument('model',type=Path)
    t = sub.add_parser('timing')
    for arg in ('host','network','grid','origin'):
        t.add_argument(arg,type=Path)
    q = sub.add_parser('quality')
    for arg in ('trace','tree','folder','capture'):
        q.add_argument(arg,type=Path)
    for cmd in (t,q):
        cmd.add_argument('--config',type=Path,required=True,help='Print updated private configuration to stdout')
    a = p.parse_args()
    if a.cmd == 'checkpoint':
        print(checkpoint(a.model)); return
    if a.cmd in ('bind','quality'):
        record = json.loads(a.trace.read_bytes())
    if a.cmd == 'bind':
        print(json.dumps(binding(record['identity'],record['decisions'],checkpoint(a.model)),sort_keys=True)); return
    cfg = json.loads(a.config.read_bytes())
    if a.cmd == 'timing':
        entry = dict(host=pin(a.host),network=pin(a.network),origin=pin(a.origin))
        grid = pin(a.grid)
        key,split = validate_timing(entry,grid,cfg['seed_sha256'])
        root = primitive_root(read(grid)['device'])
        if cfg.setdefault('primitive_sha256',root) != root:
            raise ValueError('Primitive pins changed between registrations')
        if cfg.setdefault('collectives_inside_graph',read(entry['origin'])['inside_graph']) != read(entry['origin'])['inside_graph']:
            raise ValueError('Use one collective measurement protocol across layouts')
        cfg.setdefault('timing_profiles',{})[key] = entry
        cfg.setdefault('grids',{})[split] = grid
    else:
        capture = pack(a.folder,record,a.tree,cfg['checkpoint_sha256'])
        with a.capture.open('x') as stream:
            json.dump(capture,stream,allow_nan=False)
        cfg.setdefault('quality_profiles',{})[digest(capture['binding'])] = pin(a.capture)
    cfg.update(measured_objective=True,schedule_objective=True)
    print(json.dumps(cfg,allow_nan=False))


if __name__ == '__main__':
    main()
