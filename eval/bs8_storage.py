"""Trusted row provenance and memory replay for the native BS8 placement sandbox."""
import ast
from collections import Counter
import json
from math import prod
import os
from pathlib import Path
import subprocess
import sys

from bs8_framework import check_boundary, Unsupported, Illegal, Incorrect, LOADER, MODEL, ROUTER, PACKAGE
from bs8_switches import read as read_switches

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'pkg'))
from bs8_device import port_rows
UP, DOWN, GATE = (2048, 4096), (4096, 1024), (4096,)

POOL_SIZING_FLAGS = frozenset({
    '--max-running-requests',
    '--max-total-tokens',
    '--mem-fraction-static',
    '--max-mamba-cache-size',
    '--mamba-full-memory-ratio',
    '--cuda-graph-max-bs',
})
KV_POOL_RUNTIME = PACKAGE / 'srt/model_executor/model_runner_components/kv_pool_runtime.py'
RUNNER = PACKAGE / 'srt/model_executor/model_runner.py'


def require(ok, reason):
    if not ok:
        raise Unsupported(reason)


def check_switches(seed, tree):
    seed_path, tree_path = seed / 'switches.json', tree / 'switches.json'
    seed_env_raw = json.loads(seed_path.read_text())['environment']
    orig_env, orig_args = read_switches(seed_path, seed_env_raw)
    try:
        updated_env, updated_args = read_switches(tree_path, seed_env_raw)
    except (ValueError, RecursionError) as exc:
        raise Unsupported('Unmeasured launch/scheduling effects') from exc
    if updated_env != orig_env:
        raise Unsupported('Unmeasured launch/scheduling effects')
    changed_keys = {
        k for k in set(orig_args) | set(updated_args)
        if orig_args.get(k) != updated_args.get(k)
    }
    if not changed_keys or not changed_keys.issubset(POOL_SIZING_FLAGS):
        raise Unsupported('Unmeasured launch/scheduling effects')
    if '--max-running-requests' in updated_args and updated_args['--max-running-requests'] < 8:
        raise Unsupported('Unmeasured launch/scheduling effects')
    if '--cuda-graph-max-bs' in updated_args and updated_args['--cuda-graph-max-bs'] < 8:
        raise Unsupported('Unmeasured launch/scheduling effects')
    if '--max-total-tokens' in updated_args and updated_args['--max-total-tokens'] < 65536:
        raise Unsupported('Unmeasured launch/scheduling effects')
    if '--max-mamba-cache-size' in updated_args and updated_args['--max-mamba-cache-size'] < 32:
        raise Unsupported('Unmeasured launch/scheduling effects')
    if '--mem-fraction-static' in updated_args:
        val = updated_args['--mem-fraction-static']
        if not (0 < val <= 0.95):
            raise Unsupported('Unmeasured launch/scheduling effects')
    return updated_args


def check_kv_pool_runtime(seed, tree):
    orig_path, cand_path = seed / KV_POOL_RUNTIME, tree / KV_POOL_RUNTIME
    require(orig_path.is_file() and cand_path.is_file(),
            'Edited kv_pool_runtime.py outside compute_post_capture_kv_resize')
    original = orig_path.read_text()
    submitted = cand_path.read_text()
    orig_tree = ast.parse(original)
    fn_idx = None
    for idx, node in enumerate(orig_tree.body):
        if isinstance(node, ast.FunctionDef) and node.name == 'compute_post_capture_kv_resize':
            fn_idx = idx
            break
    require(fn_idx is not None, 'Cannot locate compute_post_capture_kv_resize')
    orig_fn = orig_tree.body[fn_idx]
    lines = original.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    fn_first_line = orig_fn.decorator_list[0].lineno if orig_fn.decorator_list else orig_fn.lineno
    prefix = original[:offsets[fn_first_line - 1]]
    if fn_idx + 1 < len(orig_tree.body):
        nxt = orig_tree.body[fn_idx + 1]
        nxt_line = nxt.decorator_list[0].lineno if getattr(nxt, 'decorator_list', None) else nxt.lineno
        tail = original[offsets[nxt_line - 1]:]
    else:
        tail = ''
    require(submitted.startswith(prefix) and (not tail or submitted.endswith(tail)),
            'Edited kv_pool_runtime.py outside compute_post_capture_kv_resize')
    middle = submitted[len(prefix): len(submitted) - len(tail)]
    try:
        middle_tree = ast.parse(middle)
    except SyntaxError as exc:
        raise Unsupported('Invalid kv_pool_runtime.py syntax') from exc
    orig_ret = ast.dump(orig_fn.returns) if orig_fn.returns is not None else None
    require(len(middle_tree.body) == 1
            and isinstance(middle_tree.body[0], ast.FunctionDef)
            and middle_tree.body[0].name == 'compute_post_capture_kv_resize'
            and [ast.dump(d) for d in middle_tree.body[0].decorator_list]
                == [ast.dump(d) for d in orig_fn.decorator_list]
            and ast.dump(middle_tree.body[0].args) == ast.dump(orig_fn.args)
            and (ast.dump(middle_tree.body[0].returns) if middle_tree.body[0].returns is not None else None)
                == orig_ret,
            'Edited kv_pool_runtime.py outside compute_post_capture_kv_resize')


def placement(seed, tree):
    changes = check_boundary(seed, tree)
    pool_server_args = None
    if Path('switches.json') in changes:
        pool_server_args = check_switches(seed, tree)
    if any(not (tree/path).is_file() or (tree/path).stat().st_size > 2**20 for path in changes):
        raise Unsupported('No bounded source witness')
    extras = dict()
    runner_pair = None
    for rel in changes:
        if rel in (LOADER, MODEL, ROUTER, Path('switches.json')):
            continue
        if rel == KV_POOL_RUNTIME:
            check_kv_pool_runtime(seed, tree)
            continue
        if rel == RUNNER:
            runner_pair = [(s / RUNNER).read_text() for s in (seed, tree)]
            continue
        if rel.suffix != '.py' or not rel.is_relative_to(PACKAGE.parent):
            raise Unsupported('No executable witness for this launcher, config or host build')
        name = '.'.join(rel.relative_to(PACKAGE.parent).with_suffix('').parts)
        extras[name] = [(seed/rel).read_text() if (seed/rel).exists() else None, (tree/rel).read_text()]
    source = [[(s / rel).read_text() for s in (seed, tree)] for rel in (LOADER, MODEL, ROUTER)]
    source.append(extras)
    source.append(json.loads((seed/'switches.json').read_text())['environment'])
    gate_norms = None
    norms_env = os.environ.get('BS8_GATE_NORMS')
    if norms_env and Path(norms_env).is_file():
        gate_norms = json.loads(Path(norms_env).read_text())
    if gate_norms is not None:
        source.append(pool_server_args)
        source.append(runner_pair)
        source.append(gate_norms)
    elif runner_pair is not None:
        source.append(pool_server_args)
        source.append(runner_pair)
    elif pool_server_args is not None:
        source.append(pool_server_args)
    proc = subprocess.run([sys.executable, '-I', '-S', '-B', str(ROOT/'gpu_unit/bs8_placement.py')],
                          input=json.dumps(source).encode(), env={}, cwd=ROOT, close_fds=True,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30)
    require(proc.returncode == 0, 'placement sandbox failed')
    output = json.loads(proc.stdout)
    if output.get('wrong_result'):
        raise Incorrect(output['error'])
    if 'events' not in output:
        torch_image = os.environ.get('BS8_PLACEMENT_IMAGE')
        gate_weights = os.environ.get('BS8_GATE_WEIGHTS')
        if torch_image and gate_weights and Path(gate_weights).is_file():
            torch_payload = source[:7] if len(source) >= 7 else source
            cmd = [
                'docker', 'run', '--rm', '-i', '--pull=never', '--network=none', '--read-only',
                '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user=65534:65534',
                '--cpus=8', '--memory=16g', '--pids-limit=256',
                '--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=1g',
                '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'HOME=/tmp', '-e', 'HF_HUB_OFFLINE=1',
                '-e', 'OMP_NUM_THREADS=8',
                '-v', f'{(ROOT / "gpu_unit").resolve(strict=True)}:/work/gpu_unit:ro',
                '-v', f'{(ROOT / "pkg").resolve(strict=True)}:/work/pkg:ro',
                '-v', f'{Path(gate_weights).resolve(strict=True)}:/weights/gate_and_ln.pt:ro',
                '--entrypoint', '/opt/sglang/bin/python3',
                torch_image, '/work/gpu_unit/bs8_placement_torch.py',
                '--weights', '/weights/gate_and_ln.pt',
            ]
            tproc = subprocess.run(
                cmd, input=json.dumps(torch_payload).encode(),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300,
            )
            if tproc.returncode == 0 and tproc.stdout:
                toutput = json.loads(tproc.stdout)
                if toutput.get('wrong_result'):
                    raise Incorrect(toutput['error'])
                if 'events' in toutput:
                    return replay_events(toutput['events'])
                output = toutput
    require('events' in output, output.get('error', 'missing device events'))
    return replay_events(output['events'])


class Device:
    def __init__(self, rank):
        self.rank = rank
        self.stores = {}
        self.events, self.layers, self.orders, self.backends = [], [], [], []
        self.live, self.traffic = {}, Counter()
        self.pre = None
        for layer in range(60):
            for name, shape in (('up', UP), ('down', DOWN), ('gate', GATE)):
                slots = range(512) if name == 'gate' else range(rank*64, (rank+1)*64)
                self.stores[name+str(layer)] = (shape, [(name, layer, i) for i in slots])

    def view(self, ref):
        key, offset, shape = ref
        trailing, rows = self.stores[key]
        require(type(offset) is int and 0 <= offset < offset+shape[0] <= len(rows)
                and trailing == tuple(shape[1:]), 'invalid storage view')
        return rows, slice(offset, offset+shape[0])

    def read(self, ref):
        rows, span = self.view(ref)
        require(None not in rows[span], 'uninitialized weights')
        return rows[span]

    def bind(self, gate, up, down, extra):
        layer = len(self.layers)
        require(self.pre is not None and layer < 60, 'invalid preparation order')
        order = self.read(gate)
        require(sorted(order) == [('gate', layer, i) for i in range(512)], 'invalid router rows')
        order = [i for _, _, i in order]
        self.orders.append(order)
        labels = order[64*self.rank:64*(self.rank+1)]
        n = 0
        if extra:
            n = len(self.read(extra[0]))
            require(1 <= n <= 32, 'invalid resident bank width')
            # Fixed CUDA address calculation in physical (not logical) space.
            labels += [order[j] for j in port_rows(self.rank, n)]
        for name, primary, replica in zip(('packed', 'down'), (up, down), extra or (None, None), strict=True):
            values = self.read(primary)
            if replica:
                values += self.read(replica)
            if values != [(name, layer, i) for i in labels]:
                raise Incorrect('placement disagrees with router or kernel partition')
        self.layers.append(labels)
        self.backends.append('grouped' if extra is None else 'ep8')

    def run(self, events):
        for op, *args in events:
            require(not self.layers or op == 'bind', 'operation after launch binding')
            if op == 'alloc':
                key, shape = args
                require(type(key) is int and key not in self.stores and len(shape) in (2, 3)
                        and all(type(x) is int and 1 <= x <= 4096 for x in shape), 'invalid allocation')
                size = 2*prod(shape)
                self.live[str(key)] = size
                self.stores[key] = (tuple(shape[1:]), [None]*shape[0])
                self.events.append(('malloc', key, size))
            elif op == 'free':
                key, = args
                del self.live[str(key)], self.stores[key]
                self.events.append(('free', key))
            elif op == 'indices':
                self.traffic['index_bytes'] += args[0]*8
            elif op == 'swiglu':
                target, = args
                old = self.read(target)
                require(len(old) == 64 and all(name == 'up' for name, _, _ in old), 'invalid W13 layout')
                rows, span = self.view(target)
                rows[span] = [('packed', layer, i) for _, layer, i in old]
                # Immutable helper: index vector, arange scratch and one expert
                # gather at a time, each followed by a BF16 writeback.
                self.events.extend([('malloc', -1, 16384), ('malloc', -2, 8192), ('free', -2),
                                    ('malloc', -2, 8192), ('free', -2), ('malloc', -3, 2*prod(UP)),
                                    ('free', -3), ('free', -1)])
                self.traffic['swiglu_bytes'] += 64*4*prod(UP)
            elif op == 'empty_cache':
                self.events.append(('empty_cache',))
            elif op == 'broadcast':
                buf, src_rank = args
                require(type(src_rank) is int and 0 <= src_rank < 8, 'invalid broadcast source')
                rows, span = self.view(buf)
                source = self.read(buf) if self.rank == src_rank else None
                received = yield ('broadcast', src_rank, buf[2]), source
                if self.rank != src_rank:
                    require(len(received) == len(rows[span]), 'different transfer extents')
                    rows[span] = received
                    self.traffic['receive_bytes'] += 2 * prod(buf[2])
                self.traffic['broadcast_bytes'] += 2 * prod(buf[2])
            elif op == 'gather_list':
                dsts, src = args
                source = self.read(src)
                require(len(dsts) == 8 and all(d[2] == src[2] and d[0] != src[0] for d in dsts),
                        'incompatible or overlapping gather_list')
                gathered = yield ('gather', src[2]), source
                chunk = len(source)
                for r, d in enumerate(dsts):
                    rows, span = self.view(d)
                    rows[span] = gathered[r*chunk:(r+1)*chunk]
                self.events.extend([('malloc', -4, 8*2*prod(src[2])), ('free', -4)])
                self.traffic['receive_bytes'] += 7*2*prod(src[2])
                self.traffic['gather_bytes'] += 8*2*prod(src[2])
            elif op in ('copy', 'select', 'scatter', 'gather'):
                dst, src, *etc = args
                require(dst[2][1:] == src[2][1:] and dst[0] != src[0], 'incompatible or overlapping transfer')
                source = self.read(src)
                rows, span = self.view(dst)
                if op == 'gather':
                    source = yield ('gather', src[2]), source
                    self.traffic['receive_bytes'] += 7*2*prod(src[2])
                if op in ('select', 'scatter'):
                    ids, = etc
                    bound = len(source) if op == 'select' else len(rows[span])
                    require(all(type(i) is int and 0 <= i < bound for i in ids), 'invalid row')
                    if op == 'select':
                        source = [source[i] for i in ids]
                    else:
                        require(len(set(ids)) == len(ids), 'ambiguous write')
                        for i, value in zip(ids, source, strict=True):
                            rows[span.start+i] = value
                if op != 'scatter':
                    require(len(source) == len(rows[span]), 'different transfer extents')
                    rows[span] = source
                self.traffic[op+'_bytes'] += 2*len(source)*prod(src[2][1:])
            elif op == 'pool':
                require(self.pre is None, 'repeated pool sizing')
                self.pre = self.live.copy(), self.events.copy()
            elif op == 'bind':
                self.bind(*args)
            else:
                raise Unsupported('unknown storage operation')
        require(len(self.layers) == 60 and self.pre is not None, 'incomplete layout')
        yield None

    def record(self):
        return dict(layers=self.layers, backends=self.backends, w13_interleaved=[True]*60,
                    pre_pool_events=self.pre[1], post_pool_events=self.events[len(self.pre[1]):],
                    pre_pool_workspace=[], pre_pool_backups=self.pre[0],
                    final_backups=self.live, peer_trace_version=1, transfers=dict(self.traffic))


def replay_events(traces):
    devices = [Device(r) for r in range(8)]
    streams = [d.run(events) for d, events in zip(devices, traces, strict=True)]
    pending = [next(s) for s in streams]
    while any(v is not None for v in pending):
        require(all(v is not None and v[0] == pending[0][0] for v in pending), 'collective mismatch')
        tag = pending[0][0]
        if tag[0] == 'gather':
            rows = [row for _, shard in pending for row in shard]
        elif tag[0] == 'broadcast':
            rows = pending[tag[1]][1]
        else:
            raise Unsupported('unknown collective operation')
        pending = [s.send(rows) for s in streams]
    for d in devices:
        require(d.orders == devices[0].orders and d.backends == devices[0].backends
                and list(map(len, d.layers)) == list(map(len, devices[0].layers)), 'inconsistent mesh')
    return [d.record() for d in devices]
