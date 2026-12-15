"""Trusted schedule and rank replay. No submitted Python imports in this process."""
import json
import math
from pathlib import Path
from statistics import median
from types import CodeType

from bs128_frozen import DEFAULT_NATIVE_ENV, IllegalRevision, PYTHON, is_default_native_env, launch
from transfer_revision import tree_digest


def _functions(path):
    # Compare only *unexecuted* bindings. Compiling without execution avoids
    # importing submitted code here. Ignore offsets, line tables and docstrings.
    def signature(code):
        return (code.co_code, code.co_names, code.co_freevars, code.co_cellvars,
                code.co_argcount, code.co_kwonlyargcount, code.co_flags,
                tuple(signature(c) if isinstance(c, CodeType) else c for c in code.co_consts))

    def visit(code):
        for fn in code.co_consts:
            if isinstance(fn, CodeType):
                if fn.co_flags & 2:  # CO_NEWLOCALS: not a class body
                    yield fn.co_qualname, signature(fn)
                else:
                    yield from visit(fn)
    return dict(visit(compile(path.read_bytes(), '<scheduler>', 'exec', dont_inherit=True, optimize=2)))


_ALLOWED_PLAN_OPS = {
    'all_reduce',
    'custom_ar_v2',
    'reduce_scatter',
    'all_gather',
    'sp_reduce_scatter_res',
    'sp_all_gather',
    'p2p_swap',
    'torch_add',
}
_PLAN_COLLECTIVES = _ALLOWED_PLAN_OPS - {'torch_add'}


def _parse_shape_key(key):
    scope = 'tp'
    shape_key = key
    if key.startswith('attn_tp:'):
        scope = 'attn_tp'
        shape_key = key.removeprefix('attn_tp:')
    dims, sep, dtype = shape_key.partition(':')
    if not sep or 'x' not in dims:
        raise ValueError(f'Invalid collective plan shape key: {key}')
    rows_s, hidden_s = dims.split('x', 1)
    rows, hidden = int(rows_s), int(hidden_s)
    itemsize = {'bfloat16': 2, 'float16': 2, 'float32': 4, 'float8_e4m3fn': 1}.get(dtype)
    if rows <= 0 or hidden <= 0 or itemsize is None:
        raise ValueError(f'Unsupported collective plan shape/dtype: {key}')
    return rows, hidden, dtype, rows * hidden * itemsize, scope


def is_flat_all_reduce_plan(plan):
    if not isinstance(plan, dict) or not plan:
        return False
    world = list(range(16))
    for key, per_rank in plan.items():
        _, _, dtype, nbytes, scope = _parse_shape_key(key)
        if not isinstance(per_rank, list) or len(per_rank) != 16:
            return False
        if scope == 'attn_tp':
            for r, ops in enumerate(per_rank):
                node = list(range(0, 8)) if r < 8 else list(range(8, 16))
                if ops not in (
                    [['all_reduce', node, [nbytes, dtype]]],
                    [['custom_ar_v2', node, [nbytes, dtype]]],
                ):
                    return False
        else:
            expected = [['all_reduce', world, [nbytes, dtype]]]
            if any(ops != expected for ops in per_rank):
                return False
    return True


def validate_collective_plan(plan):
    """Verify discrete structure, group symmetry, reachability, and cross-node cut."""
    if not isinstance(plan, dict) or not plan:
        raise ValueError('Missing collective plan')
    for key, per_rank in plan.items():
        _, _, dtype, nbytes, scope = _parse_shape_key(key)
        if not isinstance(per_rank, list) or len(per_rank) != 16:
            raise ValueError(f'Collective plan for {key} must have 16 rank traces')
        # Extract collective sequences per rank and verify participant symmetry.
        rank_colls = [[] for _ in range(16)]
        unique_colls = {}
        for r, ops in enumerate(per_rank):
            if not isinstance(ops, list) or not ops:
                raise ValueError(f'Empty collective plan on rank {r}')
            ordinals = {}
            for item in ops:
                if not isinstance(item, list) or len(item) != 3:
                    raise ValueError('Malformed collective plan operation')
                op, target, args = item
                if op not in _ALLOWED_PLAN_OPS:
                    raise ValueError(f'Uncovered collective plan operation: {op}')
                if op == 'torch_add':
                    if (target != r or not isinstance(args, list) or len(args) != 2
                            or type(args[0]) is not int or args[0] <= 0 or args[1] != dtype):
                        raise ValueError('Invalid torch_add op in collective plan')
                    continue
                if (not isinstance(target, list) or not target or r not in target
                        or len(set(target)) != len(target)
                        or any(type(x) is not int or not 0 <= x < 16 for x in target)):
                    raise ValueError(f'Invalid collective members on rank {r}')
                if scope == 'attn_tp' and len({x // 8 for x in target}) > 1:
                    raise ValueError(f'Intra-node attn_tp collective crosses nodes on rank {r}')
                if not isinstance(args, list) or len(args) < 2 or type(args[0]) is not int or args[0] <= 0:
                    raise ValueError(f'Invalid collective payload on rank {r}')
                group = tuple(target)
                ord_id = ordinals.get(group, 0)
                ordinals[group] = ord_id + 1
                cid = (group, ord_id)
                sig = (op, tuple(args))
                if cid in unique_colls and unique_colls[cid] != sig:
                    raise ValueError(f'Collective participants disagree on {cid}')
                unique_colls[cid] = sig
                rank_colls[r].append(cid)

        # Verify every collective has all its members and simulate reachability.
        counts = {}
        for r in range(16):
            for cid in rank_colls[r]:
                counts[cid] = counts.get(cid, 0) + 1
        for (group, _), cnt in counts.items():
            if cnt != len(group):
                raise ValueError('Collective plan missing participant ranks')

        cursors = [0] * 16
        known = [{r} for r in range(16)]
        total_steps = sum(len(c) for c in rank_colls)
        consumed = 0
        while consumed < total_steps:
            progressed = False
            for cid in list(unique_colls):
                group, _ = cid
                if all(cursors[r] < len(rank_colls[r]) and rank_colls[r][cursors[r]] == cid for r in group):
                    union = set().union(*(known[r] for r in group))
                    for r in group:
                        known[r] = set(union)
                        cursors[r] += 1
                    consumed += len(group)
                    progressed = True
            if not progressed:
                raise ValueError('Collective plan has a circular dependency / deadlock')
        if scope == 'attn_tp':
            for r in range(16):
                expected_group = set(range(0, 8)) if r < 8 else set(range(8, 16))
                if known[r] != expected_group:
                    raise ValueError('Collective plan does not connect all 8 attn_tp ranks')
            continue
        if any(k != set(range(16)) for k in known):
            raise ValueError('Collective plan does not connect all 16 ranks')

        # Information-theoretic bisection check: a 2-node AllReduce of nbytes must
        # move at least nbytes across the node0/node1 cut in each direction.
        cut_bytes = 0
        for (group, _), (op, args) in unique_colls.items():
            if len({r // 8 for r in group}) <= 1:
                continue
            payload = args[0]
            if len(group) == 2:
                cut_bytes += payload // 2 if op in ('all_gather', 'reduce_scatter') else payload
            else:
                cut_bytes += payload
        if cut_bytes < nbytes:
            raise ValueError(f'Collective plan moves insufficient cross-node traffic ({cut_bytes} < {nbytes})')


def check_coverage(tree, seed, seed_digest, executed, baseline, *, matched=None):
    """Post-replay emulator coverage, never an admission or source-style rule.

    The host replaces device launch, receive, etc. A change to those methods
    cannot be observed by this replay. Existing model/worker code not exercised
    numerically is similarly uncovered. New scheduler helpers need no template.
    """
    def _norm_env(env):
        return {k: v for k, v in env.items() if not is_default_native_env(k, v)}

    actual, trusted = launch(tree), launch(seed)
    # The chunk budget itself is not a cost: check the resulting exact
    # spans, overlap and rank graphs in price(). Cadence and environment
    # may affect host receive or kernels outside the simulated scheduler.
    if matched is not None:
        norm_matched = dict(matched)
        norm_matched.setdefault('ep', 16)
        norm_actual = dict(actual, environment=_norm_env(actual['environment']))
        norm_matched_cmp = dict(norm_matched, environment=_norm_env(norm_matched['environment']))
        if norm_matched_cmp != norm_actual:
            raise ValueError('Layout differs from trusted replay')
        trusted = norm_matched
    if (tree_digest(seed) != seed_digest
            or any(actual.get(k) != trusted.get(k) for k in ('dp', 'dp_lm_head', 'ep', 'attn_cp', 'mm_enable_dp_encoder', 'interval'))
            or _norm_env(actual['environment']) != _norm_env(trusted['environment'])):
        raise ValueError('Different launch inputs need separate calibration')
    managers_root = PYTHON / 'sglang/srt/managers'
    dist_comm_root = PYTHON / 'sglang/srt/distributed/device_communicators'
    parallel_state_rel = PYTHON / 'sglang/srt/distributed/parallel_state.py'
    qwen2_moe_rel = PYTHON / 'sglang/srt/models/qwen2_moe.py'
    qwen3_5_rel = PYTHON / 'sglang/srt/models/qwen3_5.py'
    originals = {p.relative_to(seed) for p in seed.rglob('*')}
    for rel in originals:
        a, b = seed / rel, tree / rel
        if a.is_symlink() or b.is_symlink():
            if not (a.is_symlink() and b.is_symlink() and a.readlink() == b.readlink()):
                raise ValueError(f'Unobserved source link: {rel}')
        elif a.is_dir():
            if not b.is_dir():
                raise ValueError(f'Missing source directory: {rel}')
        elif not b.is_file() or a.read_bytes() != b.read_bytes():
            if rel == Path('switches.json'):
                continue  # normalized and compared above
            is_manager = rel.is_relative_to(managers_root) and rel.suffix == '.py' and rel.name != 'tp_worker.py'
            is_observed_device = (
                rel == parallel_state_rel
                or rel == qwen2_moe_rel
                or rel == qwen3_5_rel
                or (rel.is_relative_to(dist_comm_root) and rel.suffix == '.py')
            )
            if not b.is_file() or not (is_manager or is_observed_device):
                kernel_roots = (
                    PYTHON / 'sglang/kernels',
                    PYTHON / 'sglang/srt/layers/moe/moe_runner',
                    PYTHON / 'sglang/srt/layers/moe/fast_exact_triton_moe.py',
                )
                if any(rel == kr or rel.is_relative_to(kr) for kr in kernel_roots):
                    raise IllegalRevision(f'Cannot modify pinned device kernel/runner: {rel}')
                # TpModelWorker is invoked with an injected forward_batch and
                # logits leaf; its native batch/model path is not exercised.
                raise ValueError(f'Unobserved model, worker or kernel change: {rel}')
            old, new = _functions(a), _functions(b)
            module = rel.relative_to(PYTHON).as_posix()
            if is_manager:
                observed = set(executed.get(module, ())) & set(baseline.get(module, ()))
            else:
                observed = set(executed.get(module, ()))
            if not observed:
                raise ValueError(f'Unobserved worker: {rel}')
            for name, code in old.items():
                if name not in observed and code != new.get(name):
                    raise ValueError(f'Unobserved worker operation: {module}:{name}')
    for path in tree.rglob('*'):
        rel = path.relative_to(tree)
        if rel in originals or (path.is_dir() and not path.is_symlink()):
            continue
        if path.is_symlink() or path.suffix in {'.so', '.pth', '.cu', '.cpp', '.cuh', '.c', '.h'}:
            raise ValueError(f'New unobserved import or kernel: {rel}')
        if rel.is_relative_to(PYTHON) and path.suffix == '.py':
            if rel.is_relative_to(managers_root) and path.name != '__init__.py':
                continue
            if rel.is_relative_to(dist_comm_root) and path.name != '__init__.py':
                module = rel.relative_to(PYTHON).as_posix()
                if not executed.get(module):
                    raise ValueError(f'New unobserved import or kernel: {rel}')
                continue
            raise ValueError(f'New unobserved import or kernel: {rel}')


def check_order(plans, events, effects=None):
    if effects is None or events != [e for e in effects if e[0] not in ('war', 'sample')]:
        raise ValueError('Effects do not match priced events')
    pending = []
    poll = ready = launch_count = waited = fenced = sampled = 0
    for kind, step in effects:
        if type(step) is not int or not 0 <= step <= len(plans):
            raise ValueError('Bad step')
        if kind == 'poll' and poll == launch_count == sampled == step:
            poll += 1
        elif kind == 'ready' and step == ready == poll - 1:
            ready += 1
        elif kind == 'launch' and step == launch_count == ready - 1 and len(pending) <= 1:
            pending.append(step)
            launch_count += 1
        elif kind == 'war' and step == fenced == launch_count - 1:
            fenced += 1
        elif kind == 'sample' and step == sampled == fenced - 1 == waited:
            sampled += 1
        elif kind == 'wait' and step < sampled and fenced == launch_count and pending and pending.pop(0) == step:
            waited += 1
        else:
            raise ValueError('Impossible poll/ready/launch/wait dependency')
    if pending or not (ready == launch_count == waited == len(plans)) or poll not in (ready, ready + 1):
        raise ValueError('Unfinished work')


def windows(events, first, phases, device_us, *, steps=32):
    """Replay recorded barriers on the same 7x32x16 phases as replay_scheduler."""
    if (len(phases) != 16 or not math.isfinite(device_us) or device_us <= 0 or
            any(len(rank) != 7 or any(len(w) != 32 or any(len(p) != 2 or any(
                not math.isfinite(x) or x < 0 for x in p) for p in w) for w in rank) for rank in phases)):
        raise ValueError('Incomplete host or device calibration')
    measurements = []
    for window in range(7):
        host = [0.] * 16
        finished = []
        for kind, step in events:
            j = step - first
            if not 0 <= j < steps:
                continue
            if kind in ('poll', 'ready'):
                for rank in range(16):
                    host[rank] += phases[rank][window][j % 32][int(kind == 'ready')]
            elif kind == 'launch':
                finished.append(max(max(host), finished[-1] if finished else 0.) + device_us)
            elif kind == 'wait':
                host = [max(h, finished[j]) for h in host]
        if len(finished) != steps:
            raise ValueError('Missing measured decode launches')
        measurements.append((finished[-1] - finished[0]) / (steps-1))
    return measurements


def equivalence(trace, reference):
    """Only the observed synthetic work. Not native validity or a cost."""
    def column(key):
        return trace[key] == reference[key]
    checks = dict(topology=column('topology'), attention_mesh=column('attention_mesh'),
                  request_spans_and_commits=column('replicas'), timing_events_identical=column('events'),
                  effects_identical=column('effects'))
    if 'device' in trace and 'device' in reference:
        checks['rank_graphs'] = (trace['device']['ranks'] == reference['device']['ranks']
                                 and len(trace['device']['ranks']) == 16)
        checks['request_graphs'] = (trace['device']['requests'] == reference['device']['requests']
                                    and len(trace['device']['requests']) == 128)
    else:
        checks.update(rank_graphs=None, request_graphs=None)
    return checks


def price(trace, reference, lengths, cfg):
    if trace['topology'] != [2, 16, 16, 1] or trace['replicas'] != reference['replicas']:
        raise ValueError('Changed prefill, decode row or request timeline')
    plans, = trace['replicas']
    decode = [i for i, p in enumerate(plans) if p['mode'] == 'decode']
    if len(decode) != 127 or decode != list(range(len(plans)-127, len(plans))):
        raise ValueError('Incomplete fixed batch')
    for n, i in enumerate(decode):
        if plans[i]['rows'] != [[r, k+n, k+n+1] for r, k in enumerate(lengths)]:
            raise ValueError('Noncanonical decode math')
    events, = trace['events']
    baseline, = reference['events']
    for record in (trace, reference):
        effects, = record['effects']
        check_order(plans, record['events'][0], effects)
    # All prefill and the boundary into decode must be identical, including waits.
    first = decode[0]
    if ([e for e in events if e[1] < first] != [e for e in baseline if e[1] < first] or
            events[:events.index(['launch', first])] != baseline[:baseline.index(['launch', first])]):
        raise ValueError('Changed prefill overlap; TTFT uncovered')
    if (trace['device'] != reference['device'] or len(trace['device']['requests']) != 128
            or len(trace['device']['ranks']) != 16):
        raise ValueError('Per-request device signature mismatch')
    profile = json.loads(Path(cfg['host_profile']).read_text())
    if (profile['dp'], profile['interval']) != (1, 1):
        raise ValueError('Uncalibrated scheduler cadence')
    device = reference['covered_device_us']
    control = windows(baseline, first, profile['ranks'], device)
    if not all(math.isclose(x, y) for x, y in zip(control, reference['control_us'], strict=True)):
        raise ValueError('Event replay differs from original replay_scheduler')
    # Repeat each paired rank window in order. Keep all 126 inter-launch
    # intervals, including waits crossing a 32-step calibration boundary.
    samples = windows(events, first, profile['ranks'], device, steps=len(decode))
    return dict(covered_device_us=device, covered_steady_step_us=median(samples),
                decode_rows=128*127, signature_requests=128, steady_intervals=126)


def dispatch_windows(trace, phases, steps):
    """Critical path through concurrent host queues and a shared EP16 graph stream.

    Advance each replica independently up to the next launch. A wait before
    launch serializes that queue; launch before wait hides next-step polling.
    The two TP8 kernels are already joined by their actual EP collectives.
    """
    dp = len(trace['replicas'])
    if (dp not in (1, 2, 4) or len(phases) != 16 or len(steps) != 127 or
            any(not math.isfinite(t) or t <= 0 for t in steps) or any(
                len(rank) != 7 or any(len(w) != 32 or any(len(p) != 2 or any(
                    not math.isfinite(x) or x < 0 for x in p) for p in w) for w in rank) for rank in phases)):
        raise ValueError('Incomplete paired host or rank calibration')
    width = 16 // dp
    queues = []
    for plans, calls, effects in zip(trace['replicas'], trace['events'], trace['effects'], strict=True):
        check_order(plans, calls, effects)
        first = len(plans)-len(steps)
        queues.append([(kind, i-first) for kind,i in calls if i >= first])
    rates = []
    for w in range(7):
        hosts = [0.]*16
        streams = list(map(iter, queues))
        done = []
        for step, duration in enumerate(steps):
            for replica, events in enumerate(streams):
                for kind, idx in events:
                    if kind == 'launch':
                        if idx != step:
                            raise ValueError('Unsynchronized device launch')
                        break
                    for rank in range(replica*width, (replica+1)*width):
                        if kind == 'wait':
                            hosts[rank] = max(hosts[rank], done[idx])
                        else:
                            hosts[rank] += phases[rank][w][idx%32][int(kind == 'ready')]
                else:
                    raise ValueError('Unfinished replica dispatch')
            # CUDA stream dependencies fence device work, not the host. Each
            # global graph needs both MLPSync metadata votes. Do not add the
            # measured receive/metadata windows a second time as overhead.
            done.append(max(max(hosts), done[-1] if done else 0.) + duration)
        rates.append((done[-1]-done[0])/(len(done)-1))
    return rates


def price_layout(trace, reference, lengths, host, options):
    from bs128_fa3 import decode_orders
    ep = options.get('ep', 16)
    dp_opt = options['dp']
    attn_cp = options.get('attn_cp', 1)
    if trace['topology'] != [2, 16, ep, dp_opt]:
        raise ValueError('Unmatched topology')
    attn_tp = 16 // (dp_opt * attn_cp)
    dp_width = 16 // dp_opt
    expected_mesh = [[i % attn_tp, attn_tp, i // dp_width, dp_opt] for i in range(16)]
    if list(map(list, trace['attention_mesh'])) != expected_mesh:
        raise ValueError('Unmatched attention mesh')
    canonical_mesh = [[i % dp_width, dp_width, i // dp_width, dp_opt] for i in range(16)]
    orders = decode_orders(dict(trace, topology=[2, 16, 16, dp_opt], attention_mesh=canonical_mesh), lengths)
    dp = len(orders)
    device = trace['device']
    if ((host['dp'],host['interval']) != (dp, options['interval']) or options['dp'] != dp or
            device != reference['device'] or device['orders'] != orders or
            len(device['ranks']) != 16 or len(device['requests']) != 128):
        raise ValueError('Unmatched device decisions or host calibration')
    timeline = reference['timeline']
    ranks = timeline['rank_kernel_work_us']
    if len(ranks) != 16 or any(not math.isfinite(t) or t <= 0 for t in ranks):
        raise ValueError('Missing rank-local work')
    for rank, calls in enumerate(timeline['collectives_per_rank']):
        has_gather = bool(calls.get('all_gather') or calls.get('sp_all_gather'))
        has_rs = bool(calls.get('reduce_scatter') or calls.get('sp_reduce_scatter_res'))
        has_ar_or_hier = bool(calls.get('all_reduce') or calls.get('custom_ar_v2') or (has_rs and has_gather))
        if (rank >= 16 or not has_gather or
                (dp > 1 and not has_rs) or (dp == 1 and not has_ar_or_hier)):
            raise ValueError('Incomplete rank topology')
    if len(timeline['collectives_per_rank']) != 16:
        raise ValueError('Missing collective rank')
    steps = timeline['steps_us']
    samples = dispatch_windows(trace, host['ranks'], steps)
    device_us = sum(steps[1:])/126
    comm_ops_per_step = int(sum(timeline['collectives_per_rank'][0].values()))
    out = dict(covered_device_us=device_us, covered_steady_step_us=median(samples),
               exposed_dispatch_us=max(0.,median(samples)-device_us), peak_rank_kernel_us=max(ranks),
               decode_rows=128*127, signature_requests=128, steady_intervals=126,
               attention_replicas=dp, attention_tp=attn_tp, ep_size=ep,
               dp=dp_opt, attn_tp=attn_tp, ep=ep, attn_cp=attn_cp,
               comm_ops_per_step=comm_ops_per_step,
               host_windows=7, schedule_proxy=1)
    if 'rank_comm_total_us' in timeline:
        comm_total = timeline['rank_comm_total_us']
        comm_xnode = timeline.get('rank_comm_xnode_us') or [0.0] * len(comm_total)
        comm_intra = timeline.get('rank_comm_intranode_us') or [0.0] * len(comm_total)
        out['comm_total_us'] = round(sum(comm_total) / len(comm_total), 3)
        out['comm_xnode_us'] = round(sum(comm_xnode) / len(comm_xnode), 3)
        out['comm_intranode_us'] = round(sum(comm_intra) / len(comm_intra), 3)
    if attn_cp != 1:
        out['attn_cp_size'] = attn_cp
    if dp_opt > 1 and not options.get('dp_lm_head', True):
        out['dp_lm_head'] = False
    if device.get('gdn_fused_in_proj'):
        out['gdn_fused_in_proj'] = True
    return out
