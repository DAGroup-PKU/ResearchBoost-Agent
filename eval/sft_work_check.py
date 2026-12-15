"""Validate the full SFT device program before private pricing.

A collector can propose a schedule but cannot mint work, timings or memory
credits. Reconstruct a bounded two-stage program, then reconcile its independent
pinned replay at every primitive, collective, phase and optimizer boundary.
"""
import json

from sft_source import IncorrectWork, UnsupportedRevision


def required(ok, reason):
    if not ok:
        raise IncorrectWork(reason)


def check(ok, reason):
    if not ok:
        raise UnsupportedRevision(reason)


def canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':'))


def _read(base, rank):
    return tuple(json.loads((base / f'{kind}-{rank}.json').read_text())
                 for kind in ('activity', 'optimizer'))


def _program(stream, row, rank):
    check(type(stream) is list and all(type(e) is dict for e in stream) and type(row) is dict,
          'Malformed SFT rank output')
    stage = rank // 8
    layers = row['layers']
    required(row['rank'] == rank and row['microbatches'] == 8, 'Wrong PP stage workload')
    check(type(layers) is list and 0 < len(layers) < 48 and all(type(n) is int and 1 <= n <= 48
                                                              for n in layers), 'Unknown layer placement')
    flags = row['checkpoint']
    check(type(flags) is list and all(type(n) is int and n in layers for n in flags)
          and sorted(set(flags)) == flags, 'Invalid MoE checkpoint placement')
    trace, spans = row['pipeline_trace'], row['phase_spans']
    check(len(spans) == len(trace), 'Incomplete phase evidence')
    is_vpp = len(trace) > 16 and len(trace) % 16 == 0
    if is_vpp:
        vpp = len(trace) // 16
        steps, cursor = [], 0
        for entry, (start, end) in zip(trace, spans):
            check(len(entry) == 5, 'Missing VPP chunk identity')
            op, mb, live, _, chunk = entry
            check(type(start) is int and type(end) is int and cursor <= start < end <= len(stream),
                  'Invalid phase span')
            check(op in ('forward', 'backward') and type(mb) is int and mb in range(8)
                  and type(chunk) is int and chunk in range(vpp), 'Invalid phase')
            steps.append((start, [op, mb, chunk]))
            cursor = end
        for pos, event in enumerate(stream):
            if 'pp_send' in event:
                mb, chunk, is_bwd = event.get('send_mb'), event.get('send_chunk'), event.get('is_backward')
                check(type(mb) is int and mb in range(8) and type(chunk) is int and chunk in range(vpp)
                      and type(is_bwd) is bool, 'Missing VPP PP send identity')
                check(not any(start <= pos < end for start, end in spans), 'Intra-phase PP not modeled')
                steps.append((pos, ['pp_send', mb, chunk, is_bwd]))
            elif 'pp_recv_wait' in event:
                mb, chunk, is_bwd = event.get('recv_mb'), event.get('recv_chunk'), event.get('is_backward')
                check(type(mb) is int and mb in range(8) and type(chunk) is int and chunk in range(vpp)
                      and type(is_bwd) is bool, 'Missing VPP PP recv identity')
                check(not any(start <= pos < end for start, end in spans), 'Intra-phase PP not modeled')
                # Map peer's sender chunk to local receiver chunk:
                # Forward: stage 0 chunk c -> stage 1 chunk c; stage 1 chunk c -> stage 0 chunk c+1.
                # Backward: stage 1 chunk c -> stage 0 chunk c; stage 0 chunk c -> stage 1 chunk c-1.
                if is_bwd:
                    local_chunk = chunk if stage == 0 else chunk - 1
                else:
                    local_chunk = chunk if stage == 1 else chunk + 1
                check(local_chunk in range(vpp), 'Invalid VPP recv chunk mapping')
                steps.append((pos, ['pp_recv_wait', mb, local_chunk, is_bwd]))
        steps = [step for _, step in sorted(steps)]
        progress = {(c, mb): 0 for c in range(vpp) for mb in range(8)}
        chains = {}
        for c in range(vpp):
            if stage == 0 and c == 0:
                chains[c] = ('forward', 'send_fwd', 'recv_bwd', 'backward')
            elif stage == 1 and c == vpp - 1:
                chains[c] = ('recv_fwd', 'forward', 'backward', 'send_bwd')
            else:
                chains[c] = ('recv_fwd', 'forward', 'send_fwd', 'recv_bwd', 'backward', 'send_bwd')
        for step in steps:
            op = step[0]
            if op in ('forward', 'backward'):
                _, mb, c = step
                kind = op
            elif op == 'pp_send':
                _, mb, c, is_bwd = step
                kind = 'send_bwd' if is_bwd else 'send_fwd'
            else:
                _, mb, c, is_bwd = step
                kind = 'recv_bwd' if is_bwd else 'recv_fwd'
            i = progress[(c, mb)]
            required(i < len(chains[c]) and chains[c][i] == kind, 'Missing, repeated or stale VPP dependency')
            progress[(c, mb)] += 1
        required(all(progress[(c, mb)] == len(chains[c]) for c in range(vpp) for mb in range(8)), 'Undrained VPP pipeline')
        return dict(layers=layers, checkpoint=flags, steps=steps, vpp=vpp)
    required(len(trace) == 16, 'Incomplete PP phases')
    steps, cursor = [], 0
    for (op, mb, live, _), (start, end) in zip(trace, spans):
        check(type(start) is int and type(end) is int and cursor <= start < end <= len(stream),
              'Invalid phase span')
        check(op in ('forward', 'backward') and type(mb) is int and mb in range(8), 'Invalid phase')
        steps.append((start, [op, mb, None]))
        cursor = end
    for pos, event in enumerate(stream):
        if 'peer' in event:
            tx, rx = event.get('send_mb'), event.get('recv_mb')
            check((tx is not None or rx is not None) and all(
                b is None or type(b) is int and b in range(8) for b in (tx, rx)), 'Missing PP tensor identity')
            check(not any(start <= pos < end for start, end in spans), 'Intra-phase PP not modeled')
            steps.append((pos, ['exchange', tx, rx]))
    steps = [step for _, step in sorted(steps)]
    # Stage zero: F -> send activation -> receive gradient -> B.
    # Stage one: receive activation -> F -> B -> send gradient.
    chain = ('recv', 'forward', 'backward', 'send') if stage else ('forward', 'send', 'recv', 'backward')
    progress = [0]*8
    for op, mb, rx in steps:
        parts = [('send', mb), ('recv', rx)] if op == 'exchange' else [(op, mb)]
        for kind, batch in parts:
            if batch is not None:
                i = progress[batch]
                required(i < 4 and chain[i] == kind, 'Missing, repeated or stale PP dependency')
                progress[batch] += 1
    required(progress == [4]*8, 'Undrained pipeline')
    return dict(layers=layers, checkpoint=flags, steps=steps)


def extract_program(base):
    stages = {}
    for rank in range(16):
        program = _program(*_read(base, rank), rank)
        check(stages.setdefault(rank//8, program) == program, 'Different program within EP group')
    vpp = stages[0].get('vpp', 1)
    check(stages[1].get('vpp', 1) == vpp, 'Mismatched VPP degree across stages')
    if vpp > 1:
        required(sorted(stages[0]['layers'] + stages[1]['layers']) == list(range(1, 49))
                 and len(stages[0]['layers']) + len(stages[1]['layers']) == 48,
                 'PP stages must cover all 48 layers once')
        def vpp_sends(stage):
            return sorted((mb, is_bwd) for step in stages[stage]['steps'] if step[0] == 'pp_send'
                          for _, mb, _, is_bwd in (step,))
        def vpp_recvs(stage):
            return sorted((mb, is_bwd) for step in stages[stage]['steps'] if step[0] == 'pp_recv_wait'
                          for _, mb, _, is_bwd in (step,))
        check(vpp_sends(0) == vpp_recvs(1) and vpp_sends(1) == vpp_recvs(0), 'Unmatched VPP PP rendezvous')
    else:
        required(stages[0]['layers'] + stages[1]['layers'] == list(range(1, 49)),
                 'PP stages must cover all 48 layers once and in order')
        def wire(stage):
            return [(tx, rx) for op, tx, rx in stages[stage]['steps'] if op == 'exchange']
        check(wire(0) == [(rx, tx) for tx, rx in wire(1)], 'Unmatched PP rendezvous')
    return [stages[0], stages[1]]


def _partition(stream, row):
    # Position relative to actual kernel calls, not the order of Python method
    # entries. Include phase boundaries so a move across microbatches is visible.
    boundaries = {}
    for i, (start, end) in enumerate(row['phase_spans']):
        boundaries.setdefault(start, []).append(('begin', i))
        boundaries.setdefault(end, []).append(('end', i))
    fixed, pending, buckets, layout = [], {}, {}, []
    for pos, event in enumerate(stream):
        fixed.extend(boundaries.get(pos, []))
        if 'launch' in event:
            handle = event['launch']
            check(type(handle) is int and handle == len(buckets), 'Ambiguous DDP handle')
            key = canonical({k: v for k, v in event.items() if k != 'launch'})
            check(key not in buckets, 'Repeated DDP bucket or ambiguous storage identity')
            pending[handle] = key
            buckets[key] = [len(fixed), None]
            layout.append((key, handle))
        elif 'wait' in event:
            handle = event['wait']
            check(type(handle) is int and set(event) == {'wait'} and handle in pending, 'Invalid DDP wait')
            buckets[pending.pop(handle)][1] = len(fixed)
            layout.append((None, handle))
        else:
            layout.append(None)
            fixed.append(event)
    fixed.extend(boundaries.get(len(stream), []))
    check(not pending, 'Undrained DDP')
    return fixed, buckets, layout


def _reconcile_rank(actual, proposal, expected, witness, *, allow_optimizer_diff=False,
                    allow_attention_replay=False, allow_gdn_edit=False, expected_omp_threads=None):
    fixed, moves, layout = _partition(actual, proposal)
    reference, windows, _ = _partition(expected, witness)
    trusted_kernels = []
    fixed_to_ref_lo = None
    fixed_to_ref_hi = None
    gdn_sep_allowed = allow_gdn_edit or allow_attention_replay
    if allow_attention_replay or allow_gdn_edit:
        in_phase = False
        in_backward = False
        trace = witness.get('pipeline_trace', [])
        gdn_operands = {
            canonical(e.get('operands')): e.get('operands')
            for e in reference
            if isinstance(e, dict) and e.get('primitive') in ('gdn_fwd', 'gdn_bwd', 'gdn_contig_fwd', 'gdn_contig_bwd')
        }
        cp_prims = {'cp_zz_contig_fwd', 'cp_contig_zz_fwd', 'cp_zz_contig_bwd', 'cp_contig_zz_bwd'}
        fixed_to_ref_lo = {0: 0}
        fixed_to_ref_hi = {0: 0}
        fi = ri = 0
        while fi < len(fixed) or ri < len(reference):
            if allow_attention_replay and fi < len(fixed) and isinstance(fixed[fi], dict) and fixed[fi].get('primitive') in cp_prims:
                f = fixed[fi]
                prim = f['primitive']
                check(in_phase, 'Primitive, loss, PP or routing discrepancy')
                if prim.endswith('_bwd'):
                    check(in_backward, 'Primitive, loss, PP or routing discrepancy')
                op_key = canonical(f.get('operands'))
                check(set(f) == {'primitive', 'operands'} and op_key in gdn_operands,
                      'Primitive, loss, PP or routing discrepancy')
                trusted_kernels.append(dict(primitive=prim, operands=gdn_operands[op_key]))
                fi += 1
                fixed_to_ref_lo[fi] = ri
                fixed_to_ref_hi[fi] = ri
                continue
            if allow_attention_replay and fi < len(fixed) and isinstance(fixed[fi], dict) and fixed[fi].get('primitive') == 'tensor_clone_fwd':
                f = fixed[fi]
                check(in_phase and set(f) == {'primitive', 'operands'},
                      'Primitive, loss, PP or routing discrepancy')
                ops = f.get('operands')
                check(isinstance(ops, list) and len(ops) == 2
                      and isinstance(ops[0], list) and ops[0]
                      and all(type(d) is int and d > 0 for d in ops[0])
                      and isinstance(ops[1], str),
                      'Primitive, loss, PP or routing discrepancy')
                trusted_kernels.append(dict(primitive='tensor_clone_fwd', operands=[list(ops[0]), ops[1]]))
                fi += 1
                fixed_to_ref_lo[fi] = ri
                fixed_to_ref_hi[fi] = ri
                continue
            if (allow_attention_replay and in_backward and ri < len(reference)
                    and isinstance(reference[ri], dict)
                    and reference[ri].get('primitive') == 'deepep_combine_forward'
                    and (fi >= len(fixed) or not isinstance(fixed[fi], dict)
                         or canonical(fixed[fi]) != canonical(reference[ri]))):
                ri += 1
                fixed_to_ref_hi[fi] = ri
                continue
            check(fi < len(fixed) and ri < len(reference), 'Primitive, loss, PP or routing discrepancy')
            f, r = fixed[fi], reference[ri]
            if isinstance(r, tuple):
                check(f == r, 'Primitive, loss, PP or routing discrepancy')
                kind, phase_idx = r
                if kind == 'begin':
                    check(0 <= phase_idx < len(trace), 'Invalid phase boundary')
                    in_phase = True
                    in_backward = trace[phase_idx][0] == 'backward'
                else:
                    in_phase = False
                    in_backward = False
                fi += 1
                ri += 1
                fixed_to_ref_lo[fi] = ri
                fixed_to_ref_hi[fi] = ri
                continue
            check(isinstance(f, dict) and isinstance(r, dict), 'Primitive, loss, PP or routing discrepancy')
            if canonical(f) == canonical(r):
                trusted_kernels.append(r)
            elif (allow_attention_replay and in_backward
                  and r.get('primitive') == 'attention_fwd'
                  and f.get('primitive') == 'attn_proj_only_fwd'
                  and set(f) == set(r)
                  and canonical(f.get('operands')) == canonical(r.get('operands'))):
                trusted_kernels.append(dict(r, primitive='attn_proj_only_fwd'))
            elif (allow_attention_replay and in_backward
                  and r.get('primitive') == 'deepep_dispatch_forward'
                  and f.get('primitive') == 'deepep_dispatch_cached'
                  and set(f) == set(r)
                  and canonical(f.get('operands')) == canonical(r.get('operands'))
                  and f.get('members') == r.get('members')):
                trusted_kernels.append(dict(r, primitive='deepep_dispatch_cached'))
            elif (allow_attention_replay
                  and r.get('primitive') == 'gdn_fwd'
                  and f.get('primitive') == 'gdn_contig_fwd'
                  and set(f) == set(r)
                  and canonical(f.get('operands')) == canonical(r.get('operands'))):
                trusted_kernels.append(dict(r, primitive='gdn_contig_fwd'))
            elif (allow_attention_replay and in_backward
                  and r.get('primitive') == 'gdn_bwd'
                  and f.get('primitive') == 'gdn_contig_bwd'
                  and set(f) == set(r)
                  and canonical(f.get('operands')) == canonical(r.get('operands'))):
                trusted_kernels.append(dict(r, primitive='gdn_contig_bwd'))
            elif (gdn_sep_allowed
                  and r.get('primitive') == 'gdn_fwd'
                  and f.get('primitive') == 'gdn_sep_fwd'
                  and set(f) == set(r)
                  and canonical(f.get('operands')) == canonical(r.get('operands'))):
                trusted_kernels.append(dict(r, primitive='gdn_sep_fwd'))
            elif (gdn_sep_allowed and in_backward
                  and r.get('primitive') == 'gdn_bwd'
                  and f.get('primitive') == 'gdn_sep_bwd'
                  and set(f) == set(r)
                  and canonical(f.get('operands')) == canonical(r.get('operands'))):
                trusted_kernels.append(dict(r, primitive='gdn_sep_bwd'))
            elif (gdn_sep_allowed
                  and r.get('primitive') in ('gdn_fwd', 'gdn_contig_fwd')
                  and f.get('primitive') == 'gdn_contig_sep_fwd'
                  and set(f) == set(r)
                  and canonical(f.get('operands')) == canonical(r.get('operands'))):
                trusted_kernels.append(dict(r, primitive='gdn_contig_sep_fwd'))
            elif (gdn_sep_allowed and in_backward
                  and r.get('primitive') in ('gdn_bwd', 'gdn_contig_bwd')
                  and f.get('primitive') == 'gdn_contig_sep_bwd'
                  and set(f) == set(r)
                  and canonical(f.get('operands')) == canonical(r.get('operands'))):
                trusted_kernels.append(dict(r, primitive='gdn_contig_sep_bwd'))
            else:
                check(False, 'Primitive, loss, PP or routing discrepancy')
            fi += 1
            ri += 1
            fixed_to_ref_lo[fi] = ri
            fixed_to_ref_hi[fi] = ri
    else:
        check(canonical(fixed) == canonical(reference), 'Primitive, loss, PP or routing discrepancy')
        trusted_kernels = [e for e in expected if 'wait' not in e and 'launch' not in e]
    check(moves.keys() == windows.keys(), 'DDP buffer geometry changed')
    for key, (launch, wait) in moves.items():
        event = json.loads(key)
        ready, deadline = windows[key]
        mapped_launch = fixed_to_ref_hi[launch] if fixed_to_ref_hi is not None else launch
        mapped_wait = fixed_to_ref_lo[wait] if fixed_to_ref_lo is not None else wait
        # All parameter data exists at step start. Permit prefetch, but require
        # completion no later than native first use. Gradients cannot reduce
        # before native readiness or remain pending past native finalization.
        check(mapped_wait <= deadline and (event['op'] == 'gather' or mapped_launch >= ready),
              'Missing effective DDP dependency')
        if not event['async_op']:
            check(wait == launch, 'Synchronous collective cannot overlap work')
    # Rebuild from trusted event dictionaries only. Candidate controls order of
    # admissible DDP actions, not their contents or durations.
    trusted = {canonical({k: v for k, v in e.items() if k != 'launch'}): e for e in expected if 'launch' in e}
    kernels = iter(trusted_kernels)
    output = []
    for action in layout:
        if action is None:
            output.append(next(kernels))
        else:
            key, handle = action
            output.append(dict(wait=handle) if key is None else dict(trusted[key], launch=handle))
    for field in ('saved_peak_bytes', 'schedule_peak_delta_bytes'):
        n = proposal[field]
        check(type(n) is int and n >= 0, 'Invalid storage peak')
        witness[field] = max(n, witness[field])
    # Python local references can extend storage lifetimes in a native schedule.
    # They cannot lower the independent replay peak or alter non-optimizer work.
    skip = {'phase_spans', 'schedule_peak_delta_bytes', 'saved_peak_bytes'}
    opt_fields = ('optimizer_placement', 'optimizer_trace', 'optimizer_live_bytes', 'optimizer_step_peak')
    if allow_optimizer_diff:
        skip = skip | set(opt_fields)
    if allow_attention_replay:
        skip = skip | {'pipeline_trace'}
    def comparable(row):
        return canonical({k: v for k, v in row.items() if k not in skip})
    if comparable(proposal) != comparable(witness):
        diff_keys = sorted(k for k in (proposal.keys() | witness.keys()) - skip if proposal.get(k) != witness.get(k))
        check(False, f'Changed optimizer, live workload or storage: {diff_keys}')
    if allow_attention_replay:
        p_trace = proposal.get('pipeline_trace')
        w_trace = witness.get('pipeline_trace')
        check(isinstance(p_trace, list) and isinstance(w_trace, list) and len(p_trace) == len(w_trace) and len(p_trace) > 0,
              'Changed optimizer, live workload or storage')
        for p_step, w_step in zip(p_trace, w_trace):
            check(len(p_step) == 4 and len(w_step) == 4
                  and p_step[:3] == w_step[:3]
                  and type(p_step[3]) is int and type(w_step[3]) is int
                  and p_step[3] >= w_step[3],
                  'Changed optimizer, live workload or storage')
        check(p_trace[-1][3] == 0, 'Retained live storage at step end')
        witness['pipeline_trace'] = [list(step) for step in p_trace]
    if allow_optimizer_diff:
        for field in opt_fields:
            check(field in proposal, f'Missing {field}')
        placement = proposal['optimizer_placement']
        check(type(placement) is dict, 'Invalid optimizer placement')
        if expected_omp_threads is not None:
            observed_threads = placement.get('observed_cpu_threads', 1)
            check(
                type(observed_threads) is int and observed_threads >= 1
                and placement.get('omp_threads', 1) == max(expected_omp_threads, observed_threads),
                'OMP_NUM_THREADS mismatch',
            )
        live = proposal['optimizer_live_bytes']
        peak = proposal['optimizer_step_peak']
        check(type(live) is dict and type(live.get('cuda')) is dict and type(live.get('cpu')) is dict,
              'Invalid optimizer live bytes')
        check(type(peak) is dict and type(peak.get('cuda')) is dict
              and type(peak['cuda'].get('extra_peak_bytes')) is int
              and peak['cuda']['extra_peak_bytes'] >= 0, 'Invalid optimizer step peak')
        check(type(proposal['optimizer_trace']) is list, 'Invalid optimizer trace')
        for field in opt_fields:
            witness[field] = proposal[field]
    witness['phase_spans'] = proposal['phase_spans']
    return output, witness


def validate_loss(stream, row, rank, response):
    # The last response token uses the penultimate logit. Each CP rank owns
    # two mirrored chunks of the 131072 public synthetic tokens. Include empty
    # ranks: the dummy projection still participates in autograd and DDP.
    length, chunk = 131072, 8192
    cp = rank % 8
    ranges = [(i * chunk, (i + 1) * chunk) for i in (cp, 15 - cp)]
    rows = sum(max(0, min(end, length - 1) - max(start, length - response - 1))
               for start, end in ranges)
    vpp = len(row['pipeline_trace']) // 16 if len(row['pipeline_trace']) > 16 else 1
    for phase, (start, end) in zip(row['pipeline_trace'], row['phase_spans']):
        suffix = 'fwd' if phase[0] == 'forward' else 'bwd'
        chunk = phase[4] if len(phase) >= 5 else 0
        has_boundary = (rank < 8 and chunk == 0) or (rank >= 8 and chunk == vpp - 1)
        events = [e for e in stream[start:end] if e.get('primitive', '').startswith(
            ('token_embedding_', 'final_norm_head_loss_'))]
        if not has_boundary:
            check(len(events) == 0, 'Unexpected SFT boundary on intermediate VPP chunk')
            continue
        expected = ('token_embedding_' if rank < 8 else 'final_norm_head_loss_') + suffix
        check(len(events) == 1 and events[0]['primitive'] == expected, 'Missing SFT boundary')
        if rank >= 8:
            check(events[0]['operands'] == [response, 1024, True, False, rows],
                  'Incorrect shifted SFT loss workload')


def reconcile(observed, reference, frozen, response, *, allow_optimizer_diff=False,
              allow_attention_replay=False, allow_gdn_edit=False, expected_omp_threads=None):
    check(extract_program(observed) == extract_program(reference), 'Witness program mismatch')
    for rank in range(16):
        result = _reconcile_rank(*_read(observed, rank), *_read(reference, rank),
                                 allow_optimizer_diff=allow_optimizer_diff,
                                 allow_attention_replay=allow_attention_replay,
                                 allow_gdn_edit=allow_gdn_edit,
                                 expected_omp_threads=expected_omp_threads)
        validate_loss(*result, rank, response)
        for kind, data in zip(('activity', 'optimizer'), result):
            with (frozen / f'{kind}-{rank}.json').open('x') as stream:
                json.dump(data, stream, allow_nan=False)
