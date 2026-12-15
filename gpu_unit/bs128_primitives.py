"""Closed SRT transitions on synthetic post-convolution tensors, no candidate imports."""
from hashlib import sha256
import json
from unittest.mock import patch

import torch


class MissingPrimitive(ValueError):
    pass


def fingerprint(op, tensors):
    h = sha256(op.encode())
    for name, value in sorted(tensors.items()):
        if value.device.type != 'cpu' or not value.is_contiguous() or value.storage_offset():
            raise ValueError('Operator boundary requires canonical CPU tensors')
        h.update(json.dumps([name, str(value.dtype), list(value.shape), list(value.stride())]).encode())
        h.update(value.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def validate(op, inputs, result):
    if op == 'fa3':
        expected = {'output': inputs['q'].shape}
    else:
        expected = {'output': inputs['v'].shape, 'state': inputs['state'].shape}
    if set(expected) != set(result):
        raise ValueError('Incomplete primitive outputs')
    for name, shape in expected.items():
        t = result[name]
        if t.shape != shape or t.dtype != torch.bfloat16 or not torch.isfinite(t).all():
            raise ValueError('Wrong primitive shape, precision or nonfinite value')


class Tape:
    def __init__(self, records, producer=None):
        self.records, self.producer = records, producer
        self.calls = []

    def __call__(self, op, inputs):
        # Include all active state bytes and cu_seqlens, not just geometry or rid.
        inputs = {k: x.clone(memory_format=torch.contiguous_format) for k, x in inputs.items()}
        key = fingerprint(op, inputs)
        self.calls.append((op, key))
        if key not in self.records:
            if not self.producer:
                raise MissingPrimitive(f'{op}:{key}')
            result = self.producer(op, inputs)
            validate(op, inputs, result)
            self.records[key] = dict(op=op, tensors=result, digest=fingerprint(op, result))
        record = self.records[key]
        result = record['tensors']
        validate(op, inputs, result)
        if record['op'] != op or record['digest'] != fingerprint(op, result):
            raise ValueError('Corrupt primitive output')
        return result


def _normalize(q, k, v):
    def norm(x):
        y = x.float()
        return (y * torch.rsqrt(y.square().sum(-1, keepdim=True) + 1e-6)).bfloat16()
    return norm(q), norm(k), v


def _prefill(q, k, v, g, beta, initial_state, output_state, **kwargs):
    # Serial CPU control, not FlashInfer blocked arithmetic.
    s = initial_state[0].float().clone()
    q, k = (x.float().repeat_interleave(v.shape[1] // q.shape[1], dim=1) for x in (q, k))
    result = torch.empty_like(v)
    for i in range(len(v)):
        key = k[i].unsqueeze(-1)
        s.mul_(g[i, :, None, None])
        residual = (v[i].float() - (s @ key).squeeze(-1)) * beta[i, :, None]
        s.add_(residual.unsqueeze(-1) * key.transpose(-1, -2))
        result[i] = (s @ q[i].unsqueeze(-1)).squeeze(-1) / q.size(-1)**.5
    output_state[0].copy_(s)
    return result, output_state


def _decode(q, k, v, a, b, A_log, dt_bias, state, initial_state=None, initial_state_indices=None, **kwargs):
    from gdn_reference import decode
    if state is None:
        state, slots = initial_state, initial_state_indices
    else:
        slots = torch.arange(len(state))
    output = decode(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), a, b,
                    A_log=A_log, dt_bias=dt_bias, ssm_states=state, cache_indices=slots)
    return output.transpose(0, 1), state


class Operators:
    def __init__(self, gpu):
        self.gpu = gpu
        if gpu:
            from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import FlashInferGDNKernel
            self.kernel = FlashInferGDNKernel()
        else:
            from sglang_gdn_state import meta_flashinfer
            self.kernel = meta_flashinfer()
            self.kernel._decode_fn, self.kernel._prefill_fn = _decode, _prefill

    def __call__(self, op, inputs):
        args = {k: v.cuda() if self.gpu else v.clone() for k, v in inputs.items()}
        if op == 'fa3':
            from paged_attention import decode
            expected = decode(*(inputs[k] for k in ('q', 'k_cache', 'v_cache', 'page_table', 'cache_seqlens')))
            output = expected.bfloat16()
            if self.gpu:
                from sgl_kernel.flash_attn import flash_attn_with_kvcache
                output = flash_attn_with_kvcache(**args, max_seqlen_q=1, softmax_scale=256**-.5,
                                                causal=True, ver=3).cpu()
                torch.testing.assert_close(output.float(), expected, atol=.012, rtol=.06)
            return {'output': output.contiguous()}
        state = args.pop('state')
        pool = torch.cat((torch.zeros_like(state), state))
        args.update(ssm_states=pool)
        if op == 'extend':
            if self.gpu:
                output = self.kernel.extend(**args)[0]
            else:
                from importlib import import_module
                mod = import_module('sglang.kernels.ops.attention.fla.l2norm')
                with patch.object(mod, 'gdn_prefill_qkv_prepare_fwd', _normalize):
                    output = self.kernel.extend(**args)[0]
        elif op == 'decode':
            from sglang_gdn_state import observe_decode
            output, _ = observe_decode(self.kernel, args, (1,), emulate=False)
        else:
            raise ValueError('Unknown primitive')
        if pool[0].count_nonzero():
            raise ValueError('Inactive state slot was overwritten')
        return dict(output=output.cpu().clone(memory_format=torch.contiguous_format), state=pool[1:].cpu().clone())


def tensors(prompt):
    # Generate the whole sequence on CPU before slicing; moving a cut cannot
    # change any later q/k/v row. The last row is a fixed synthetic teacher.
    digest = sha256(json.dumps(prompt, separators=(',', ':')).encode()).digest()
    rng = torch.Generator().manual_seed(int.from_bytes(digest[:8], 'little'))
    n = len(prompt)

    def noise(*shape):
        return torch.randint(-64, 65, shape, generator=rng).bfloat16() / 32

    fields = dict(q=noise(n+1, 2, 128), k=noise(n+1, 2, 128), v=noise(n+1, 8, 128),
                  g=-(noise(n, 8).float()+2)/512, beta=(noise(n, 8)+2)/4,
                  a=noise(1, 8), b=noise(1, 8), A_log=noise(8).float(), dt_bias=noise(8))
    return fields, noise


def run_prefix(prompt, ends, dp, invoke):
    """Two global key groups. TP16 owns one group per lane; TP8 owns two.
    Each transition has a fresh two-slot pool with one active slot.
    """
    n = len(prompt)
    if (dp not in (1, 2) or not ends or ends[-1] != n or any(type(x) is not int for x in ends)
            or any(a >= b for a, b in zip([0]+ends, ends))):
        raise ValueError('Invalid active prefix')
    x, noise = tensors(prompt)
    lanes = 2 // dp
    states = [torch.zeros(1, 4*dp, 128, 128, dtype=torch.bfloat16) for _ in range(lanes)]
    outputs, committed = [], {}
    start = 0
    for end in ends + [n+1]:
        decoding = end > n
        parts = []
        for lane in range(lanes):
            def shard(t):
                return t.chunk(lanes, dim=1)[lane]
            args = {k: shard(x[k][start:end]).unsqueeze(0) for k in ('q','k','v')}
            args.update(state=states[lane], cache_indices=torch.tensor([1], dtype=torch.int32),
                        query_start_loc=torch.tensor([0, end-start], dtype=torch.int32))
            if decoding:
                args.update(a=shard(x['a']), b=shard(x['b']), A_log=x['A_log'].chunk(lanes)[lane],
                            dt_bias=x['dt_bias'].chunk(lanes)[lane])
            else:
                args.update(g=shard(x['g'][start:end]).unsqueeze(0), beta=shard(x['beta'][start:end]).unsqueeze(0))
            result = invoke('decode' if decoding else 'extend', args)
            states[lane] = result['state']
            parts.append(result['output'][0])
        outputs.append(torch.cat(parts, 1))
        committed[end] = torch.cat(states, 1)
        start = end
    # Independent GQA control; one global KV head replicated on TP16.
    from decode_page_table import allocated_pages
    table = allocated_pages([n+1], 64, 1)
    shape = (int(table.max())+1, 64, 1, 256)
    q, k, v = (noise(*s).to(torch.float8_e4m3fn) for s in ((1,4,256), shape, shape))
    gqa = []
    for part in q.chunk(lanes, 1):
        y = invoke('fa3', dict(q=part, k_cache=k, v_cache=v, page_table=table,
                   cache_seqlens=torch.tensor([n+1], dtype=torch.int32), cu_seqlens_q=torch.tensor([0,1], dtype=torch.int32)))
        gqa.append(y['output'])
    return dict(outputs=torch.cat(outputs), states=committed, gqa=torch.cat(gqa, 1))
