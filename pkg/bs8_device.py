"""Fixed BS8 device binding. Importable unchanged by native SGLang and CPU replay."""
from functools import lru_cache
from hashlib import sha256
import importlib.util
import os
from pathlib import Path


def port_rows(rank, n):
    """Physical addressing of the optional device ports, not logical owners."""
    if type(rank) is not int or type(n) is not int or not (0 <= rank < 8 and 0 <= n <= 32):
        raise ValueError('Invalid device port')
    return [64*((rank-1-j%7)%8)+j for j in range(n)]


@lru_cache(maxsize=1)
def backend():
    # Same flat, operator-owned archive as gpu_unit/decode_ep8_backup.py. Never
    # import an implementation from the submitted tree or overwrite its files.
    directory = Path(os.environ['BS8_DEVICE_DIR']).resolve(strict=True)
    spec = importlib.util.spec_from_file_location('fixed_moe', directory/'hopper_bf16_moe_smallm.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    jit = module.load_jit

    def load(name, *args, cuda_files, **kwargs):
        paths = [directory/Path(f).name for f in cuda_files]
        digest = sha256(b''.join(path.read_bytes() for path in paths)).hexdigest()[:16]
        return jit(name+'_'+digest, *args, cuda_files=list(map(str, paths)), **kwargs)
    module.load_jit = load
    return module


def bind(block, rank, slots, launch):
    """Use the full device op for supported decode only. Leave all other paths intact."""
    original = block.forward
    up, down = slots or (None, None)
    if block.reduce_results or block.enable_shared_expert_fusion or block.shared_expert is None:
        raise ValueError('Expected native rank-local partial with a shared expert')

    def forward(hidden_states, forward_batch=None, defer_finalize=False):
        if (defer_finalize or forward_batch is None or not forward_batch.forward_mode.is_decode()
                or tuple(hidden_states.shape) != (8, 4096) or forward_batch.can_run_tbo):
            return original(hidden_states, forward_batch, defer_finalize=defer_finalize)
        if not block.experts.quant_method.w13_swiglu_interleaved:
            raise ValueError('Invalid fixed operator layout')
        args = (hidden_states, block.gate.weight, block.experts.w13_weight, block.experts.w2_weight,
                block.shared_expert.gate_up_proj.weight, block.shared_expert.down_proj.weight,
                block.shared_expert_gate.weight.squeeze(0), rank*64, (rank+1)*64)
        return launch(*args, num_token_non_padded=None, skip_cast=False, nvls_direct_push=False,
                      w13_backup=up, w2_backup=down)
    return forward


def install(block, *slots):
    """Bind the immutable device op to resident weight tensors at graph setup."""
    from sglang.srt.runtime_context import get_parallel
    if block.gate.weight.device.type == 'meta':
        # The collector binds the immutable dispatch via Replay.bind after
        # preparation, using independently reconstructed weight provenance.
        return
    parallel = get_parallel()
    if parallel.moe_ep_size != 8 or parallel.tp_size != 8:
        raise ValueError('Expected TP8 EP8')
    block.forward = bind(block, parallel.moe_ep_rank, slots, backend().hopper_bf16_full_moe_ep8)


def physical_topk(scores, k):
    """Physical rows only: never use the checkpoint order to resolve device ties."""
    return scores.argsort(dim=-1, descending=True, stable=True)[..., :k]


class Replay:
    def __init__(self, records):
        from ep8_native_policy import NativeEP8Policy
        import torch
        self.records = records
        self.order = torch.tensor([[g for record in records for g in record['layers'][i][:64]]
                                   for i in range(60)], dtype=torch.long, device='cpu')
        self.inverse = self.order.argsort(dim=-1)
        if not torch.equal(self.order.gather(1, self.inverse), torch.arange(512, device='cpu').expand(60, -1)):
            raise ValueError('Non-bijective physical router')
        self.policy = None
        if 'ep8' in records[0]['backends']:
            self.policy = NativeEP8Policy(Path(os.environ['BS8_DEVICE_DIR'])/'hopper_bf16_moe_ep8_h4096.cuh')

    def bind(self, stack, block, layer, rank, logits, calls, observe, observe_weights):
        import torch
        from unittest.mock import patch
        from sglang_ep8_launch import dispatch
        if self.records[rank]['backends'][layer] != 'ep8':
            return
        order = [g for row in self.records for g in row['layers'][layer][:64]]
        physical = {g: idx for idx, g in enumerate(order)}
        banks = [[physical[g] for g in row['layers'][layer]] for row in self.records]
        n = len(banks[rank])-64
        slots = tuple(w.new_empty((n, *w.shape[1:])) for w in (
            block.experts.w13_weight, block.experts.w2_weight)) if n else ()

        def launch(*args, **kwargs):
            scores = logits(layer, 8, 512).to(torch.bfloat16)
            ids = physical_topk(scores, 10)
            counts = self.policy.assign(ids.tolist(), banks)[rank]
            if len(counts) > 64:
                raise ValueError('Active metadata overflow')
            owner = {banks[rank][slot]: slot for slot in counts}
            observe(layer, [[owner.get(i, -1) for i in row] for row in ids.tolist()])
            observe_weights(layer, scores.float().gather(1, ids).softmax(-1).tolist())
            output, variant = dispatch(backend(), args, kwargs, None)
            calls.append(('ep8_fused', layer, (n, 8, counts, variant)))
            return output
        stack.enter_context(patch.object(block, 'forward', bind(block, rank, slots, launch)))
