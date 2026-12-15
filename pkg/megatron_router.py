"""Execute the archived 122B training router with its device GEMM bound to CPU."""
from contextlib import contextmanager
from unittest.mock import patch

import torch


def training_router(width, experts, topk, groups, dtype=torch.bfloat16):
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.moe.router import TopKRouter

    cfg = TransformerConfig(num_layers=1, hidden_size=width, num_attention_heads=1,
                            params_dtype=dtype, add_bias_linear=False, num_moe_experts=experts,
                            moe_router_dtype="fp32", moe_router_topk=topk, moe_router_score_function="softmax",
                            moe_aux_loss_coeff=0.0, calculate_per_token_loss=True)
    return TopKRouter(cfg, groups)


@contextmanager
def cpu_router():
    from megatron.core.transformer.moe import moe_utils, router

    class TorchDevice:
        class cuda:
            current_device = staticmethod(lambda: "cpu")

        def __getattr__(self, name):
            return getattr(torch, name)

    with patch.object(router, "torch", TorchDevice()), \
            patch.object(moe_utils, "te_general_gemm", None):
        yield


def synthetic_router_inputs(layer, rank, hidden, experts, dtype, seed=122):
    generator = torch.Generator().manual_seed(seed + layer)
    weight = torch.randn((experts, hidden), generator=generator, dtype=dtype)
    weight *= hidden ** -0.5
    generator.manual_seed(seed + (layer*8 + rank)*97)
    x = torch.randn(512, 1, hidden, generator=generator, dtype=dtype)
    return weight, x


def router_token_indices(layer, rank, microbatch, rows, seed=122):
    generator = torch.Generator().manual_seed(seed + 8191*layer + 257*microbatch + rank)
    return torch.randint(512, (rows,), generator=generator)


def synthetic_route_lookup(router, manager, rank, rows, *, seed=122):
    """Numerical router workload with repeated BF16 hidden vectors and per-batch token order."""
    from functools import lru_cache
    from torch.func import functional_call

    @lru_cache(maxsize=1)
    def templates(layer):
        experts, hidden = router.weight.shape
        weight, x = synthetic_router_inputs(layer, rank, hidden, experts, router.weight.dtype, seed)
        with torch.no_grad():
            probs, _ = functional_call(router, {"weight": weight}, (x,))
        return probs.topk(manager.router_topk, dim=-1).indices

    def lookup(layer, microbatch):
        return templates(layer)[router_token_indices(layer, rank, microbatch, rows, seed)]

    return lookup
