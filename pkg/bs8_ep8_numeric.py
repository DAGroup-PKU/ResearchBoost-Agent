"""CPU semantics for the rank assignment region of the archived fused EP8 kernel.

Inputs use eight rank-local weight banks, 64 primary experts each, optional
replicas, and ten routes per token. Hidden and expert widths can be reduced
independently of routing geometry. Accumulation uses float32 on BF16 operands.
"""
import torch
from torch.nn import functional as F


def bf16(value):
    return value.to(torch.bfloat16).float()


def local_contributions(x, top_ids, probabilities, labels, decisions, w13, w2, shared):
    """Execute routed and rank-local shared experts into one float32 partial."""
    shared_gu, shared_down, shared_gate = shared
    gate, up = bf16(x @ shared_gu.T).chunk(2, dim=-1)
    out = (bf16(F.silu(gate) * up) @ shared_down.T) * torch.sigmoid(x @ shared_gate)[:, None]
    for slot, expected_count in decisions.items():
        expert = labels[slot]
        token, choice = torch.where(top_ids == expert)
        if len(token) != expected_count:
            raise ValueError("Physical slot received a different number of token contributions")
        pairs = bf16(x[token] @ w13[slot].T)
        hidden = bf16(F.silu(pairs[:, 0::2]) * pairs[:, 1::2])
        out.index_add_(0, token, (hidden @ w2[slot].T) * probabilities[token, choice, None])
    return out


def logical_output(x, top_ids, probabilities, w13, w2, shared):
    """Token-major oracle backed by logical weights, independent of residency or assignment."""
    rows = []
    for token, ids, weights in zip(x, top_ids, probabilities, strict=True):
        gate = bf16(torch.einsum("eih,h->ei", w13[ids, 0::2], token))
        up = bf16(torch.einsum("eih,h->ei", w13[ids, 1::2], token))
        values = torch.einsum("ehi,ei->eh", w2[ids], bf16(F.silu(gate) * up))
        result = weights @ values
        for gu, down, gate_weight in shared:
            gate, up = bf16(gu @ token).chunk(2)
            result += (down @ bf16(F.silu(gate) * up)) * torch.sigmoid(gate_weight @ token)
        rows.append(result)
    return torch.stack(rows)
