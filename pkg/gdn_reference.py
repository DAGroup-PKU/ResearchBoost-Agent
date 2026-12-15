"""Single-token Gated DeltaNet recurrence for a pretransposed BF16 state pool."""
import torch
import torch.nn.functional as F


def decode(q, k, v, a, b, *, A_log, dt_bias, ssm_states, cache_indices, query_start_loc=None):
    rows, key_heads, key_dim = q.shape[1:]
    value_heads = v.shape[2]
    if q.shape[0] != 1 or value_heads % key_heads or len(cache_indices) != rows:
        raise ValueError("Expected single-token rows and integer value-head groups")
    slots = cache_indices.long()
    if torch.any(slots < 0) or torch.any(slots >= len(ssm_states)) or len(slots.unique()) != rows:
        raise ValueError("Active rows require distinct valid state slots")
    copies = value_heads // key_heads
    query = F.normalize(q[0].float(), dim=-1).repeat_interleave(copies, dim=1) / key_dim**0.5
    key = F.normalize(k[0].float(), dim=-1).repeat_interleave(copies, dim=1)
    decay = torch.exp(-torch.exp(A_log.float()) * F.softplus(a.reshape(rows, value_heads).float() + dt_bias.float()))
    state = ssm_states[slots].float() * decay[..., None, None]
    predicted = (state @ key.unsqueeze(-1)).squeeze(-1)
    update = (v[0].float() - predicted) * torch.sigmoid(b.reshape(rows, value_heads).float())[..., None]
    state += update.unsqueeze(-1) * key.unsqueeze(-2)
    ssm_states[slots] = state.to(ssm_states.dtype)
    return (state @ query.unsqueeze(-1)).squeeze(-1).unsqueeze(0).to(v.dtype)
