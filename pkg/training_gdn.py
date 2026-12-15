"""Differentiable CPU reference for a packed, grouped-value-head Gated DeltaNet sequence."""
import torch
import torch.nn.functional as F
import torch.distributed as dist


class GatherShards(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local, group):
        ctx.group = group
        gathered = [torch.empty_like(local) for _ in range(group.size())]
        dist.all_gather(gathered, local.contiguous(), group=group)
        return tuple(gathered)

    @staticmethod
    def backward(ctx, *grads):
        # Sum all consumers' contributions directly in the owning subgroup.
        result = torch.empty_like(grads[0], memory_format=torch.contiguous_format)
        dist.reduce_scatter_tensor(result, torch.cat(grads).contiguous(), group=ctx.group)
        return result, None


def recurrence(q, k, v, a, b, A_log, dt_bias, boundaries):
    if q.shape != k.shape or q.shape[0] != 1 or v.shape[:2] != q.shape[:2]:
        raise ValueError("Expected a flattened packed batch")
    key_heads, key_dim = q.shape[-2:]
    value_heads, value_dim = v.shape[-2:]
    if value_heads % key_heads or boundaries[0] != 0 or boundaries[-1] != q.shape[1]:
        raise ValueError("Invalid head grouping or sequence boundaries")
    if any(end < begin for begin, end in zip(boundaries, boundaries[1:])):
        raise ValueError("Packed sequence offsets must be nondecreasing")
    copies = value_heads // key_heads
    def normalize(x):
        x = x.float()
        return (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(copies, dim=2)
    query, key = normalize(q)[0] * key_dim**-0.5, normalize(k)[0]
    if A_log is None and dt_bias is None:
        decay, beta = a[0].float().exp(), b[0].float()
    else:
        decay = (-A_log.float().exp() * F.softplus(a[0].float() + dt_bias.float())).exp()
        beta = b[0].float().sigmoid()
    outputs = []
    for start, end in zip(boundaries, boundaries[1:]):
        state = q.new_zeros(value_heads, key_dim, value_dim, dtype=torch.float32)
        for t in range(start, end):
            state = state * decay[t, :, None, None]
            residual = v[0, t].float() - (key[t, :, None, :] @ state).squeeze(-2)
            state = state + key[t, :, :, None] * (beta[t, :, None] * residual)[:, None, :]
            outputs.append((query[t, :, None, :] @ state).squeeze(-2))
    return torch.stack(outputs)[None].to(v.dtype) if outputs else v[:, :0]


def cp_recurrence(q, k, v, g, beta, A_log, dt_bias, context):
    """Numerical CP oracle. Exchange each rank's affine recurrence summary for its final sequence."""
    group, ends = context
    rank, rows = group.rank(), q.shape[1]
    start = rank * rows
    key_dim, value_dim = q.shape[-1], v.shape[-1]
    heads = v.shape[2]
    copies = heads // k.shape[2]
    def normalize(x):
        x = x[0].float()
        return (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(copies,dim=1)
    query, key = normalize(q)*key_dim**-0.5, normalize(k)
    decay = (-A_log.float().exp() * F.softplus(g[0].float() + dt_bias.float())).exp()
    update = beta[0].float().sigmoid()
    eye = torch.eye(key_dim, device=q.device).expand(heads,-1,-1)
    zero = v.new_zeros(heads,key_dim,value_dim,dtype=torch.float32)
    transform, bias = eye, zero
    cuts = set(ends[:-1])
    for t in range(rows):
        if start+t in cuts:
            transform, bias = torch.zeros_like(eye), zero
        kt = key[t,:,:,None]
        step = decay[t,:,None,None] * (eye - update[t,:,None,None] * (kt @ kt.transpose(1,2)))
        transform = step @ transform
        bias = step @ bias + update[t,:,None,None] * kt * v[0,t,:,None,:].float()
    summary = torch.cat((bias,transform),dim=-1)
    gathered = GatherShards.apply(summary, group)
    # Keep the collectives in every rank's backward graph, including ranks at a sequence boundary.
    state = zero + sum(item.flatten()[0]*0 for item in gathered)
    for predecessor in gathered[:rank]:
        bias, transform = predecessor.split((value_dim,key_dim),dim=-1)
        state = bias + transform @ state
    outputs = []
    for t in range(rows):
        if start+t in cuts:
            state = state * 0
        state = state * decay[t,:,None,None]
        kt = key[t,:,:,None]
        residual = v[0,t].float() - (kt.transpose(1,2) @ state).squeeze(1)
        state = state + kt * (update[t,:,None] * residual)[:,None,:]
        outputs.append((query[t,:,None,:] @ state).squeeze(1))
    return torch.stack(outputs)[None].to(v.dtype)


def causal_conv(x, weight, activation, ends, group=None):
    """Depthwise causal filter with packed-sequence resets and a differentiable left halo."""
    rows, taps = x.shape[1], weight.shape[-1]
    prior = 0 if group is None else rows * group.rank()
    span = min(rows,taps-1)
    prefix = x[:, :0]
    if group is not None and span:
        tails = GatherShards.apply(x[:, -span:].contiguous(), group)
        prefix = torch.cat((prefix,*tails[:group.rank()]),dim=1)[:, -(taps-1):]
        # Gloo's backward collective also runs on ranks that need no preceding tokens.
        x = x + sum(tail.flatten()[0]*0 for tail in tails)
    begin = prior - prefix.shape[1]
    history = torch.cat((prefix,x),dim=1)
    result = []
    for lo,hi in zip(ends,ends[1:]):
        left,right = max(prior,lo), min(prior+rows,hi)
        if left >= right:
            continue
        src = max(begin,lo,left-taps+1)
        piece = history[:,src-begin:right-begin].transpose(1,2)
        piece = F.pad(piece,(taps-1-(left-src),0))
        result.append(F.conv1d(piece,weight[:,None],groups=len(weight)).transpose(1,2))
    out = torch.cat(result,dim=1)
    if activation in ("silu","swish"):
        return F.silu(out)
    if activation is not None:
        raise ValueError(f"Unsupported convolution activation {activation}")
    return out
