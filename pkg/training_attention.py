"""Numerical causal grouped-query attention for packed Megatron THD context shards."""
import torch
import torch.distributed as dist


class Rotate(torch.autograd.Function):
    """Shift a block one rank forward. Its adjoint shifts gradients one rank back."""
    @staticmethod
    def forward(ctx, tensor, group, step):
        ctx.group, ctx.step = group, step
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        dest = dist.get_global_rank(group, (rank + step) % size)
        src = dist.get_global_rank(group, (rank - step) % size)
        out = torch.empty_like(tensor, memory_format=torch.contiguous_format)
        requests = dist.batch_isend_irecv([
            dist.P2POp(dist.isend, tensor.contiguous(), dest, group),
            dist.P2POp(dist.irecv, out, src, group),
        ])
        for request in requests:
            request.wait()
        return out

    @staticmethod
    def backward(ctx, grad):
        return Rotate.apply(grad, ctx.group, -ctx.step), None, None


def zigzag_positions(ends, rank, size):
    chunks = []
    for left, right in zip(ends, ends[1:]):
        if right <= left or (right - left) % (2 * size):
            raise ValueError("Packed segment requires equal zigzag chunks")
        half = (right - left) // (2 * size)
        for i in (rank, 2 * size - rank - 1):
            chunks.append(torch.arange(left + i * half, left + (i + 1) * half))
    return torch.cat(chunks)


class GatherKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kv, group):
        ctx.group = group
        gathered = kv.new_empty((dist.get_world_size(group) * len(kv), *kv.shape[1:]))
        dist.all_gather_into_tensor(gathered, kv.contiguous(), group=group)
        return gathered.view(-1, *kv.shape)

    @staticmethod
    def backward(ctx, grad):
        local = torch.empty_like(grad[0], memory_format=torch.contiguous_format)
        dist.reduce_scatter_tensor(local, grad.contiguous().flatten(0, 1), group=ctx.group)
        return local, None


def packed_cp_attention(q, k, v, ends, group, scale=None, *, communication):
    """Compute causal GQA from zigzag shards using the selected CP communication primitive."""
    if communication not in ("p2p", "all_gather"):
        raise ValueError("Unsupported context-parallel communication")
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    if q.device.type != "cpu" or q.ndim != 3 or k.shape != v.shape or q.shape[1] % k.shape[1]:
        raise ValueError("Expected CPU THD queries and grouped keys/values")
    pos = zigzag_positions(ends, rank, size)
    if q.shape[0] != len(pos) or k.shape[0] != len(pos) or q.shape[-1] != k.shape[-1]:
        raise ValueError("Shard geometry disagrees with packed lengths")
    boundaries = torch.tensor(ends[1:-1])
    segments = torch.bucketize(pos, boundaries, right=True)
    kv = torch.stack((k, v))
    gathered = GatherKV.apply(kv, group) if communication == "all_gather" else None
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    query = q.transpose(0, 1).to(dtype)
    heads, rows, width = query.shape
    maximum = torch.full((heads, rows, 1), -torch.inf, dtype=dtype)
    denominator = torch.zeros_like(maximum)
    numerator = torch.zeros_like(query)
    for step in range(size):
        owner = (rank - step) % size if gathered is None else step
        if gathered is not None:
            kv = gathered[owner]
        positions = zigzag_positions(ends, owner, size)
        mask = ((segments[:, None] == torch.bucketize(positions, boundaries, right=True)) &
                (pos[:, None] >= positions))
        keys, values = kv.transpose(1, 2).repeat_interleave(heads // k.shape[1], dim=1).to(dtype).unbind()
        scores = (query @ keys.transpose(-1, -2)) * (width ** -0.5 if scale is None else scale)
        scores = scores.masked_fill(~mask, -torch.inf)
        updated = torch.maximum(maximum, scores.amax(dim=-1, keepdim=True)).detach()
        pivot = torch.where(updated.isfinite(), updated, 0)
        correction = (maximum - pivot).exp()
        weights = (scores - pivot).exp()
        numerator = numerator * correction + weights @ values
        denominator = denominator * correction + weights.sum(-1, keepdim=True)
        maximum = updated
        if gathered is None and step + 1 < size:
            kv = Rotate.apply(kv, group, 1)
    return (numerator / denominator).transpose(0, 1).to(q.dtype)


def packed_ring_attention(q, k, v, ends, group, scale=None):
    return packed_cp_attention(q, k, v, ends, group, scale, communication="p2p")
