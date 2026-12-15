"""Tensor reference for the archived sharded sampler's two CUDA extension calls."""
import torch


class ShardedSamplerReference:
    @staticmethod
    def sharded_local_softmax_topk(logits, temperatures, packed, valid, offset, k):
        width = (packed.shape[1] - 2) // 2
        scores = logits[:, :valid].float() / temperatures.reshape(-1, 1).clamp_min(1e-6)
        packed.fill_(-torch.inf)
        packed[:, 1].zero_()
        packed[:, 2 + width:].view(torch.int32).fill_(torch.iinfo(torch.int32).max)
        if valid:
            maximum = scores.amax(dim=1)
            packed[:, 0] = maximum
            packed[:, 1] = (scores - maximum[:, None]).exp().sum(dim=1)
            n = min(valid, k)
            columns = scores.argsort(dim=1, descending=True, stable=True)[:, :n]
            packed[:, 2:2+n] = scores.gather(1, columns)
            packed[:, 2+width:2+width+n].view(torch.int32).copy_(columns + offset)

    @staticmethod
    def sharded_global_merge_sample(gathered, uniform, ks, ps, tokens, logprobs, batch, tp, k):
        width = (gathered.shape[-1] - 2) // 2
        shards = gathered.transpose(0, 1)
        lse = torch.logsumexp(shards[:, :, 0] + shards[:, :, 1].log(), dim=1)
        values = shards[:, :, 2:2+k].reshape(batch, tp*k)
        ids = shards[:, :, 2+width:2+width+k].view(torch.int32).reshape(batch, tp*k)
        # Shards are in vocabulary order. Stable sort preserves the lowest ID for ties.
        order = values.argsort(dim=1, descending=True, stable=True)[:, :k]
        sorted_values = values.gather(1, order)
        probs = (sorted_values - lse[:, None]).exp()
        cols = torch.arange(k, device=gathered.device)
        active = cols < ks.reshape(-1, 1).clamp(1, k)
        cumulative = (probs * active).cumsum(dim=1)
        cut = (ps.reshape(-1) * cumulative[:, -1])[:, None]
        last = (cumulative < cut).sum(dim=1).minimum(active.sum(dim=1) - 1)
        mass = cumulative.gather(1, last[:, None])
        chosen = (cumulative <= uniform[:, None] * mass).sum(dim=1).minimum(last)[:, None]
        tokens.copy_(ids.gather(1, order).gather(1, chosen).flatten())
        if logprobs is not None:
            logprobs.copy_(sorted_values.gather(1, chosen).flatten() - lse)
