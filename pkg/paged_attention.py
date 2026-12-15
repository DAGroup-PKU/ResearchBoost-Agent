"""CPU numerical reference for a single decode query over a paged grouped-query KV cache."""
import torch


def decode(q, k_cache, v_cache, page_table, lengths, scale=None):
    batch, q_heads, dim = q.shape
    _, page_size, kv_heads, _ = k_cache.shape
    if q_heads % kv_heads or len(lengths) != batch:
        raise ValueError("Incompatible query groups or sequence lengths")
    output = []
    for row, length in enumerate(lengths.tolist()):
        if length < 1 or length > page_table.shape[1] * page_size:
            raise ValueError("Invalid active sequence length")
        pages = page_table[row, :(length + page_size - 1) // page_size].long()
        if torch.any(pages < 0) or torch.any(pages >= len(k_cache)):
            raise ValueError("Invalid active KV page")
        def expand(cache):
            # Index the byte representation for CPU builds without FP8 indexing kernels.
            block = cache.view(torch.uint8) if cache.element_size() == 1 else cache
            selected = block.index_select(0, pages).view(cache.dtype)
            return selected.flatten(0, 1)[:length].float().repeat_interleave(q_heads // kv_heads, dim=1)
        scores = torch.einsum("hd,thd->ht", q[row].float(), expand(k_cache)) * (dim**-0.5 if scale is None else scale)
        output.append(torch.einsum("ht,thv->hv", scores.softmax(-1), expand(v_cache)))
    return torch.stack(output)
