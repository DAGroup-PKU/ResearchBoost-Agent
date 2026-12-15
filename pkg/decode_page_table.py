"""Request page tables for a synthetic prefill followed by synchronized decode steps."""
import torch


def allocated_pages(lengths, page_size, steps):
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator

    if page_size <= 0 or steps < 0 or not lengths or min(lengths) <= steps:
        raise ValueError("Each request requires a positive prefill")
    blocks = [(n + page_size - 1) // page_size for n in lengths]
    args = dict(size=sum(blocks)*page_size, dtype=torch.bfloat16, device="cpu", kvcache=None, need_sort=False)
    pool = TokenToKVPoolAllocator(**args) if page_size == 1 else PagedTokenToKVPoolAllocator(page_size=page_size, **args)
    table = torch.zeros((len(lengths), max(blocks)), dtype=torch.int32)
    offsets = [0] * len(lengths)

    def extend(row, pages):
        ids = pool.alloc(pages * page_size)
        if ids is None:
            raise RuntimeError("Original allocator exhausted the calculated page budget")
        start = offsets[row]
        table[row, start:start+pages] = ids[::page_size] // page_size
        offsets[row] += pages

    for row, n in enumerate(lengths):
        extend(row, (n - steps + page_size - 1) // page_size)
    for step in range(steps):
        for row, n in enumerate(lengths):
            if (n - steps + step) % page_size == 0:
                extend(row, 1)
    if offsets != blocks or pool.available_size() != 0:
        raise ValueError("Incomplete physical page map")
    return table


def page_geometry(table, lengths, page):
    """Count discontinuities among only the physical blocks a query will read."""
    ends = (torch.as_tensor(lengths, device="cpu") + page - 1) // page
    adjacent = torch.arange(1, table.shape[1], device="cpu")[None, :] < ends[:, None]
    jumps = (table[:, 1:] != table[:, :-1] + 1) & adjacent
    return page, int(ends.sum()), int(jumps.sum())
