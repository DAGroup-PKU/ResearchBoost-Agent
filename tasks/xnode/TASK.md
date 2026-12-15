# Two nodes: 16 GPUs across fast intra-node NVLink and slow inter-node network

A 397B MoE model runs on 16 GPUs in two nodes: GPUs 0-7 share fast NVLink inside node 0, and 8-15 inside node 1; the two nodes are connected by a slower
inter-node network. Every layer runs attention and MoE across 12 layers. The baseline runs TP16 everywhere, doing two 16-GPU `all_reduce` calls per layer.

Workloads range from small-batch decode (`bs=128`, 1 MiB per collective) to large-batch long-KV decode (`bs=1024`, 8 MiB) and chunked prefill (`bs=4096`, 32 MiB).

What you can change:
- **DP2-Attention**: instead of `model.attention(l, x)` with a 16-GPU `all_reduce`, split the batch across the two nodes (node 0 takes the first half, node 1 the second)
  and call `model.attention_node(l, x_half)`. Its partial outputs only need an intra-node `all_reduce(..., group=node)`. Before MoE, gather the two nodes' rows
  (e.g. `all_gather`, or twin `isend`/`irecv` across nodes), and after MoE either `reduce_scatter` or `all_reduce`.
- **Two-batch overlap (TBO)**: `all_reduce`, `all_gather`, and `reduce_scatter` support `async_op=True` (call `.wait()` before using the buffer). You can split the batch
  into two micro-batches and overlap one micro-batch's communication with the other's compute. As on real GPUs, collectives occupy SMs (16 across nodes, 22-24 inside a node,
  1-2 for P2P swap), slowing concurrent GEMMs and waiting for running kernels — so TBO helps on large attention-heavy batches and hurts on small batches.
- **Per-case choice**: nothing requires using the same strategy for every batch size. Kernels of one GPU cannot run concurrently, so keep them on one stream.

Edit `solution.py`: `decode_step()` runs on every GPU.

Goal: the lowest total step time over all cases. All 16 GPUs must end with the correct result.
