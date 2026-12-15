# Task: expert placement for a co-located RL rollout + training MoE job

Write `before_train` (and optionally `before_rollout_chunk`) in `solution.py`. Run `python3 evaluate.py` (add `--profile` for a per-kernel / per-GPU table and `trace.json`).

## Hardware (datasheet level)
- 2 nodes × 4 GPUs. NVLink inside a node (≈ 143 GB/s per GPU per direction), one 200 Gb/s RoCE NIC per GPU across nodes. All-to-all and send/recv contend on the links they use.
- Strict HBM accounting; each GPU has `spare_bytes` (6 GiB) beyond its base share of expert weights.
- Timings come from measurements on real GPUs (Megatron-style MoE layers, FlashAttention).

## Model and job
12 MoE layers × 64 experts, each expert 128 MiB of weights, initially 8 experts per GPU per layer. One RL step = rollout (3 decode chunks, all-to-all + expert kernels, no backward) followed by one training step (forward over layers 0..11, backward 11..0: attention, token dispatch all-to-all, expert compute, combine, and the reverse in backward). The token-to-expert routing counts of the training batch are known before training starts (they were produced by the rollout).

## Interface
`before_train(counts, owner, spare_bytes, node_size) -> {"owner": array(L, E), "replicas": [dict per layer]}`
- `counts[r, l, e]`: tokens GPU `r` sends to expert `e` of layer `l` in the training batch.
- `owner[l, e]`: GPU holding expert `e` of layer `l`. Returning a different `owner` moves that expert's weights and optimizer state (~3× weight size) before training (all-to-all over NVLink / RoCE; the receiving GPU needs transient HBM room).
- `replicas[l] = {e: [gpu, ...]}`: extra bf16 weight-only copies (1× weight size) of expert `e` on GPUs of the **same node** as its owner, for layer `l` of this training step only. They are copied over NVLink into one of two scratch slots per GPU while earlier layers run; tokens of that node are split between the copies; their weight gradients are summed with an all-reduce in backward. Copies to another node are rejected.
- Optional `before_rollout_chunk(chunk_idx, prev_counts, owner, spare_bytes)` may return a new `owner` before decode chunks 1 and 2 (weights + optimizer state move with the same costs).
- Note: your planner's real Python CPU execution time is measured and charged directly to the simulated timeline, so keep planning fast.

## Metric
Minimise total time of the RL step (rollout + weight moves + training) in ms.
