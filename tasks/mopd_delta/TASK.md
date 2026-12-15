# Task: online scheduler for a multi-model scoring cluster

Write `ExpertScheduler` in `solution.py`. Run `python3 evaluate.py` (add `--profile` for a per-kernel / per-GPU table and `trace.json`).

## Hardware (datasheet level)
- 2 nodes × 4 GPUs, 140 GiB HBM per GPU. A shared base model takes 100 GiB; each GPU has room for 2 scoring models (16 GiB each).
- HBM ≈ 2.5 TB/s. NVLink inside a node ≈ 143 GB/s per GPU per direction; one 200 Gb/s RoCE NIC per GPU across nodes.
- PCIe H2D per GPU; node-shared host pinned memory pool with room for 6 model deltas per GPU (foreground SSD reads also populate host memory, and any GPU on a node can share an in-flight read).
- Each node has a local checkpoint SSD array shared by its 4 GPUs (all reads on a node contend for it).
- All transfers contend on the links they use. Timings come from measurements on real GPUs. Scheduler CPU wall time is also charged to the simulated timeline.

## Models and data
There are 32 scoring models. Each is stored on the checkpoint SSD as a compressed delta against the base model (sizes differ per model, given in `state["delta_bytes"]`). A delta must be decompressed in HBM (full 16 GiB, using GPU compute/HBM) before use; a GPU can also copy a full model from another GPU of its node that holds it. Requests (scoring jobs for one model, 1536–3072 tokens) arrive online in groups; a group is released when all its requests are scored and all earlier groups are released (FIFO). Scoring runs 24 layers; when the model is not yet resident, loading of later layers overlaps the scoring of earlier ones.

## Interface
`ExpertScheduler(n_ranks, node_size, n_experts, k_hbm, k_dram, expert_bytes, delta_bytes)`; `step(state) -> dict` is called whenever a GPU becomes idle (`state["active_rank"]`).
`state`: `now_ms`, `active_rank`, `rank_free_ms` (time until each GPU is idle), `queue_lens` (per model), `fifo_head`, `fifo_head_experts` (models with unscored requests of the oldest unreleased group), `hbm` (models resident per GPU), `dram` (deltas ready in host memory per GPU), `dram_inflight` (deltas being read into host memory), `delta_bytes`, `done_cnt`.
Return:
- `"targets"`: model per GPU; the idle GPU scores up to 8 queued requests of its target (loading it first if needed, from whatever source holds it),
- `"stage_dram"`: per GPU, models whose delta should be read from the node SSD into that GPU's host memory in the background,
- `"prefetch_hbm"`: per GPU, an optional model to load into the GPU's second HBM slot in the background while it scores.

## Metric
Minimise `0.4 * makespan_ms + 0.4 * mean_group_release_ms + 0.2 * p99_request_latency_ms`.
