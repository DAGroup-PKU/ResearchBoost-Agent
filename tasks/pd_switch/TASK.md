# Task: online scheduler for an agentic multi-turn rollout cluster

Write `Scheduler` in `solution.py`. Run `python3 evaluate.py` (add `--profile` for a per-kernel / per-GPU table and `trace.json`).

## Hardware (datasheet level)
- 2 nodes × 4 GPUs, 140 GiB HBM per GPU (model weights take 70 GiB), HBM ≈ 2.5 TB/s.
- Inside a node: NVLink, ≈ 143 GB/s per GPU per direction. Across nodes: one 200 Gb/s RoCE NIC per GPU (≈ 25 GB/s).
- PCIe to host memory per GPU (H2D / D2H), shared host-side bandwidth per socket.
- All transfers contend on the links they use. Timings of all kernels come from measurements on real GPUs. Scheduler CPU wall time is also charged to the simulated timeline.

## Workload
Trajectories arrive online in prompt groups. Each trajectory has one or more turns: prefill a prompt, decode a response, and (except for the last turn) wait for a tool call, after which the next turn is prefilled on top of the existing KV cache. While a trajectory waits for a tool, its KV cache lives in host memory and is copied back before its next prefill. A group is released when all its trajectories are done and all earlier groups have been released (FIFO).

## Instance configurations (per GPU)
- `"P"`: runs prefill (chunked, up to 8192 tokens per step, eager mode). Finished prefills are sent to a decode GPU over NVLink / RoCE.
- `"D"`: decode, up to 32 concurrent trajectories, CUDA-graph mode.
- `"F"`: decode with speculative decoding (small draft model + batched verify), up to 4 concurrent trajectories.
- Changing a GPU's configuration has real costs: leaving decode moves its live KV caches to other decode GPUs; entering decode captures CUDA graphs; KV memory is reorganised. A GPU changes configuration only when it is idle.

## Interface
`Scheduler(n_ranks, node_size, max_d_conc, max_f_conc, hbm_kv_tokens)`; `step(state) -> dict` is called whenever a GPU becomes idle.
`state` (only what an online system can observe at `now_ms`): `now_ms`, `roles`, `rank_kv`, `rank_conc`, `prefill_q_len`, `prefill_q_tokens`, `fifo_head`, `n_groups`, and `active`: per live trajectory `tid, gid, phase, rank, kv_tok, turn_idx, p_rem, d_generated`, plus noisy estimates `est_turns_left, est_d, est_d_rem, est_tool_ms`, and `tool_rem_ms`, `group_rem`. The true remaining decode length is not observable.
Return any of:
- `"roles"`: list of `"P"`/`"D"`/`"F"` per GPU (desired configuration),
- `"route_fast"`: trajectory ids that should preferably be placed on `"F"` GPUs after their prefill,
- `"migrate_kv"`: list of `(tid, dst_rank)` to move a decoding trajectory's KV cache to another decode GPU (applied when its current GPU is idle).

## Metric
Minimise `0.5 * makespan_ms + 0.5 * mean_group_release_ms`.
