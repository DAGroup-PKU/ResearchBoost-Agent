# 04 — `NPUGraph` / `ACLGraph` Capture, Offload Leaks & Eliminating Hidden Recompute

## 1. Full-Model `NPUGraph` Decode Capture (With HCCL Inside Graph)
After fusing MoE/GDN/QSA ops, eager Python + ACL dispatch across 48 layers costs `~80–100 ms/step`. Capture the entire decode step into `torch.npu.NPUGraph`:
- **Static Buffers**: Allocate fixed-shape device tensors (`pos_buf_i32`, `blk_buf`, static KV cache `[B, Hkv, max_len, D]`, static attention mask `[B, 1, 1, max_len]`).
- **Graph-Safe Cache Updates**: Replace dynamic slicing `cache[:, :, pos:pos+1] = k` with `cache.index_copy_(2, pos_buf, k)` so tensor shapes/pointers never change across replays.
- **HCCL Inside Graph**: Set `HCCL_OP_EXPANSION_MODE=AIV` (and tune `HCCL_BUFFSIZE=16` for low-latency decode) and run warmups on the capture stream before `with torch.npu.graph(g):`.
- **Verified Impact**: Flash-Next 176.7B `bs=8` Decode `56.34 → 16.54 ms/tok` (**`3.41×`**); 64K Decode `B=1` `131.5 → 39.6 ms` (**`3.32×`**); vLLM `ACLGraph` decode is **`0.000000` bitwise exact** on 7.80M RL tokens.

## 2. Fixing Colocated RL `NPUGraph` / `ACLGraph` Offload Leaks
When colocating vLLM/SGLang rollout and training on the same NPUs, offloading and reloading graph-captured buffers can leak **`+18.7 GiB/cycle`** in HBM:
- **Fix**: Release underlying graph/KV storages explicitly with `tensor.untyped_storage().resize_(0)` during offload and use **lazy `ACLGraph` capture** (capturing only the active batch buckets `[8, 4, 2, 1]` on first decode, costing `~0.06 GiB` and 4–6 s).
- **Verified Impact**: Full 64-NPU 256K RL ran with **`0 MB` HBM drift** across training steps (`44,303 MB -> 44,303 MB`).

## 3. Eliminate Hidden Backward Recompute
Always profile backward stages separately from forward:
- Example (`fla` `ChunkGatedDeltaRuleFunction.backward`): Recomputed the entire `fwd_h` recurrence a second time, accounting for **48.1%** of 256K Actor GDN runtime.
- **Fix**: Guard one-shot `(h, v_new, w)` forward→backward caches with `torch.is_grad_enabled()` + object-identity checks (safe with activation checkpointing), combined with `M=64 NPUGraph` + BF16 outer buffers → **`3.88×`** speedup (`9,972 → 2,567 ms` on CANN 8.5.1), **`-4.39 GiB` HBM**, and **`max_abs = 0.0` (N0 bitwise exact)**.

## 4. Incremental State Caching for Long Context (64K+)
Never recompute full-history derived tensors on every decode step:
- In QSA 64K, caching compressed `block_keys [B, max_blocks, 128]` (already pooled, RMSNormed, and RoPEd) turns decode indexer prep from `O(L)` (16,384 blocks/step) into `O(1)` (1 block every 4 tokens).
- Watch out for non-contiguous KV cache slices (`cache[:, :, :kv_len, :]`) triggering hidden multi-GB copies on NPU.
