# 04 — `NPUGraph` / `ACLGraph` Capture & Eliminating Hidden Recompute

## 1. Full-Model `NPUGraph` Decode Capture (With HCCL Inside Graph)
After fusing MoE/GDN/QSA ops, eager Python + ACL dispatch across 48 layers costs `~80–100 ms/step`. Capture the entire decode step into `torch.npu.NPUGraph`:
- **Static Buffers**: Allocate fixed-shape device tensors (`pos_buf_i32`, `blk_buf`, static KV cache `[B, Hkv, max_len, D]`, static attention mask `[B, 1, 1, max_len]`).
- **Graph-Safe Cache Updates**: Replace dynamic slicing `cache[:, :, pos:pos+1] = k` with `cache.index_copy_(2, pos_buf, k)` so tensor shapes/pointers never change across replays.
- **HCCL Inside Graph**: Supported on CANN `8.2.RC1` when `HCCL_OP_EXPANSION_MODE=AIV` and warmups run on the capture stream before `with torch.npu.graph(g):`.
- **Verified Impact**: Flash-Next 176.7B Decode `B=1` `108 ms → 31.4 ms` (`3.4×` on top of R3, **`16.1×`** total); 64K Decode `B=1` `131.5 → 40.0 ms` (**`3.29×`**); vLLM `ACLGraph` decode is **`0.000000` bitwise exact** on 33,020 tokens.

## 2. Eliminate Hidden Backward Recompute
Always profile backward stages separately from forward:
- Example (`fla` `ChunkGatedDeltaRuleFunction.backward`): Recomputed the entire `fwd_h` recurrence a second time, accounting for **48.1%** of 256K Actor GDN runtime.
- **Fix**: Cache `(h, v_new, w)` from forward + `M=64 NPUGraph` + BF16 outer buffers → **`3.77×`** speedup (`9,972 → 2,647 ms`), **`-4.39 GiB` HBM**, and **`max_abs = 0.0, rel_l2 = 0.0` (N0 bitwise exact)**.

## 3. Incremental State Caching for Long Context (64K+)
Never recompute full-history derived tensors on every decode step:
- In QSA 64K, caching compressed `block_keys [B, max_blocks, 128]` (already pooled, RMSNormed, and RoPEd) turns decode indexer prep from `O(L)` (16,384 blocks/step) into `O(1)` (1 block every 4 tokens).
- Watch out for non-contiguous KV cache slices (`cache[:, :, :kv_len, :]`) triggering hidden multi-GB copies on NPU.
