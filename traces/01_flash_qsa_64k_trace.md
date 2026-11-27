# FlashQSA 64K Ascend C Optimization Work Log — REAL Qwen3.8-Flash-Next (176.7B / 6.033B Active)

## Step 1: CANN 8.2.RC1 Audit & Frozen 64K Baselines
- **Environment**: Ascend 910C-64G (`Ascend910_9382`, CANN `8.2.RC1`, 48 AIV cores, 192 KB UB/core, `376 TFLOPS` BF16/die), PyTorch `2.6.0` + `torch_npu 2.6.0+git78c4871`.
- **CANN Native Sparse Op Audit**: Probed `npu_nsa_select_attention_infer`, `mlp_sparse_flash_attention`, `mlp_sparse_incre_flash_attention`, and `mlp_lightning_indexer` for Qwen3.8-Flash-Next QSA geometry (`Hq=3, Hkv=1, D=256, block_size=4, block_topk=512`, BF16). All rejected QSA shapes/block-size=4 (MLA/TND-specific ops), confirming custom Ascend C `FlashQSA` kernels are required.
- **64K Enablement**: Extended `Qwen4ExpRotaryEmbedding` cache to `max_cached_len=65664` and fixed `Qwen4ExpGatedDeltaNetTP` to support exact chunked prefill (`start_pos > 0` carries `conv_state` and `rec_state`).
- **Frozen QSA Layer 64K Baseline (`results/qsa_64k_baseline.json`)**:
  - Full prefill: `L=4096` `4.20 ms` (`0.23 GiB`), `L=16384` `41.14 ms` (`2.67 GiB`), `L=32768` `151.71 ms` (`10.30 GiB`), **`L=65536` `AICORE_TIMEOUT_507014` (>40 GiB dense mask/scores)**.
  - Chunked 64K: `chunk=2048` `325.21 ms` (last `19.16 ms`, idx `14.67 ms`), `chunk=4096` `329.13 ms` (last `38.38 ms`, idx `29.36 ms`, `2.66 GiB`).
  - Decode 64K: `B=1` `1.788 ms`, `B=16` `6.409 ms`, `B=32` `12.519 ms`.
- **Frozen Full 48-Layer 176.7B 64K Baseline (`8 × 910C`, `results/full_64k_baseline.json`)**:
  - Prefill (`chunk=4096`): `L=4K` `769.87 ms` (`5,320.4 tok/s`), `L=16K` `3,273.80 ms` (`5,004.6 tok/s`), `L=32K` `6,989.25 ms` (`4,688.3 tok/s`), `L=64K` `15,720.51 ms` (`4,168.8 tok/s`).
  - Decode 64K `B=1`: `131.54 ms/tok` (`7.60 tok/s`) — NPUGraph disabled for `kv_len > 2048`, plus full 16,384 block-key recomputation every step.
  - 48-layer last-chunk breakdown: GDN `479.39 ms`, QSA Indexer `355.11 ms`, MoE `209.06 ms`, QSA Attn (excl. idx) `117.96 ms`, HC `103.16 ms`, PLE `9.52 ms`.

## Step 2: Custom Ascend C `libflashqsa_cann.so` & Full-Model 64K Optimization
Built `ascendc_ext/flash_qsa/build/libflashqsa_cann.so` (`TORCH_LIBRARY(flashqsa_cann)` on `PrivateUse1`, strict BF16 weights/activations + FP32 accumulation/softmax):
1. **`flash_qsa_sparse_attn_fwd` + FlashDecoding Split-K (`v1 -> v3`)**:
   - Zero dense mask; gathers only `<= 512` valid 4-token KV blocks + `<= 3` causal tail tokens into UB (`TILE_BLK=8`, `32` tokens), sharing K/V loads across all `Hq=3` GQA heads (`3x` HBM reuse), exact FP32 online softmax (`AscendC::WholeReduceSum`, `AscendC::Exp`, 3-head interleaved `AscendC::Axpy`).
   - Automatic Split-K FlashDecoding (`num_splits = min(48 / (B*S), 32)`) + `splitk_reduce` for small `B*S`, saturating all 48 AIV cores (`0.0396 ms` at 64K Decode `B=1`, `0.292 ms` at `B=16`, `0.836 ms` at `B=32`).
   - Kernel parity vs exact FP32 reference across all 8 test cases (`L=4K..64K`, prefill + decode + causal tail): `cos_sim = 1.000000`, `rel_L2 <= 8.9e-5`, `max_abs <= 2.4e-4`.
2. **`flash_qsa_indexer_relu_sum_mask`**:
   - Fuses BF16->FP32 cast + ReLU + 4-head sum + scale + causal block mask in a single streaming Ascend C kernel (`7.5x-9.2x` faster than PyTorch eager, `max_diff <= 2.98e-8`, eliminates `1.07 GB` FP32 intermediates).
3. **Incremental Compressed Block-Key Cache + 64K `NPUGraph` Decode**:
   - Cached `indexer_block_keys [B, max_blocks, 128]` in `Qwen4ExpHybridCache` (`O(1)` 1-block update per decode step instead of recomputing 16,384 blocks).
   - Fixed non-contiguous `k_cache[:, :, :kv_len, :]` slice copy bug (saved `2.15 GB` copy/step at `B=32`).
   - Added static-shape zero-host-sync `forward_decode_static_sparse` and captured full 48-layer **64K Decode (`kv_len > 2048`) into `torch.npu.NPUGraph`** (`131.54 -> 40.02 ms/tok`, **`3.29x` speedup!**).
4. **`flash_qsa_expand_bool_mask` (In-UB 64 KB Row Expander) + Tiled `S_sub=1024` Cube Prefill**:
   - Constructs each `<= 64 KB` bool mask row entirely in UB (1 `uint32` store per 4-token block) and writes with a single contiguous DMA (`0.251 ms` for `1024 x 65536`, bitwise exact), capping prefill mask memory to `64 MB` (`>26x` less HBM at `L=65536`) while unlocking 376-TFLOPS Cube FIA for `S >= 128`.
5. **Full-Model 64K Bottleneck Pass — GDN `chunk_size=256` + Pre-transposed `k_dec_t`**:
   - After QSA Indexer dropped `6.04x` (`355.11 -> 58.84 ms`), 36-layer GDN became the #1 prefill bottleneck (`479.39 ms`, ~47% of 64K prefill).
   - Increased GDN chunk size `64 -> 256` (for `S >= 256`, overflow-free since `g <= 0`) + hoisted `k_dec_t` transpose outside the chunk loop: cut 36-layer GDN from `479.39 -> 257.47 ms` (`1.86x` faster, `state_max_diff = 1.19e-6`), pushing full 64K prefill from `15.72s -> 10.35s` (`6,331.1 tok/s`, **`1.52x` faster**).

## Step 3: Final Verification (`results/full_64k_flashqsa_final.json`)
- Real-weight 176.7B `needle_64k_direct` (`L=65,493`, secret at 25% depth): **`recalled=True`** (`' **NEBULA7941**.<|endoftext|>'`).
- Exact greedy match (`all_greedy_exact=True`) across `france` (`cos=0.9949`), `math` (`cos=0.9927`), and `needle_64k` (`L=65,490`, `cos=0.9914`).
