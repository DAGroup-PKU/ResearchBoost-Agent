# Faster-Qwen38-Next-Flash-Ascend

Full-stack BF16 inference engine (`qwen4_exp_npu_64k_flashqsa.py` + `track5b_best.patch`) for **REAL `Qwen3.8-Flash-Next`** (`qwen4_exp`, 176.7B total text params / **6.033B active linear params/token**, 48 layers = 36 GatedDeltaNet + 12 QSA + 48 Sparse MoE with 512 routed experts `top_k=10` + Hyper-Connections + 51.2B PLE) on **8–32 × Ascend 910C-64G (up to 2.0 TB HBM)**.

## What Was Optimized
- **R1 (EP=8 MoE)**: Zero-sync AI Core `argsort(fp32)` + `npu_grouped_matmul` + FP32 `npu_moe_gating_top_k_softmax` + `npu_swiglu` + fused shared expert (eliminated 3,072 CPU-NPU syncs/step).
- **R2 (GDN + QSA)**: Overflow-free **Schur-complement 64×64 block inverse** for GDN (`125×` faster, `7e-7` acc) + fused `in_proj_all` / `qkv_proj` + `npu_fused_infer_attention_score` + fixed QSA Indexer `bool.scatter_` AiCPU fallback → `float32.scatter_` (`2,513.7 → 1.30 ms`, **`1,933×`**).
- **R3 (Fused Norms + HC + AIV HCCL)**: Fused `npu_rms_norm` + fused Hyper-Connections (`-96 GEMMs/step`) + precomputed RoPE cache + `HCCL_OP_EXPANSION_MODE=AIV`.
- **R4 (Full 48-Layer `NPUGraph` Decode)**: Static `pos_buf`, `index_copy_` KV/indexer updates, HCCL inside graph (`B=1` `16.13×`, `B=32` `15.10×`).
- **64K Pass (`Flash-QSA-Ascend` + `GDN chunk=256`)**: Integrated `libflashqsa_cann.so`, incremental compressed `block_keys` cache (`O(1)` decode update), 64K `NPUGraph` decode capture, and GDN `chunk_size=256` (`1.86×` faster GDN prefill).

## Key Results (Real 131-Shard 360 GB BF16 Checkpoint)
- **8-NPU (`L=4096`)**: `117.7 → 5,333.6 tok/s` (**`45.32×`**); Decode `B=1` `1.97 → 31.82 tok/s` (**`16.13×`**); Decode `B=32` `36.65 → 553.4 tok/s` (**`15.10×`**).
- **32-NPU (2 Pods, 4 × TP8/EP8, 2.0 TB HBM)**: `L=4096` **`21,280.4 tok/s`** (`3.99×` linear scaling, `180.8×` vs 8-NPU base); Decode `B=32` (128 streams) **`2,109.0 tok/s`**.
- **8-NPU 64K (`L=65,536`, on top of R4)**: Prefill `15.72 → 10.35 s` (`6,331 tok/s`, **`1.52×`** over R4, QSA Indexer `6.04×`); Decode `B=1` `131.5 → 40.02 ms/tok` (`24.99 tok/s`, **`3.29×`** over R4); `needle_64k` (`L=65,493`) **exact recall**, `all_greedy_exact=True`.

---

## Update (2026-11-29): 10h `/goal` Custom Ascend C Kernels (`3.41×` GPU-Aligned `bs=8, 8K/1024` Decode, `28.1%` STREAM MBU)

The latest 10h `/goal` release adds **11 custom Ascend C++ kernels** (`ascendc_ext/flash_qsa/`) and the updated real-weight 8-NPU (`TP=8, EP=8`) engine (`qwen4_exp_npu_30mbu_final.py`), pushing real 360 GB BF16 `bs=8, prefill=8,192, decode=1,024` Decode from `56.34 ms/tok` (`6.62%` MBU) to **`16.54–16.73 ms/tok`** (**`3.37×–3.41×`**, **`483.8 / 60.47 tok/s`**, **`22.25%` peak MBU / `28.1%` empirical STREAM**) and Prefill TTFT from `7.30 s` to **`6.29–6.34 s`** with **`100%` (136/136) exact greedy token match** and **8/8 exact real-world QA**.

### Included Ascend C++ Sources (`ascendc_ext/flash_qsa/`)
- [`flash_qsa_kernel.cpp`](./ascendc_ext/flash_qsa/flash_qsa_kernel.cpp): `sparse_attn_fwd`, `sparse_attn_splitk`, `splitk_reduce`, `indexer_relu_sum_mask`, `expand_bool_mask`
- [`decode_fused_kernels.cpp`](./ascendc_ext/flash_qsa/decode_fused_kernels.cpp): `gdn_decode_fused`, `moe_unpermute_add_fused`, `moe_unpermute_add_gated_fused`, `hc_pre_mix_fused`, `hc_post_add_norm_fused`, `moe_route_local_fused`
- [`qsa_decode_fused_kernels.cpp`](./ascendc_ext/flash_qsa/qsa_decode_fused_kernels.cpp): FlashQSA-Cube pure-DMA double-buffered `qsa_gather_sparse_kv`, fused `qsa_rope_norm_kvcopy`, `qsa_out_gate_fused`
- [`r4_fused_kernels.cpp`](./ascendc_ext/flash_qsa/r4_fused_kernels.cpp): Single-kernel tap-major vectorized `gdn_decode_single` (**`11.2×` faster** 36L GDN), zero-copy `hc_silu_slice_fused`, `hc_pre_mix_from_proj_fused`
- [`torch_bridge.cpp`](./ascendc_ext/flash_qsa/torch_bridge.cpp) & [`CMakeLists.txt`](./ascendc_ext/flash_qsa/CMakeLists.txt): `torch_npu` C++ binding & CANN `bisheng`/`ccec` build
- Full trace: [`../traces/10_flash_next_30mbu_goal_trace.md`](../traces/10_flash_next_30mbu_goal_trace.md)
