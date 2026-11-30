# Faster-Qwen38-Next-Flash-Ascend

Full-stack **strict-BF16** inference engine ([`qwen4_exp_npu_30mbu_final.py`](./qwen4_exp_npu_30mbu_final.py) + 11 custom Ascend C++ kernels in [`ascendc_ext/flash_qsa/`](./ascendc_ext/flash_qsa/)) for **real `Qwen3.8-Flash-Next`** (`qwen4_exp`, 176.7B total text params / **6.033B active linear params/token**, 48 layers = 36 GatedDeltaNet + 12 QSA + 48 Sparse MoE with 512 routed experts `top_k=10` + Hyper-Connections + 51.2B PLE) on **8× Ascend 910C-64G (`TP=8, EP=8`)**.

> **Status — Actively Updating (WIP)**: Current verified single-request decode speed on `8×910C` is **`96.40 tok/s` at `8K` (`10.373 ms/tok`)** and **`94.37 tok/s` at `64K` (`10.597 ms/tok` — only `+0.22 ms` overhead for `8×` context!)**, and **`60.47 tok/s/req` / `483.8 tok/s` total at `B=8`**. We are actively pushing single-request decode speed toward **`200+ tok/s/req`** (16-NPU `EP=16` scaling + deeper HCCL/Ascend C compression + 100% lossless native MTP speculative decoding) and will continue updating this repository as new milestones are verified.

## Latest Verified Results (Real 131-Shard 360 GB BF16 Checkpoint, 8×910C)

All numbers below are measured on the **latest code** in this directory (`qwen4_exp_npu_30mbu_final.py` + `ascendc_ext/flash_qsa/`) under strict BF16 precision (zero FP8/INT8 quantization) with full 48-layer `NPUGraph` decode capture:

| Workload (`8×910C, TP=8, EP=8`) | Prefill TTFT | Decode TPOT | Single-Request TPS | Total Throughput | Verification |
|---|---:|---:|---:|---:|---|
| **`B=1` (`P=8,192`)** | **`1.083 s`** | **`10.373 ms/tok`** | **`96.40 tok/s`** (`48.9×` vs `1.97` base) | `96.40 tok/s` | Strict BF16, `NPUGraph=True` |
| **`B=8` (`P=8,192, D=1,024`)** | **`6.29–6.34 s`** | **`16.54–16.73 ms/tok`** (`3.41×` vs R4) | **`59.88–60.47 tok/s/req`** | **`479–483.8 tok/s`** (`28.1%` STREAM MBU) | **`100%` (136/136)** exact greedy + **8/8** exact QA |
| **`64K` Long-Context (`L=65,536, B=1`)** | **`9.688 s`** (`6,764 tok/s`) | **`10.597 ms/tok`** (`12.41×` vs `131.5` base) | **`94.37 tok/s`** (`94.40` best) | `94.37 tok/s` | Strict BF16, `NPUGraph=True`, `46.81 GiB` |

## Architecture & Key Optimizations

- **11 Custom Ascend C++ Kernels (`ascendc_ext/flash_qsa/`)**:
  - [`r4_fused_kernels.cpp`](./ascendc_ext/flash_qsa/r4_fused_kernels.cpp): Single-kernel tap-major vectorized `gdn_decode_single` (**`11.2×` faster** 36-layer GatedDeltaNet), zero-copy `hc_silu_slice_fused`, `hc_pre_mix_from_proj_fused`.
  - [`qsa_decode_fused_kernels.cpp`](./ascendc_ext/flash_qsa/qsa_decode_fused_kernels.cpp): FlashQSA-Cube pure-DMA double-buffered `qsa_gather_sparse_kv`, fused `qsa_rope_norm_kvcopy`, `qsa_out_gate_fused`.
  - [`decode_fused_kernels.cpp`](./ascendc_ext/flash_qsa/decode_fused_kernels.cpp): `gdn_decode_fused`, `moe_unpermute_add_fused`, `moe_unpermute_add_gated_fused`, `hc_pre_mix_fused`, `hc_post_add_norm_fused`, `moe_route_local_fused`.
  - [`flash_qsa_kernel.cpp`](./ascendc_ext/flash_qsa/flash_qsa_kernel.cpp): `sparse_attn_fwd`, `sparse_attn_splitk`, `splitk_reduce`, `indexer_relu_sum_mask`, `expand_bool_mask`.
  - [`torch_bridge.cpp`](./ascendc_ext/flash_qsa/torch_bridge.cpp) & [`CMakeLists.txt`](./ascendc_ext/flash_qsa/CMakeLists.txt): `torch_npu` C++ binding & CANN `bisheng`/`ccec` build.
- **Full-Stack System Optimizations**:
  - **EP=8 Sparse MoE**: Zero-sync AI Core routing + `npu_grouped_matmul` (NZ weight layout) + `npu_swiglu` + single-stream MoE & fused gated unpermute.
  - **GDN & QSA Prefill**: Overflow-free Schur-complement 64×64 block inverse (`chunk_size=256`), fused `qkv`/`in_proj_all`, Cube FIA (`npu_fused_infer_attention_score`), and incremental `O(1)` compressed `block_keys` cache.
  - **Full 48-Layer `NPUGraph` + AIV HCCL**: Static `pos_buf`, zero-copy `index_copy_` KV/indexer updates, `HCCL_OP_EXPANSION_MODE=AIV`, zero CPU-NPU syncs per decode step.

## Traces & References

- **10h `/goal` Optimization Trace (`16.54 ms` `B=8` / `10.37 ms` `B=1`)**: [`../traces/10_flash_next_30mbu_goal_trace.md`](../traces/10_flash_next_30mbu_goal_trace.md)
- **64K Flash-QSA Trace & Ascend C Deep Dive**: [`../traces/01_flash_qsa_64k_trace.md`](../traces/01_flash_qsa_64k_trace.md) · [`../Flash-QSA-Ascend/README.md`](../Flash-QSA-Ascend/README.md)
