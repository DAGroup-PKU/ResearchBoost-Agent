# Flash-QSA-Ascend

Hand-written **CANN `8.2.RC1` / Ascend C++** (`__global__ __aicore__`) 64K sparse attention operator library (`libflashqsa_cann.so`, 1,021 LOC, zero TileLang/Triton) for **Ascend 910C-64G** (`Ascend910_9382`, 48 AIV cores, 192 KB UB/core), targeting `Qwen3.8-Flash-Next` QSA (`Hq=3, Hkv=1, D=256, compress_ratio=4, block_topk=512`, BF16).

## What Was Optimized
1. **`sparse_attn_fwd` + `sparse_attn_splitk` + `splitk_reduce` (`ascendc_ext/flash_qsa/flash_qsa_kernel.cpp`)**:
   - **Zero dense mask**: gathers only `≤ 512` selected 4-token KV blocks + `≤ 3` causal tail tokens directly from HBM into 192 KB UB (`TILE_BLK=8` = 32 tokens, 32B-aligned `UbAlloc`).
   - **3× GQA HBM reuse**: all `Hq=3` query heads share each K/V tile in UB; interleaved 3-head `Mul/Axpy` + single batched `HardEvent::V_S` eliminates all `PIPE_ALL` stalls.
   - **48-Core Split-K FlashDecoding**: splits the 512 blocks across all 48 AIV cores for small `B*S`, reducing `(O_k, m_k, l_k)` via exact log-sum-exp (`0.0396 ms` kernel at 64K Decode `B=1`).
2. **`indexer_relu_sum_mask`**: single streaming AIV kernel fusing `BF16→FP32 + ReLU + 4-head sum + scale + causal block mask` (`7.5×–9.2×` faster than eager PyTorch, eliminates `1.07 GB` FP32 intermediates).
3. **`expand_bool_mask`**: in-UB (`≤ 64 KB`) 4-token block expander (`0.251 ms` for `1024×65536`, bitwise exact), capping prefill mask memory to `64 MB` while leveraging 376 TFLOPS Cube FIA for large `S ≥ 128`.

## Key Results (Ascend 910C-64G)
| Workload | R4 Dense FIA | **Flash-QSA-Ascend** | Speedup / HBM | Parity |
|---|---:|---:|---:|---|
| Full 64K Prefill (`L=65,536`) | `TIMEOUT (>40 GiB)` | **`217.12 ms` (`1.52 GiB`)** | **Unblocked (`>26×` HBM↓)** | `cos_sim = 1.000000` |
| Chunked 64K (`chunk=4096`) | `329.13 ms` (`2.66 GiB`) | **`138.08 ms` (`0.47 GiB`)** | **`2.38×` (`5.7×` HBM↓)** | `cos_sim = 1.000000` |
| 64K Decode `B=1` (kernel / eager) | `1.788 ms` | **`0.0396 ms` kernel / `1.241 ms` eager** | **`1.44×` eager / `3.29×` graph** | `rel_L2 ≤ 5e-6` |
| 64K Decode `B=16 / B=32` | `6.409 / 12.519 ms` | **`1.268 / 2.334 ms`** | **`5.05×` / `5.36×`** | `rel_L2 ≤ 8.9e-5` |

## Build & Verify
```bash
source /usr/local/Ascend/ascend-toolkit/8.2.RC1/set_env.sh
cd ascendc_ext/flash_qsa && cmake -B build -S . && cmake --build build -j16
python bench/test_flashqsa_kernel.py   # 8 golden FP32 parity cases + microbench
python bench/bench_qsa_64k.py          # 4K-64K single-layer QSA benchmark
```
