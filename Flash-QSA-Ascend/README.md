# Flash-QSA-Ascend — Hand-Written 64K Sparse Attention in Ascend C (Ascend 910C)

> **Pure hand-written CANN `8.2.RC1` / Ascend C++** (`__global__ __aicore__`, 1,021 LOC total — **no TileLang, no Triton**) for **Ascend 910C-64G** (`Ascend910_9382`, 48 AIV cores, 192 KB UB/core), accelerating `Qwen3.8-Flash-Next`'s Query-Sparse Attention (`Hq=3, Hkv=1, D=256, compress_ratio=4, block_topk=512`, BF16) at **64K context (`L = 65,536`)**.

![FlashQSA on Ascend 910C Microarchitecture](../docs/flashqsa_arch_ub_pipeline.svg)

---

## 1. Why Existing Solutions Break at 64K

At `L = 65,536`, QSA compresses KV history into `16,384` 4-token blocks and picks only the **Top-512 blocks (`≤ 2,048` tokens + `≤ 3` causal tail tokens = `3.1%` of 64K)**:

1. **CANN `8.2.RC1` native sparse ops don't support QSA**: We audited `npu_nsa_select_attention_infer`, `mlp_sparse_flash_attention`, `mlp_sparse_incre_flash_attention`, and `mlp_lightning_indexer` on 910C — all reject `(Hq=3, Hkv=1, D=256, block_size=4, topk=512)`.
2. **Dense mask + FIA explodes at 64K**: Expanding `top_blocks [B, S, 512]` into a dense `[B, 1, 64K, 64K]` boolean mask requires **4.0 GB** per call, wastes **32×** HBM bandwidth, and crashes Full 64K Prefill with **`AICORE_TIMEOUT (507014, >40 GiB)`**.

---

## 2. What We Built (5 `__aicore__` Kernels → 3 PyTorch NPU Ops)

```mermaid
flowchart LR
    A["Hidden States (64K)"] --> B["Incremental block_keys Cache<br/>(O(1) decode update)"]
    B --> C["Ascend C: indexer_relu_sum_mask<br/>(7.5×–9.2× faster, -1.07 GB)"]
    C --> D["Top-512 Block Indices [B, S, 512]"]
    D --> E{"Query Length S?"}
    E -->|"Decode / S < 128<br/>(Memory-Bound)"| F["Ascend C: sparse_attn_splitk<br/>48 AIV Cores · Zero Mask<br/>+ Log-Sum-Exp Reduce (0.0396 ms)"]
    E -->|"Prefill / S ≥ 128<br/>(Compute-Bound)"| G["Ascend C: expand_bool_mask<br/>(UB ≤64 MB cap)<br/>+ 376 TFLOPS Cube FIA"]
    F --> H["BF16 Output (cos_sim = 1.000000)"]
    G --> H
```

| File | LOC | What It Does |
|---|---:|---|
| [`ascendc_ext/flash_qsa/flash_qsa_kernel.cpp`](./ascendc_ext/flash_qsa/flash_qsa_kernel.cpp) | `783` | 5 hand-written Ascend C kernels: `sparse_attn_fwd`, `sparse_attn_splitk`, `splitk_reduce`, `indexer_relu_sum_mask`, `expand_bool_mask` |
| [`ascendc_ext/flash_qsa/torch_bridge.cpp`](./ascendc_ext/flash_qsa/torch_bridge.cpp) | `190` | `TORCH_LIBRARY(flashqsa_cann, PrivateUse1)` host launcher + automatic Split-K dispatch (`B*S < 24`) |
| [`ascendc_ext/flash_qsa/CMakeLists.txt`](./ascendc_ext/flash_qsa/CMakeLists.txt) | `48` | Clean CANN `8.2.RC1` `ascendc_library()` build compiling `libflashqsa_cann.so` (`859 KB`) |

### Key Micro-Architectural Optimizations
1. **192 KB UB Static Arena (`UbAlloc`, 32B aligned)**: Packs `Q/O FP32` (~12 KB) + `K/V BF16` (32 KB, `TILE_BLK=8` = 32 tokens) + `K/V FP32` (64 KB) + Online Softmax scratch (~17 KB) = **~125 KB < 192 KB** with zero HBM spill.
2. **3× GQA HBM Reuse**: All `Hq=3` query heads share each loaded K/V tile in UB, cutting HBM traffic `3×` on top of the `32×` sparsity reduction.
3. **Zero `PIPE_ALL` Barriers (v1 → v3)**: Interleaves 3-head `Mul`/`Axpy` to break RAW vector stalls and replaces dozens of `PipeBarrier<PIPE_ALL>()` stalls with **one batched `HardEvent::V_S`** per 32-token tile + a single vectorized `AscendC::Exp` (`stride = 40` combining 32 scores + `m_old - m_new`).
4. **48-Core Split-K FlashDecoding**: For `B=1` 64K Decode, splits the 512 selected blocks across all **48 AIV cores** (~11 blocks/core) and merges partial `(O_k, m_k, l_k)` via exact log-sum-exp in `splitk_reduce_kernel` → **`0.0396 ms`** kernel latency.
5. **Honest AIV vs Cube Routing**: Decode (`S < 128`) runs our zero-mask AIV Split-K kernel (`5.05×–5.36×` at `B=16/32`); large-`S` Prefill (`S ≥ 128`) tiles `S_sub = 1024` with our UB `expand_bool_mask` (`≤ 64 MB` cap, `>26×` less HBM) to exploit 910C's **376 TFLOPS Cube FIA**.

---

## 3. Benchmarks & 3-Tier Correctness Verification

![FlashQSA 64K Benchmarks](../docs/flashqsa_64k_benchmarks.svg)

### Performance (Ascend 910C-64G, BF16)
| Workload | R4 Dense FIA Baseline | **Flash-QSA-Ascend** | Improvement |
|---|---:|---:|---:|
| Single-Layer 64K Full Prefill (`L=65,536`) | **TIMEOUT (`>40 GiB`)** | **`217.12 ms` (`1.52 GiB`)** | **Unblocked · `>26×` less HBM** |
| Single-Layer Chunked 64K (`chunk=4096`) | `329.13 ms` (`2.66 GiB`) | **`138.08 ms` (`0.47 GiB`)** | **`2.38×` · `5.7×` less HBM** |
| Single-Layer 64K Decode `B=1` | `1.788 ms` (eager) | **`0.0396 ms` kernel / `1.241 ms` eager** | **`1.44×` eager / `3.29×` graph** |
| Single-Layer 64K Decode `B=16 / B=32` | `6.409 / 12.519 ms` | **`1.268 / 2.334 ms`** | **`5.05×` / `5.36×`** |
| **8-NPU Full 48L 64K Prefill (`L=65,536`)** | `15.72 s` (`4,169 tok/s`) | **`10.35 s` (`6,331 tok/s`)** | **`1.52×` over R4** (Indexer `6.04×`) |
| **8-NPU Full 48L 64K Decode `B=1`** | `131.54 ms/tok` (`7.60 tok/s`) | **`40.02 ms/tok` (`24.99 tok/s`)** | **`3.29×` over R4** (`50.47 GiB`) |

### 3-Tier Correctness Verification
1. **Tier 1 — Kernel Golden FP32 Reference (`bench/test_flashqsa_kernel.py`)**: 8 edge cases (`L=4K/16K/64K` prefill, `early_pos` with causal tail `0..3`, 64K Decode `B=1/16/32`, Split-K `tail=2`) → **all 8 pass with `cos_sim = 1.000000`, `rel_L2 ≤ 8.9e-5`, `max_abs ≤ 2.4e-4`** (`decode_64k_B1_tail2` is `0.0` bitwise exact; `expand_bool_mask` is bitwise exact).
2. **Tier 2 — Single-Layer QSA Module (`bench/bench_qsa_64k.py`)**: Verified incremental `block_keys` cache + all 3 custom ops match R4 dense FIA from `4K` to `64K`.
3. **Tier 3 — 8-NPU 48-Layer Real-Weight 64K (`Qwen3.8-Flash-Next` 360 GB)**: Exact greedy match (`all_greedy_exact=True`) on `france` (`cos=0.9949`), `math` (`cos=0.9927`), `needle_64k` (`L=65,490`, `cos=0.9914`), and **exact secret recall (`NEBULA7941`)** on 64K Needle-in-a-Haystack (`L=65,493`, 25% depth).

---

## 4. Build & Run
```bash
source /usr/local/Ascend/ascend-toolkit/8.2.RC1/set_env.sh
cd ascendc_ext/flash_qsa && cmake -B build -S . && cmake --build build -j16
python3 bench/test_flashqsa_kernel.py   # Tier 1: Golden FP32 parity + microbench
python3 bench/bench_qsa_64k.py          # Tier 2: 4K-64K single-layer QSA benchmark
```
