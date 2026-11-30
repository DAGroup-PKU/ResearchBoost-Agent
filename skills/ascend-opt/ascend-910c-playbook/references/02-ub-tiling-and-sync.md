# 02 — 192 KB UB Tiling, Zero-`PIPE_ALL` Sync & 48-Core Split-K

## 1. 192 KB UB Static Arena (`UbAlloc`, 32B Aligned)
Every AIV core has **192 KB Unified Buffer (UB)**. Avoid dynamic queue fragmentation; allocate a single `TBuf<TPosition::VECCALC>` and slice 32B-aligned `LocalTensor<T>` views:
```cpp
template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAlloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off) {
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}
```
- **Rule of thumb**: Keep working set `<= 160 KB` to leave headroom for compiler temporaries.
- **Double Buffering (`TQue<2>`)**: For bandwidth-bound elementwise/norm/CE/RoPE kernels, double-buffering with `TQue<2>` overlaps MTE2 loads with Vector compute and reaches **1,040–1,347 GB/s** (80–90%+ of empirical STREAM bandwidth).
- **DMA Reuse**: For GQA (`Hq > Hkv`), load one K/V tile (`32` tokens) into UB and compute all `Hq` heads against it (`Hq/Hkv`× HBM read reduction). For 3DGS, keep the entire 16×16 tile (`256` pixels) resident in UB across all Gaussians.

## 2. Eliminate `PipeBarrier<PIPE_ALL>()` Stalls
`PIPE_ALL` drains MTE2, Vector, and Scalar simultaneously — the #1 micro-architectural killer in hand-written Ascend C kernels:
- **Vector-to-Vector**: Use `AscendC::PipeBarrier<PIPE_V>()` only when a RAW hazard exists; interleave independent heads/channels in `Mul`/`Axpy` to hide vector pipeline latency.
- **Vector-to-Scalar**: Batch all reductions (`WholeReduceSum`) across heads/tokens/gradients first, then issue **ONE** `SetFlag<HardEvent::V_S>(EVENT_ID0)` / `WaitFlag<HardEvent::V_S>(EVENT_ID0)` before Scalar reads UB (`GetValue`).
- **Random Gather vs Random Scatter**: On 910C, random MTE2 gather (`torch.index_select`) + contiguous MTE3 burst achieves **150+ GB/s** — roughly **~26× faster** than 64-byte random MTE3 scatters. Stage scatter/expand outputs in contiguous UB buffers and write out via `DataCopyPad` (or 2D strided `DataCopyPad`) to avoid D-cache false sharing across cores.

## 3. 48 AIV Cores Split-K FlashDecoding
When `B * S < 24` (e.g., `B=1` 64K Decode), parallelizing only over `(B, S)` leaves 47/48 AIV cores idle:
- **Stage 1 (`splitk_kernel`)**: Partition the `K` blocks across all **48 AIV cores**; each core computes partial `(O_k, m_k, l_k)` in FP32.
- **Stage 2 (`splitk_reduce_kernel`)**: Combine partials via exact log-sum-exp (`m = max(m_k)`, `l = sum(l_k * exp(m_k - m))`, `O = sum(O_k * exp(m_k - m)) / l`).
- Verified latency: **`0.0394 ms`** for 64K Decode `B=1` (`cos_sim = 1.000000`).

## 4. AIV vs Cube Pragmatism
- **Bandwidth-bound (`S < 128`, small-batch decode, 3DGS rasterization, elementwise/norm/CE fusion)**: Pure AIV Ascend C kernels shine (`5×–203×` speedups; `indexer_relu_sum_mask` hits `1,347.1 GB/s`).
- **Compute-bound (`S >= 128`, large GEMMs / prefill attention / larger sparse gather)**: 910C's **376 TFLOPS Cube** beats pure AIV vector math. Either compact/gather sparse KV in UB (`qsa_gather_sparse_kv` / `expand_bool_mask` capped at `<= 64 MB`) and dispatch to Cube FIA (`npu_fused_infer_attention_score`), or write a Cube+Vector hybrid kernel.
