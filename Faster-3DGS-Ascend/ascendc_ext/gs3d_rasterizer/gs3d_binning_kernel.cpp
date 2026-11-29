#include "kernel_operator.h"

constexpr int32_t BIN_BATCH   = 128;  // 128 Gaussians per DMA burst
constexpr int32_t NUM_BUCKETS = 256;  // O(N) LTF bucket sort

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAllocBin(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

__aicore__ inline uint32_t FindVisibleCount(
    AscendC::GlobalTensor<int32_t>& ordGm,
    AscendC::GlobalTensor<int32_t>& rectsGm,
    uint32_t P)
{
    uint32_t lo = 0, hi = P;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        int32_t g = ordGm.GetValue(mid);
        int32_t x0 = rectsGm.GetValue(static_cast<uint32_t>(g) * 4u + 0u);
        int32_t x1 = rectsGm.GetValue(static_cast<uint32_t>(g) * 4u + 1u);
        if (x0 < x1) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// ============================================================================
// Pass 1 (Round 18c): Batched MTE2 Rects + Per-core Tile Histogram
//   - Eliminates 4*P uncached scalar rectsGm.GetValue() reads via 128-G MTE2 bursts!
// ============================================================================
extern "C" __global__ __aicore__ void gs3d_tile_hist_kernel(
    GM_ADDR d_ord_gm,
    GM_ADDR rects_gm,
    GM_ADDR out_tile_hist_gm,
    uint32_t P,
    int32_t grid_x,
    int32_t num_tiles,
    int32_t num_tiles_al)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<int32_t> _ordChk, _rectChk;
    _ordChk.SetGlobalBuffer((__gm__ int32_t*)d_ord_gm);
    _rectChk.SetGlobalBuffer((__gm__ int32_t*)rects_gm);
    uint32_t P_vis = FindVisibleCount(_ordChk, _rectChk, P);
    uint32_t chunk = (P_vis + blockNum - 1) / blockNum;
    uint32_t i_start = blockIdx * chunk;
    uint32_t i_end = i_start + chunk;
    if (i_end > P_vis) i_end = P_vis;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 64 * 1024);

    uint32_t off = 0;
    auto cntUb   = UbAllocBin<int32_t>(ubBuf, static_cast<uint32_t>(num_tiles_al), off);
    auto ordUb   = UbAllocBin<int32_t>(ubBuf, BIN_BATCH, off);
    auto rectUb  = UbAllocBin<int32_t>(ubBuf, BIN_BATCH * 8, off); // 8 ints (32B aligned) per Gaussian!
    AscendC::Duplicate(cntUb, 0, num_tiles_al);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<int32_t> ordGm, rectsGm, histGm;
    ordGm.SetGlobalBuffer((__gm__ int32_t*)d_ord_gm);
    rectsGm.SetGlobalBuffer((__gm__ int32_t*)rects_gm);
    histGm.SetGlobalBuffer((__gm__ int32_t*)out_tile_hist_gm);

    AscendC::DataCopyPadExtParams<int32_t> padCp{false, 0, 0, 0};
    AscendC::DataCopyExtParams rectCp{1, 16u, 0, 0, 0};

    for (uint32_t b0 = i_start; b0 < i_end; b0 += BIN_BATCH) {
        uint32_t curB = (b0 + BIN_BATCH <= i_end) ? BIN_BATCH : (i_end - b0);
        AscendC::DataCopyExtParams cp{1, curB * 4u, 0, 0, 0};
        AscendC::DataCopyPad(ordUb, ordGm[b0], cp, padCp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        // Issue ALL curB rect loads back-to-back via MTE2!
        for (uint32_t j = 0; j < curB; ++j) {
            int32_t g = ordUb.GetValue(j);
            AscendC::DataCopyPad(rectUb[j * 8], rectsGm[static_cast<uint32_t>(g) * 4u], rectCp, padCp);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        for (uint32_t j = 0; j < curB; ++j) {
            uint32_t rbase = j * 8u;
            int32_t x0 = rectUb.GetValue(rbase + 0);
            int32_t x1 = rectUb.GetValue(rbase + 1);
            if (x0 >= x1) continue;
            int32_t y0 = rectUb.GetValue(rbase + 2);
            int32_t y1 = rectUb.GetValue(rbase + 3);
            if (y0 >= y1) continue;
            for (int32_t ty = y0; ty < y1; ++ty) {
                int32_t row = ty * grid_x;
                for (int32_t tx = x0; tx < x1; ++tx) {
                    int32_t tid = row + tx;
                    cntUb.SetValue(tid, cntUb.GetValue(tid) + 1);
                }
            }
        }
    }

    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::DataCopy(histGm[blockIdx * static_cast<uint32_t>(num_tiles_al)], cntUb, num_tiles_al);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// Pass 2a (Round 15): 48-Core Parallel Exclusive Prefix Sum across cores!
//   - Each core handles ~num_tiles_al/48 tiles (aligned to 8)
//   - Writes within-tile core offsets to core_off[b, t] and total counts to tile_totals[t]
// ============================================================================
extern "C" __global__ __aicore__ void gs3d_tile_scan_cores_kernel(
    GM_ADDR tile_hist_gm,
    GM_ADDR out_core_off_gm,
    GM_ADDR out_tile_totals_gm,
    int32_t num_cores,
    int32_t num_tiles_al)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    int32_t blocks8 = num_tiles_al / 8;
    int32_t per_core8 = (blocks8 + static_cast<int32_t>(blockNum) - 1) / static_cast<int32_t>(blockNum);
    int32_t t0 = static_cast<int32_t>(blockIdx) * per_core8 * 8;
    if (t0 >= num_tiles_al) return;
    int32_t t1 = t0 + per_core8 * 8;
    if (t1 > num_tiles_al) t1 = num_tiles_al;
    int32_t cLen = t1 - t0;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 128 * 1024);

    uint32_t off = 0;
    auto histSlice = UbAllocBin<int32_t>(ubBuf, static_cast<uint32_t>(num_cores * cLen), off);
    auto runVec    = UbAllocBin<int32_t>(ubBuf, static_cast<uint32_t>(cLen), off);
    auto tmpVec    = UbAllocBin<int32_t>(ubBuf, static_cast<uint32_t>(cLen), off);

    AscendC::GlobalTensor<int32_t> histGm, coreOffGm, totGm;
    histGm.SetGlobalBuffer((__gm__ int32_t*)tile_hist_gm);
    coreOffGm.SetGlobalBuffer((__gm__ int32_t*)out_core_off_gm);
    totGm.SetGlobalBuffer((__gm__ int32_t*)out_tile_totals_gm);

    for (int32_t b = 0; b < num_cores; ++b) {
        AscendC::DataCopy(histSlice[b * cLen], histGm[b * num_tiles_al + t0], cLen);
    }
    AscendC::Duplicate(runVec, 0, cLen);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

    for (int32_t b = 0; b < num_cores; ++b) {
        auto row = histSlice[b * cLen];
        AscendC::Adds(tmpVec, row, 0, cLen);
        AscendC::Adds(row, runVec, 0, cLen);
        AscendC::Add(runVec, runVec, tmpVec, cLen);
    }

    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    for (int32_t b = 0; b < num_cores; ++b) {
        AscendC::DataCopy(coreOffGm[b * num_tiles_al + t0], histSlice[b * cLen], cLen);
    }
    AscendC::DataCopy(totGm[t0], runVec, cLen);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// Pass 2b (Round 15): Ultra-Fast Single-Core Prefix Sum + O(N) 256-Bucket LTF Sort!
//   - Only touches 17 KB of tile_totals!
//   - Replaces O(N log^2 N) shell sort with O(N) 256-bucket descending counting sort!
// ============================================================================
extern "C" __global__ __aicore__ void gs3d_tile_scan_final_kernel(
    GM_ADDR tile_totals_gm,
    GM_ADDR out_ranges_gm,
    GM_ADDR out_tile_base_gm,
    GM_ADDR out_sorted_tiles_gm,
    int32_t num_tiles,
    int32_t num_tiles_al,
    int32_t max_pairs)
{
    if (AscendC::GetBlockIdx() != 0) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 160 * 1024);

    uint32_t off = 0;
    auto totUb     = UbAllocBin<int32_t>(ubBuf, static_cast<uint32_t>(num_tiles_al), off);
    auto baseUb    = UbAllocBin<int32_t>(ubBuf, static_cast<uint32_t>(num_tiles_al), off);
    auto rangesUb  = UbAllocBin<int32_t>(ubBuf, static_cast<uint32_t>(num_tiles_al * 2), off);
    auto cntsUb    = UbAllocBin<int32_t>(ubBuf, static_cast<uint32_t>(num_tiles_al), off);
    auto stilesUb  = UbAllocBin<int32_t>(ubBuf, static_cast<uint32_t>(num_tiles_al), off);
    auto bktCnt    = UbAllocBin<int32_t>(ubBuf, NUM_BUCKETS, off);
    auto bktPos    = UbAllocBin<int32_t>(ubBuf, NUM_BUCKETS, off);

    AscendC::GlobalTensor<int32_t> totGm, rangesGm, baseGm, stilesGm;
    totGm.SetGlobalBuffer((__gm__ int32_t*)tile_totals_gm);
    rangesGm.SetGlobalBuffer((__gm__ int32_t*)out_ranges_gm);
    baseGm.SetGlobalBuffer((__gm__ int32_t*)out_tile_base_gm);
    stilesGm.SetGlobalBuffer((__gm__ int32_t*)out_sorted_tiles_gm);

    AscendC::DataCopy(totUb, totGm, num_tiles_al);
    AscendC::Duplicate(bktCnt, 0, NUM_BUCKETS);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    int32_t running = 0;
    int32_t max_c = 1;
    for (int32_t t = 0; t < num_tiles; ++t) {
        int32_t c = totUb.GetValue(t);
        int32_t t_start = running;
        running += c;
        int32_t t_end = running;
        int32_t cs = (t_start < max_pairs) ? t_start : max_pairs;
        int32_t ce = (t_end   < max_pairs) ? t_end   : max_pairs;
        int32_t cc = ce - cs;
        baseUb.SetValue(t, cs);
        rangesUb.SetValue(t * 2 + 0, cs);
        rangesUb.SetValue(t * 2 + 1, ce);
        cntsUb.SetValue(t, cc);
        if (cc > max_c) max_c = cc;
    }
    for (int32_t t = num_tiles; t < num_tiles_al; ++t) {
        baseUb.SetValue(t, 0);
        rangesUb.SetValue(t * 2 + 0, 0);
        rangesUb.SetValue(t * 2 + 1, 0);
        stilesUb.SetValue(t, 0);
    }

    // Compute power-of-two shift so max_c maps to bucket <= 255
    int32_t shift = 0;
    while ((max_c >> shift) >= NUM_BUCKETS) ++shift;

    // Count per bucket (descending: bucket 0 = largest!)
    for (int32_t t = 0; t < num_tiles; ++t) {
        int32_t b = (NUM_BUCKETS - 1) - (cntsUb.GetValue(t) >> shift);
        bktCnt.SetValue(b, bktCnt.GetValue(b) + 1);
    }
    int32_t acc = 0;
    for (int32_t b = 0; b < NUM_BUCKETS; ++b) {
        bktPos.SetValue(b, acc);
        acc += bktCnt.GetValue(b);
    }
    for (int32_t t = 0; t < num_tiles; ++t) {
        int32_t b = (NUM_BUCKETS - 1) - (cntsUb.GetValue(t) >> shift);
        int32_t p = bktPos.GetValue(b);
        bktPos.SetValue(b, p + 1);
        stilesUb.SetValue(p, t);
    }

    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::DataCopy(rangesGm, rangesUb, num_tiles_al * 2);
    AscendC::DataCopy(baseGm, baseUb, num_tiles_al);
    AscendC::DataCopy(stilesGm, stilesUb, num_tiles_al);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// Pass 3 (Round 15): Batched MTE2 Rects + Fused tile_base Add + Pipelined Scatter
// ============================================================================
extern "C" __global__ __aicore__ void gs3d_tile_scatter_kernel(
    GM_ADDR d_ord_gm,
    GM_ADDR rects_gm,
    GM_ADDR g_params_gm,
    GM_ADDR core_off_gm,
    GM_ADDR tile_base_gm,
    GM_ADDR out_sorted_params_gm,
    uint32_t P,
    int32_t grid_x,
    int32_t num_tiles,
    int32_t num_tiles_al,
    int32_t max_pairs)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<int32_t> _ordChk, _rectChk;
    _ordChk.SetGlobalBuffer((__gm__ int32_t*)d_ord_gm);
    _rectChk.SetGlobalBuffer((__gm__ int32_t*)rects_gm);
    uint32_t P_vis = FindVisibleCount(_ordChk, _rectChk, P);
    uint32_t chunk = (P_vis + blockNum - 1) / blockNum;
    uint32_t i_start = blockIdx * chunk;
    uint32_t i_end = i_start + chunk;
    if (i_end > P_vis) i_end = P_vis;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 96 * 1024);

    uint32_t off = 0;
    auto myOffUb   = UbAllocBin<int32_t>(ubBuf, static_cast<uint32_t>(num_tiles_al), off);
    auto tileBase  = UbAllocBin<int32_t>(ubBuf, static_cast<uint32_t>(num_tiles_al), off);
    auto ordUb     = UbAllocBin<int32_t>(ubBuf, BIN_BATCH, off);
    auto rectUb    = UbAllocBin<int32_t>(ubBuf, BIN_BATCH * 8, off);
    auto visG      = UbAllocBin<int32_t>(ubBuf, BIN_BATCH, off);
    auto visRect   = UbAllocBin<int32_t>(ubBuf, BIN_BATCH * 4, off);
    auto gpRing    = UbAllocBin<float>(ubBuf, BIN_BATCH * 16, off);

    AscendC::GlobalTensor<int32_t> ordGm, rectsGm, coreOffGm, baseGm;
    AscendC::GlobalTensor<float> gpGm, outSpGm;
    ordGm.SetGlobalBuffer((__gm__ int32_t*)d_ord_gm);
    rectsGm.SetGlobalBuffer((__gm__ int32_t*)rects_gm);
    coreOffGm.SetGlobalBuffer((__gm__ int32_t*)core_off_gm);
    baseGm.SetGlobalBuffer((__gm__ int32_t*)tile_base_gm);
    gpGm.SetGlobalBuffer((__gm__ float*)g_params_gm);
    outSpGm.SetGlobalBuffer((__gm__ float*)out_sorted_params_gm);

    // Load within-tile core offset + tile_base, fuse Add in 1 SIMD op!
    AscendC::DataCopy(myOffUb, coreOffGm[blockIdx * static_cast<uint32_t>(num_tiles_al)], num_tiles_al);
    AscendC::DataCopy(tileBase, baseGm, num_tiles_al);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Add(myOffUb, myOffUb, tileBase, num_tiles_al);
    AscendC::PipeBarrier<PIPE_ALL>();

    auto gpRingI32 = gpRing.ReinterpretCast<int32_t>();
    AscendC::DataCopyPadExtParams<int32_t> padCp{false, 0, 0, 0};
    AscendC::DataCopyExtParams rectCp{1, 16u, 0, 0, 0};

    for (uint32_t b0 = i_start; b0 < i_end; b0 += BIN_BATCH) {
        uint32_t curB = (b0 + BIN_BATCH <= i_end) ? BIN_BATCH : (i_end - b0);
        AscendC::DataCopyExtParams cp{1, curB * 4u, 0, 0, 0};
        AscendC::DataCopyPad(ordUb, ordGm[b0], cp, padCp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        // Load gp directly via 64B-aligned DataCopy (slots 9..13 already hold g_id, x0, x1, y0, y1!)
        for (uint32_t j = 0; j < curB; ++j) {
            int32_t g = ordUb.GetValue(j);
            AscendC::DataCopy(gpRing[j * 16], gpGm[static_cast<uint32_t>(g) * 16u], 16);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        for (uint32_t k = 0; k < curB; ++k) {
            int32_t x0 = gpRingI32.GetValue(k * 16 + 10);
            int32_t x1 = gpRingI32.GetValue(k * 16 + 11);
            if (x0 >= x1) continue;
            int32_t y0 = gpRingI32.GetValue(k * 16 + 12);
            int32_t y1 = gpRingI32.GetValue(k * 16 + 13);
            if (y0 >= y1) continue;
            auto gSlice = gpRing[k * 16];
            for (int32_t ty = y0; ty < y1; ++ty) {
                int32_t row = ty * grid_x;
                for (int32_t tx = x0; tx < x1; ++tx) {
                    int32_t tid = row + tx;
                    int32_t pos = myOffUb.GetValue(tid);
                    myOffUb.SetValue(tid, pos + 1);
                    if (pos < max_pairs) {
                        AscendC::DataCopy(outSpGm[static_cast<uint32_t>(pos) * 16u], gSlice, 16);
                    }
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    }
}

void gs3d_tile_hist_do(
    uint32_t blockDim, void* stream,
    uint8_t* d_ord, uint8_t* rects, uint8_t* out_tile_hist,
    uint32_t P, int32_t grid_x, int32_t num_tiles, int32_t num_tiles_al)
{
    gs3d_tile_hist_kernel<<<blockDim, nullptr, stream>>>(
        d_ord, rects, out_tile_hist, P, grid_x, num_tiles, num_tiles_al);
}

void gs3d_tile_scan_cores_do(
    uint32_t blockDim, void* stream,
    uint8_t* tile_hist, uint8_t* out_core_off, uint8_t* out_tile_totals,
    int32_t num_cores, int32_t num_tiles_al)
{
    gs3d_tile_scan_cores_kernel<<<blockDim, nullptr, stream>>>(
        tile_hist, out_core_off, out_tile_totals, num_cores, num_tiles_al);
}

void gs3d_tile_scan_final_do(
    void* stream,
    uint8_t* tile_totals, uint8_t* out_ranges, uint8_t* out_tile_base, uint8_t* out_sorted_tiles,
    int32_t num_tiles, int32_t num_tiles_al, int32_t max_pairs)
{
    gs3d_tile_scan_final_kernel<<<1, nullptr, stream>>>(
        tile_totals, out_ranges, out_tile_base, out_sorted_tiles,
        num_tiles, num_tiles_al, max_pairs);
}

void gs3d_tile_scatter_do(
    uint32_t blockDim, void* stream,
    uint8_t* d_ord, uint8_t* rects, uint8_t* g_params, uint8_t* core_off, uint8_t* tile_base, uint8_t* out_sorted_params,
    uint32_t P, int32_t grid_x, int32_t num_tiles, int32_t num_tiles_al, int32_t max_pairs)
{
    gs3d_tile_scatter_kernel<<<blockDim, nullptr, stream>>>(
        d_ord, rects, g_params, core_off, tile_base, out_sorted_params,
        P, grid_x, num_tiles, num_tiles_al, max_pairs);
}

// ============================================================================
// Round 21: Zero-Scatter Contiguous Binning (Contiguous 16KB MTE3 Expand +
//           Hardware FP32 Stable Sort + index_select Gather)
// ============================================================================
__aicore__ inline uint32_t FindVisibleSortedRects(
    AscendC::GlobalTensor<int32_t>& rectSortedGm,
    uint32_t P)
{
    uint32_t lo = 0, hi = P;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        int32_t x0 = rectSortedGm.GetValue(mid * 4u + 0u);
        int32_t x1 = rectSortedGm.GetValue(mid * 4u + 1u);
        if (x0 < x1) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

extern "C" __global__ __aicore__ void gs3d_expand_tile_keys_kernel(
    GM_ADDR d_ord_gm,
    GM_ADDR rects_sorted_gm,
    GM_ADDR offsets_gm,
    GM_ADDR out_tile_keys_gm,
    GM_ADDR out_g_ids_gm,
    uint32_t P,
    int32_t grid_x,
    int32_t total_pairs)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<int32_t> ordGm, rectGm, offGm, outGidGm;
    AscendC::GlobalTensor<float> outKeyGm;
    ordGm.SetGlobalBuffer((__gm__ int32_t*)d_ord_gm);
    rectGm.SetGlobalBuffer((__gm__ int32_t*)rects_sorted_gm);
    offGm.SetGlobalBuffer((__gm__ int32_t*)offsets_gm);
    outKeyGm.SetGlobalBuffer((__gm__ float*)out_tile_keys_gm);
    outGidGm.SetGlobalBuffer((__gm__ int32_t*)out_g_ids_gm);

    uint32_t chunk = (P + blockNum - 1) / blockNum;
    uint32_t i_start = blockIdx * chunk;
    uint32_t i_end = i_start + chunk;
    if (i_end > P) i_end = P;
    if (i_start >= i_end) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 64 * 1024);

    constexpr uint32_t EB = 256;
    constexpr int32_t OUT_BUF = 4096;
    uint32_t off = 0;
    auto ordUb    = UbAllocBin<int32_t>(ubBuf, EB, off);
    auto rectUb   = UbAllocBin<int32_t>(ubBuf, EB * 4, off);
    auto offUb    = UbAllocBin<int32_t>(ubBuf, EB, off);
    auto keyOutUb = UbAllocBin<float>(ubBuf, OUT_BUF, off);
    auto gidOutUb = UbAllocBin<int32_t>(ubBuf, OUT_BUF, off);

    AscendC::DataCopyPadExtParams<int32_t> padCp{false, 0, 0, 0};

    int32_t bufStart = 0;
    int32_t bufLen   = 0;

    for (uint32_t b0 = i_start; b0 < i_end; b0 += EB) {
        uint32_t curB = (b0 + EB <= i_end) ? EB : (i_end - b0);
        AscendC::DataCopyExtParams cp1{1, curB * 4u, 0, 0, 0};
        AscendC::DataCopyExtParams cp4{1, curB * 4u * 4u, 0, 0, 0};
        AscendC::DataCopyPad(ordUb,  ordGm[b0], cp1, padCp);
        AscendC::DataCopyPad(rectUb, rectGm[b0 * 4u], cp4, padCp);
        AscendC::DataCopyPad(offUb,  offGm[b0], cp1, padCp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        for (uint32_t j = 0; j < curB; ++j) {
            int32_t x0 = rectUb.GetValue(j * 4u + 0u);
            int32_t x1 = rectUb.GetValue(j * 4u + 1u);
            int32_t y0 = rectUb.GetValue(j * 4u + 2u);
            int32_t y1 = rectUb.GetValue(j * 4u + 3u);
            int32_t cnt = (x1 - x0) * (y1 - y0);
            if (cnt <= 0) continue;

            int32_t off1 = offUb.GetValue(j);
            int32_t off0 = off1 - cnt;
            if (off0 >= total_pairs) break;

            if (bufLen > 0 && (bufStart + bufLen != off0)) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                AscendC::DataCopyExtParams cpOut{1, static_cast<uint32_t>(bufLen) * 4u, 0, 0, 0};
                AscendC::DataCopyPad(outKeyGm[static_cast<uint32_t>(bufStart)], keyOutUb, cpOut);
                AscendC::DataCopyPad(outGidGm[static_cast<uint32_t>(bufStart)], gidOutUb, cpOut);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                bufLen = 0;
            }
            if (bufLen == 0) bufStart = off0;

            int32_t g_id = ordUb.GetValue(j);
            bool hit_cap = false;
            for (int32_t ty = y0; ty < y1 && !hit_cap; ++ty) {
                int32_t row = ty * grid_x;
                for (int32_t tx = x0; tx < x1; ++tx) {
                    if (bufStart + bufLen >= total_pairs) { hit_cap = true; break; }
                    keyOutUb.SetValue(bufLen, static_cast<float>(row + tx));
                    gidOutUb.SetValue(bufLen, g_id);
                    ++bufLen;
                    if (bufLen == OUT_BUF) {
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                        AscendC::DataCopyExtParams cpOut{1, static_cast<uint32_t>(OUT_BUF) * 4u, 0, 0, 0};
                        AscendC::DataCopyPad(outKeyGm[static_cast<uint32_t>(bufStart)], keyOutUb, cpOut);
                        AscendC::DataCopyPad(outGidGm[static_cast<uint32_t>(bufStart)], gidOutUb, cpOut);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                        bufStart += OUT_BUF;
                        bufLen = 0;
                    }
                }
            }
            if (hit_cap) break;
        }
    }

    if (bufLen > 0) {
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::DataCopyExtParams cpOut{1, static_cast<uint32_t>(bufLen) * 4u, 0, 0, 0};
        AscendC::DataCopyPad(outKeyGm[static_cast<uint32_t>(bufStart)], keyOutUb, cpOut);
        AscendC::DataCopyPad(outGidGm[static_cast<uint32_t>(bufStart)], gidOutUb, cpOut);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void gs3d_sorted_keys_to_ranges_kernel(
    GM_ADDR sorted_keys_gm,
    GM_ADDR out_ranges_gm,
    int32_t total_pairs,
    int32_t num_tiles)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    int32_t chunk = (total_pairs + static_cast<int32_t>(blockNum) - 1) / static_cast<int32_t>(blockNum);
    int32_t i_start = static_cast<int32_t>(blockIdx) * chunk;
    int32_t i_end = i_start + chunk;
    if (i_end > total_pairs) i_end = total_pairs;
    if (i_start >= i_end) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 32 * 1024);

    constexpr int32_t KB = 2048;
    uint32_t off = 0;
    auto keyUb = UbAllocBin<float>(ubBuf, KB, off);
    auto valUb = UbAllocBin<int32_t>(ubBuf, 8, off);

    AscendC::GlobalTensor<float> keysGm;
    AscendC::GlobalTensor<int32_t> rangesGm;
    keysGm.SetGlobalBuffer((__gm__ float*)sorted_keys_gm);
    rangesGm.SetGlobalBuffer((__gm__ int32_t*)out_ranges_gm);

    AscendC::DataCopyPadExtParams<float> padCp{false, 0, 0, 0.0f};
    AscendC::DataCopyExtParams cpOne{1, 4u, 0, 0, 0};

    int32_t prev_k = -1;
    if (i_start > 0) {
        AscendC::DataCopyPad(keyUb, keysGm[static_cast<uint32_t>(i_start - 1)], cpOne, padCp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        prev_k = static_cast<int32_t>(keyUb.GetValue(0));
    }

    for (int32_t b0 = i_start; b0 < i_end; b0 += KB) {
        int32_t curB = (b0 + KB <= i_end) ? KB : (i_end - b0);
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(curB) * 4u, 0, 0, 0};
        AscendC::DataCopyPad(keyUb, keysGm[static_cast<uint32_t>(b0)], cp, padCp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        for (int32_t j = 0; j < curB; ++j) {
            int32_t k = static_cast<int32_t>(keyUb.GetValue(j));
            if (k != prev_k) {
                int32_t pos = b0 + j;
                valUb.SetValue(0, pos);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                if (prev_k >= 0 && prev_k < num_tiles) {
                    AscendC::DataCopyPad(rangesGm[static_cast<uint32_t>(prev_k) * 2u + 1u], valUb, cpOne);
                }
                if (k >= 0 && k < num_tiles) {
                    AscendC::DataCopyPad(rangesGm[static_cast<uint32_t>(k) * 2u + 0u], valUb, cpOne);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                prev_k = k;
            }
        }
    }

    if (i_end == total_pairs && prev_k >= 0 && prev_k < num_tiles) {
        valUb.SetValue(0, total_pairs);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::DataCopyPad(rangesGm[static_cast<uint32_t>(prev_k) * 2u + 1u], valUb, cpOne);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void gs3d_ranges_to_ltf_kernel(
    GM_ADDR ranges_gm,
    GM_ADDR out_sorted_tiles_gm,
    int32_t num_tiles,
    int32_t num_tiles_al)
{
    if (AscendC::GetBlockIdx() != 0) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 160 * 1024);

    uint32_t off = 0;
    auto rangesUb = UbAllocBin<int32_t>(ubBuf, static_cast<uint32_t>(num_tiles_al * 2), off);
    auto cntsUb   = UbAllocBin<int32_t>(ubBuf, static_cast<uint32_t>(num_tiles_al), off);
    auto stilesUb = UbAllocBin<int32_t>(ubBuf, static_cast<uint32_t>(num_tiles_al), off);
    auto bktCnt   = UbAllocBin<int32_t>(ubBuf, NUM_BUCKETS, off);
    auto bktPos   = UbAllocBin<int32_t>(ubBuf, NUM_BUCKETS, off);

    AscendC::GlobalTensor<int32_t> rangesGm, stilesGm;
    rangesGm.SetGlobalBuffer((__gm__ int32_t*)ranges_gm);
    stilesGm.SetGlobalBuffer((__gm__ int32_t*)out_sorted_tiles_gm);

    AscendC::DataCopy(rangesUb, rangesGm, num_tiles_al * 2);
    AscendC::Duplicate(bktCnt, 0, NUM_BUCKETS);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    int32_t max_c = 1;
    for (int32_t t = 0; t < num_tiles; ++t) {
        int32_t cc = rangesUb.GetValue(t * 2 + 1) - rangesUb.GetValue(t * 2 + 0);
        if (cc < 0) cc = 0;
        cntsUb.SetValue(t, cc);
        if (cc > max_c) max_c = cc;
    }
    for (int32_t t = num_tiles; t < num_tiles_al; ++t) {
        stilesUb.SetValue(t, 0);
    }

    int32_t shift = 0;
    while ((max_c >> shift) >= NUM_BUCKETS) ++shift;

    for (int32_t t = 0; t < num_tiles; ++t) {
        int32_t b = (NUM_BUCKETS - 1) - (cntsUb.GetValue(t) >> shift);
        bktCnt.SetValue(b, bktCnt.GetValue(b) + 1);
    }
    int32_t acc = 0;
    for (int32_t b = 0; b < NUM_BUCKETS; ++b) {
        bktPos.SetValue(b, acc);
        acc += bktCnt.GetValue(b);
    }
    for (int32_t t = 0; t < num_tiles; ++t) {
        int32_t b = (NUM_BUCKETS - 1) - (cntsUb.GetValue(t) >> shift);
        int32_t p = bktPos.GetValue(b);
        bktPos.SetValue(b, p + 1);
        stilesUb.SetValue(p, t);
    }

    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::DataCopy(stilesGm, stilesUb, num_tiles_al);
    AscendC::PipeBarrier<PIPE_ALL>();
}

void gs3d_expand_tile_keys_do(
    uint32_t blockDim, void* stream,
    uint8_t* d_ord, uint8_t* rects_sorted, uint8_t* offsets,
    uint8_t* out_tile_keys, uint8_t* out_g_ids,
    uint32_t P, int32_t grid_x, int32_t total_pairs)
{
    gs3d_expand_tile_keys_kernel<<<blockDim, nullptr, stream>>>(
        d_ord, rects_sorted, offsets, out_tile_keys, out_g_ids, P, grid_x, total_pairs);
}

void gs3d_sorted_keys_to_ranges_do(
    uint32_t blockDim, void* stream,
    uint8_t* sorted_keys, uint8_t* out_ranges,
    int32_t total_pairs, int32_t num_tiles)
{
    gs3d_sorted_keys_to_ranges_kernel<<<blockDim, nullptr, stream>>>(
        sorted_keys, out_ranges, total_pairs, num_tiles);
}

void gs3d_ranges_to_ltf_do(
    void* stream,
    uint8_t* ranges, uint8_t* out_sorted_tiles,
    int32_t num_tiles, int32_t num_tiles_al)
{
    gs3d_ranges_to_ltf_kernel<<<1, nullptr, stream>>>(
        ranges, out_sorted_tiles, num_tiles, num_tiles_al);
}

// ============================================================================
// Round 21b: 48-Core Fused Rect-Touched + 2-Pass Prefix Sum (replaces 9.25ms AiCpu cumsum -> 0.05ms!)
// ============================================================================
extern "C" __global__ __aicore__ void gs3d_rect_touched_scan1_kernel(
    GM_ADDR rects_sorted_gm,
    GM_ADDR out_offsets_gm,
    GM_ADDR out_core_totals_gm,
    uint32_t P)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 32 * 1024);

    constexpr uint32_t SB = 1024;
    uint32_t off = 0;
    auto rectUb = UbAllocBin<int32_t>(ubBuf, SB * 4, off);
    auto offUb  = UbAllocBin<int32_t>(ubBuf, SB, off);
    auto totUb  = UbAllocBin<int32_t>(ubBuf, 8, off);

    AscendC::GlobalTensor<int32_t> rectGm, offGm, totGm;
    rectGm.SetGlobalBuffer((__gm__ int32_t*)rects_sorted_gm);
    offGm.SetGlobalBuffer((__gm__ int32_t*)out_offsets_gm);
    totGm.SetGlobalBuffer((__gm__ int32_t*)out_core_totals_gm);

    uint32_t chunk = (P + blockNum - 1) / blockNum;
    uint32_t i_start = blockIdx * chunk;
    uint32_t i_end = i_start + chunk;
    if (i_end > P) i_end = P;

    AscendC::DataCopyPadExtParams<int32_t> padCp{false, 0, 0, 0};
    int32_t acc = 0;

    if (i_start < i_end) {
        for (uint32_t b0 = i_start; b0 < i_end; b0 += SB) {
            uint32_t curB = (b0 + SB <= i_end) ? SB : (i_end - b0);
            AscendC::DataCopyExtParams cp4{1, curB * 4u * 4u, 0, 0, 0};
            AscendC::DataCopyExtParams cp1{1, curB * 4u, 0, 0, 0};
            AscendC::DataCopyPad(rectUb, rectGm[b0 * 4u], cp4, padCp);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

            for (uint32_t j = 0; j < curB; ++j) {
                int32_t x0 = rectUb.GetValue(j * 4u + 0u);
                int32_t x1 = rectUb.GetValue(j * 4u + 1u);
                int32_t y0 = rectUb.GetValue(j * 4u + 2u);
                int32_t y1 = rectUb.GetValue(j * 4u + 3u);
                int32_t cnt = (x1 - x0) * (y1 - y0);
                if (cnt > 0) acc += cnt;
                offUb.SetValue(j, acc);
            }

            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::DataCopyPad(offGm[b0], offUb, cp1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }

    totUb.SetValue(0, acc);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::DataCopyExtParams cpOne{1, 4u, 0, 0, 0};
    AscendC::DataCopyPad(totGm[blockIdx], totUb, cpOne);
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void gs3d_scan2_add_kernel(
    GM_ADDR offsets_gm,
    GM_ADDR core_totals_gm,
    GM_ADDR out_total_pairs_gm,
    uint32_t P)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 32 * 1024);

    constexpr uint32_t SB = 4096;
    uint32_t off = 0;
    auto offUb    = UbAllocBin<int32_t>(ubBuf, SB, off);
    auto totUb    = UbAllocBin<int32_t>(ubBuf, 64, off);
    auto outTotUb = UbAllocBin<int32_t>(ubBuf, 8, off);

    AscendC::GlobalTensor<int32_t> offGm, coreTotGm, outTotGm;
    offGm.SetGlobalBuffer((__gm__ int32_t*)offsets_gm);
    coreTotGm.SetGlobalBuffer((__gm__ int32_t*)core_totals_gm);
    outTotGm.SetGlobalBuffer((__gm__ int32_t*)out_total_pairs_gm);

    AscendC::DataCopyPadExtParams<int32_t> padCp{false, 0, 0, 0};
    AscendC::DataCopyExtParams cpTot{1, blockNum * 4u, 0, 0, 0};
    AscendC::DataCopyPad(totUb, coreTotGm, cpTot, padCp);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    int32_t my_base = 0;
    int32_t grand_total = 0;
    for (uint32_t c = 0; c < blockNum; ++c) {
        int32_t v = totUb.GetValue(c);
        if (c < blockIdx) my_base += v;
        grand_total += v;
    }

    if (blockIdx == 0) {
        outTotUb.SetValue(0, grand_total);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::DataCopyExtParams cpOne{1, 4u, 0, 0, 0};
        AscendC::DataCopyPad(outTotGm, outTotUb, cpOne);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }

    uint32_t chunk = (P + blockNum - 1) / blockNum;
    uint32_t i_start = blockIdx * chunk;
    uint32_t i_end = i_start + chunk;
    if (i_end > P) i_end = P;

    if (my_base > 0 && i_start < i_end) {
        for (uint32_t b0 = i_start; b0 < i_end; b0 += SB) {
            uint32_t curB = (b0 + SB <= i_end) ? SB : (i_end - b0);
            uint32_t curB_al = ((curB + 7u) / 8u) * 8u;
            AscendC::DataCopyExtParams cp1{1, curB * 4u, 0, 0, 0};
            AscendC::DataCopyPad(offUb, offGm[b0], cp1, padCp);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

            AscendC::Adds(offUb, offUb, my_base, curB_al);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyPad(offGm[b0], offUb, cp1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

void gs3d_rect_touched_scan1_do(
    uint32_t blockDim, void* stream,
    uint8_t* rects_sorted, uint8_t* out_offsets, uint8_t* out_core_totals,
    uint32_t P)
{
    gs3d_rect_touched_scan1_kernel<<<blockDim, nullptr, stream>>>(
        rects_sorted, out_offsets, out_core_totals, P);
}

void gs3d_scan2_add_do(
    uint32_t blockDim, void* stream,
    uint8_t* offsets, uint8_t* core_totals, uint8_t* out_total_pairs,
    uint32_t P)
{
    gs3d_scan2_add_kernel<<<blockDim, nullptr, stream>>>(
        offsets, core_totals, out_total_pairs, P);
}
