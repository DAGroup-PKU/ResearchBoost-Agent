#include "kernel_operator.h"

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAlloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

__aicore__ inline void RoPENormOneFwd(
    AscendC::LocalTensor<bfloat16_t>& inUb,
    AscendC::LocalTensor<bfloat16_t>& outUb,
    AscendC::LocalTensor<float>& cosF,
    AscendC::LocalTensor<float>& sinF,
    AscendC::LocalTensor<float>& xF,
    AscendC::LocalTensor<float>& yF,
    AscendC::LocalTensor<float>& sqF,
    AscendC::LocalTensor<float>& rstdF,
    AscendC::LocalTensor<float>& brcbF,
    uint32_t cur_t, uint32_t H, float eps)
{
    constexpr uint32_t D = 128;
    constexpr uint32_t D2 = 64;
    uint32_t cur_rows = cur_t * H;
    uint32_t cur_el = cur_rows * D;
    uint32_t rows_pad8 = ((cur_rows + 7u) / 8u) * 8u;

    AscendC::BinaryRepeatParams rpBcast(1, 1, 1, 16, 16, 0);
    AscendC::BinaryRepeatParams rpSame(1, 1, 1, 16, 16, 16);
    AscendC::BinaryRepeatParams rpRowScalar(1, 1, 0, 16, 16, 1);

    AscendC::Cast(xF, inUb, AscendC::RoundMode::CAST_NONE, cur_el);
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t ti = 0; ti < cur_t; ++ti) {
        uint32_t ro = ti * H * D;
        uint32_t co = ti * D2;
        AscendC::Mul(yF[ro],       xF[ro],       cosF[co], 64, static_cast<uint8_t>(H), rpBcast);
        AscendC::Mul(sqF[ro],      xF[ro + D2],  sinF[co], 64, static_cast<uint8_t>(H), rpBcast);
        AscendC::Mul(yF[ro + D2],  xF[ro + D2],  cosF[co], 64, static_cast<uint8_t>(H), rpBcast);
        AscendC::Mul(sqF[ro + D2], xF[ro],       sinF[co], 64, static_cast<uint8_t>(H), rpBcast);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(yF[0],  yF[0],  sqF[0],  64, static_cast<uint8_t>(cur_rows), rpSame);
    AscendC::Sub(yF[D2], yF[D2], sqF[D2], 64, static_cast<uint8_t>(cur_rows), rpSame);
    AscendC::PipeBarrier<PIPE_V>();

    // Zero-scalar-loop RMSNorm: sqF = yF^2, fold 2nd half [64..127] into 1st half [0..63], WholeReduceSum with srcRepStride=16!
    AscendC::Mul(sqF, yF, yF, cur_el);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(sqF[0], sqF[0], sqF[D2], 64, static_cast<uint8_t>(cur_rows), rpSame);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(rstdF, sqF, 64, static_cast<int32_t>(cur_rows), 1, 1, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(rstdF, rstdF, 1.0f / 128.0f, rows_pad8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(rstdF, rstdF, eps, rows_pad8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Rsqrt(rstdF, rstdF, rows_pad8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(brcbF, rstdF, static_cast<uint8_t>(rows_pad8 / 8u), {1, 8});
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Mul(yF[0],  yF[0],  brcbF, 64, static_cast<uint8_t>(cur_rows), rpRowScalar);
    AscendC::Mul(yF[D2], yF[D2], brcbF, 64, static_cast<uint8_t>(cur_rows), rpRowScalar);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(outUb, yF, AscendC::RoundMode::CAST_RINT, cur_el);
}

__aicore__ inline void RoPENormOneBwd(
    AscendC::LocalTensor<bfloat16_t>& yUb,
    AscendC::LocalTensor<bfloat16_t>& gUb,
    AscendC::LocalTensor<float>& rstdF,
    AscendC::LocalTensor<bfloat16_t>& dxUb,
    AscendC::LocalTensor<float>& cosF,
    AscendC::LocalTensor<float>& sinF,
    AscendC::LocalTensor<float>& yF,
    AscendC::LocalTensor<float>& gF,
    AscendC::LocalTensor<float>& tmpF,
    AscendC::LocalTensor<float>& dxF,
    AscendC::LocalTensor<float>& meanF,
    AscendC::LocalTensor<float>& brcbMean,
    AscendC::LocalTensor<float>& brcbRstd,
    uint32_t cur_t, uint32_t H)
{
    constexpr uint32_t D = 128;
    constexpr uint32_t D2 = 64;
    uint32_t cur_rows = cur_t * H;
    uint32_t cur_el = cur_rows * D;
    uint32_t rows_pad8 = ((cur_rows + 7u) / 8u) * 8u;

    AscendC::BinaryRepeatParams rpBcast(1, 1, 1, 16, 16, 0);
    AscendC::BinaryRepeatParams rpSame(1, 1, 1, 16, 16, 16);
    AscendC::BinaryRepeatParams rpRowScalar(1, 1, 0, 16, 16, 1);

    AscendC::Cast(yF, yUb, AscendC::RoundMode::CAST_NONE, cur_el);
    AscendC::Cast(gF, gUb, AscendC::RoundMode::CAST_NONE, cur_el);
    AscendC::PipeBarrier<PIPE_V>();

    // Zero-scalar-loop dot(y, g) / 128
    AscendC::Mul(tmpF, yF, gF, cur_el);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(tmpF[0], tmpF[0], tmpF[D2], 64, static_cast<uint8_t>(cur_rows), rpSame);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(meanF, tmpF, 64, static_cast<int32_t>(cur_rows), 1, 1, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(meanF, meanF, 1.0f / 128.0f, rows_pad8);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Brcb(brcbMean, meanF, static_cast<uint8_t>(rows_pad8 / 8u), {1, 8});
    AscendC::Brcb(brcbRstd, rstdF, static_cast<uint8_t>(rows_pad8 / 8u), {1, 8});
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Mul(tmpF[0],  yF[0],  brcbMean, 64, static_cast<uint8_t>(cur_rows), rpRowScalar);
    AscendC::Mul(tmpF[D2], yF[D2], brcbMean, 64, static_cast<uint8_t>(cur_rows), rpRowScalar);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(gF, gF, tmpF, cur_el);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(gF[0],  gF[0],  brcbRstd, 64, static_cast<uint8_t>(cur_rows), rpRowScalar);
    AscendC::Mul(gF[D2], gF[D2], brcbRstd, 64, static_cast<uint8_t>(cur_rows), rpRowScalar);
    AscendC::PipeBarrier<PIPE_V>();

    // Inverse RoPE
    for (uint32_t ti = 0; ti < cur_t; ++ti) {
        uint32_t ro = ti * H * D;
        uint32_t co = ti * D2;
        AscendC::Mul(dxF[ro],       gF[ro],       cosF[co], 64, static_cast<uint8_t>(H), rpBcast);
        AscendC::Mul(tmpF[ro],      gF[ro + D2],  sinF[co], 64, static_cast<uint8_t>(H), rpBcast);
        AscendC::Mul(dxF[ro + D2],  gF[ro + D2],  cosF[co], 64, static_cast<uint8_t>(H), rpBcast);
        AscendC::Mul(tmpF[ro + D2], gF[ro],       sinF[co], 64, static_cast<uint8_t>(H), rpBcast);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(dxF[0],  dxF[0],  tmpF[0],  64, static_cast<uint8_t>(cur_rows), rpSame);
    AscendC::Add(dxF[D2], dxF[D2], tmpF[D2], 64, static_cast<uint8_t>(cur_rows), rpSame);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(dxUb, dxF, AscendC::RoundMode::CAST_RINT, cur_el);
}

// ============================================================================
// Kernel 1A: TQue<2> Double-Buffered Zero-Scalar-Loop QKV Split + RoPE + QK-Norm Fwd
// UB: ~112 KB <= 192 KB (TILE_T = 2)
// ============================================================================
extern "C" __global__ __aicore__ void fused_qkv_rope_norm_fwd_kernel(
    GM_ADDR qkv_addr, GM_ADDR cos_addr, GM_ADDR sin_addr,
    GM_ADDR q_out_addr, GM_ADDR k_out_addr, GM_ADDR v_out_addr,
    GM_ADDR q_rstd_addr, GM_ADDR k_rstd_addr,
    uint32_t B, uint32_t T, uint32_t H, float eps)
{
    constexpr uint32_t D = 128;
    constexpr uint32_t D2 = 64;
    constexpr uint32_t TILE_T = 2;

    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    uint64_t total_el = static_cast<uint64_t>(B) * T * H * D;
    uint64_t total_rows = static_cast<uint64_t>(B) * T * H;
    AscendC::GlobalTensor<bfloat16_t> qkvGm, cosGm, sinGm, qOutGm, kOutGm, vOutGm;
    AscendC::GlobalTensor<float> qRstdGm, kRstdGm;
    qkvGm.SetGlobalBuffer((__gm__ bfloat16_t*)qkv_addr, total_el * 3u);
    cosGm.SetGlobalBuffer((__gm__ bfloat16_t*)cos_addr, static_cast<uint64_t>(T) * D2);
    sinGm.SetGlobalBuffer((__gm__ bfloat16_t*)sin_addr, static_cast<uint64_t>(T) * D2);
    qOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_out_addr, total_el);
    kOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_out_addr, total_el);
    vOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_out_addr, total_el);
    qRstdGm.SetGlobalBuffer((__gm__ float*)q_rstd_addr, total_rows);
    kRstdGm.SetGlobalBuffer((__gm__ float*)k_rstd_addr, total_rows);

    uint32_t hd = H * D;
    uint32_t max_rows = TILE_T * H;   // 24
    uint32_t max_el = max_rows * D;   // 3072
    uint32_t rstd_pad = ((max_rows + 7u) / 8u) * 8u; // 24

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> qkvInQ, csInQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qkvOutQ, rstdOutQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(qkvInQ,   2, 3u * max_el * sizeof(bfloat16_t));       // 36 KB
    pipe.InitBuffer(csInQ,    2, 2u * TILE_T * D2 * sizeof(bfloat16_t));  // 1 KB
    pipe.InitBuffer(qkvOutQ,  2, 3u * max_el * sizeof(bfloat16_t));       // 36 KB
    pipe.InitBuffer(rstdOutQ, 2, 2u * rstd_pad * sizeof(float));          // 384 B
    pipe.InitBuffer(buf, 44 * 1024);                                      // 44 KB
    // Total ~118 KB << 192 KB!

    uint32_t off = 0;
    auto xF    = UbAlloc<float>(buf, max_el, off);
    auto yF    = UbAlloc<float>(buf, max_el, off);
    auto sqF   = UbAlloc<float>(buf, max_el, off);
    auto cosF  = UbAlloc<float>(buf, TILE_T * D2, off);
    auto sinF  = UbAlloc<float>(buf, TILE_T * D2, off);
    auto brcbF = UbAlloc<float>(buf, max_rows * 8 + 64, off);

    uint32_t n_t_tiles = (T + TILE_T - 1u) / TILE_T;
    uint32_t total_tiles = B * n_t_tiles;

    for (uint32_t tile = blkIdx; tile < total_tiles; tile += blkNum) {
        uint32_t b = tile / n_t_tiles;
        uint32_t t0 = (tile % n_t_tiles) * TILE_T;
        uint32_t cur_t = (t0 + TILE_T <= T) ? TILE_T : (T - t0);
        uint32_t cur_rows = cur_t * H;
        uint32_t cur_el = cur_rows * D;
        uint32_t rows_pad8 = ((cur_rows + 7u) / 8u) * 8u;

        uint64_t tok_base = static_cast<uint64_t>(b) * T + t0;
        uint64_t qkv_base = tok_base * (3u * hd);
        uint64_t out_base = tok_base * hd;
        uint64_t row_base = tok_base * H;

        auto qkvUb = qkvInQ.AllocTensor<bfloat16_t>();
        auto csUb  = csInQ.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(qkvUb, qkvGm[qkv_base], 3u * cur_el);
        AscendC::DataCopy(csUb[0],           cosGm[static_cast<uint64_t>(t0) * D2], cur_t * D2);
        AscendC::DataCopy(csUb[TILE_T * D2], sinGm[static_cast<uint64_t>(t0) * D2], cur_t * D2);
        qkvInQ.EnQue(qkvUb);
        csInQ.EnQue(csUb);

        qkvUb = qkvInQ.DeQue<bfloat16_t>();
        csUb  = csInQ.DeQue<bfloat16_t>();
        auto outUb  = qkvOutQ.AllocTensor<bfloat16_t>();
        auto rstdUb = rstdOutQ.AllocTensor<float>();

        auto qOutUb  = outUb[0];
        auto kOutUb  = outUb[max_el];
        auto vOutUb  = outUb[2u * max_el];
        auto qRstdUb = rstdUb[0];
        auto kRstdUb = rstdUb[rstd_pad];

        AscendC::Cast(cosF, csUb[0],           AscendC::RoundMode::CAST_NONE, cur_t * D2);
        AscendC::Cast(sinF, csUb[TILE_T * D2], AscendC::RoundMode::CAST_NONE, cur_t * D2);
        csInQ.FreeTensor(csUb);

        for (uint32_t ti = 0; ti < cur_t; ++ti) {
            AscendC::DataCopy(qOutUb[ti * hd], qkvUb[ti * 3u * hd], hd);
            AscendC::DataCopy(kOutUb[ti * hd], qkvUb[ti * 3u * hd + hd], hd);
            AscendC::DataCopy(vOutUb[ti * hd], qkvUb[ti * 3u * hd + 2u * hd], hd);
        }
        qkvInQ.FreeTensor(qkvUb);
        AscendC::PipeBarrier<PIPE_V>();

        RoPENormOneFwd(qOutUb, qOutUb, cosF, sinF, xF, yF, sqF, qRstdUb, brcbF, cur_t, H, eps);
        RoPENormOneFwd(kOutUb, kOutUb, cosF, sinF, xF, yF, sqF, kRstdUb, brcbF, cur_t, H, eps);
        qkvOutQ.EnQue(outUb);
        rstdOutQ.EnQue(rstdUb);

        outUb  = qkvOutQ.DeQue<bfloat16_t>();
        rstdUb = rstdOutQ.DeQue<float>();
        AscendC::DataCopy(qOutGm[out_base], outUb[0],          cur_el);
        AscendC::DataCopy(kOutGm[out_base], outUb[max_el],     cur_el);
        AscendC::DataCopy(vOutGm[out_base], outUb[2u * max_el],cur_el);
        AscendC::DataCopy(qRstdGm[row_base], rstdUb[0],        rows_pad8);
        AscendC::DataCopy(kRstdGm[row_base], rstdUb[rstd_pad], rows_pad8);
        qkvOutQ.FreeTensor(outUb);
        rstdOutQ.FreeTensor(rstdUb);
    }
}

// ============================================================================
// Kernel 1B: TQue<2> Double-Buffered Zero-Scalar-Loop QKV RoPE + QK-Norm Bwd
// UB: ~154 KB <= 192 KB (TILE_T = 2)
// ============================================================================
extern "C" __global__ __aicore__ void fused_qkv_rope_norm_bwd_kernel(
    GM_ADDR q_out_addr, GM_ADDR k_out_addr,
    GM_ADDR dq_in_addr, GM_ADDR dk_in_addr, GM_ADDR dv_in_addr,
    GM_ADDR q_rstd_addr, GM_ADDR k_rstd_addr,
    GM_ADDR cos_addr, GM_ADDR sin_addr,
    GM_ADDR dqkv_addr,
    uint32_t B, uint32_t T, uint32_t H)
{
    constexpr uint32_t D = 128;
    constexpr uint32_t D2 = 64;
    constexpr uint32_t TILE_T = 2;

    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    uint64_t total_el = static_cast<uint64_t>(B) * T * H * D;
    uint64_t total_rows = static_cast<uint64_t>(B) * T * H;
    AscendC::GlobalTensor<bfloat16_t> qOutGm, kOutGm, dqInGm, dkInGm, dvInGm, cosGm, sinGm, dqkvGm;
    AscendC::GlobalTensor<float> qRstdGm, kRstdGm;
    qOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_out_addr, total_el);
    kOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_out_addr, total_el);
    dqInGm.SetGlobalBuffer((__gm__ bfloat16_t*)dq_in_addr, total_el);
    dkInGm.SetGlobalBuffer((__gm__ bfloat16_t*)dk_in_addr, total_el);
    dvInGm.SetGlobalBuffer((__gm__ bfloat16_t*)dv_in_addr, total_el);
    qRstdGm.SetGlobalBuffer((__gm__ float*)q_rstd_addr, total_rows);
    kRstdGm.SetGlobalBuffer((__gm__ float*)k_rstd_addr, total_rows);
    cosGm.SetGlobalBuffer((__gm__ bfloat16_t*)cos_addr, static_cast<uint64_t>(T) * D2);
    sinGm.SetGlobalBuffer((__gm__ bfloat16_t*)sin_addr, static_cast<uint64_t>(T) * D2);
    dqkvGm.SetGlobalBuffer((__gm__ bfloat16_t*)dqkv_addr, total_el * 3u);

    uint32_t hd = H * D;
    uint32_t max_rows = TILE_T * H;   // 24
    uint32_t max_el = max_rows * D;   // 3072
    uint32_t rstd_pad = ((max_rows + 7u) / 8u) * 8u;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ, rstdInQ, csInQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(inQ,     2, 5u * max_el * sizeof(bfloat16_t));       // 60 KB
    pipe.InitBuffer(rstdInQ, 2, 2u * rstd_pad * sizeof(float));          // 384 B
    pipe.InitBuffer(csInQ,   2, 2u * TILE_T * D2 * sizeof(bfloat16_t));  // 1 KB
    pipe.InitBuffer(outQ,    2, 3u * max_el * sizeof(bfloat16_t));       // 36 KB
    pipe.InitBuffer(buf, 56 * 1024);                                     // 56 KB
    // Total ~154 KB <= 192 KB!

    uint32_t off = 0;
    auto yF       = UbAlloc<float>(buf, max_el, off);
    auto gF       = UbAlloc<float>(buf, max_el, off);
    auto tmpF     = UbAlloc<float>(buf, max_el, off);
    auto dxF      = UbAlloc<float>(buf, max_el, off);
    auto cosF     = UbAlloc<float>(buf, TILE_T * D2, off);
    auto sinF     = UbAlloc<float>(buf, TILE_T * D2, off);
    auto meanF    = UbAlloc<float>(buf, max_rows + 16, off);
    auto brcbMean = UbAlloc<float>(buf, max_rows * 8 + 64, off);
    auto brcbRstd = UbAlloc<float>(buf, max_rows * 8 + 64, off);

    uint32_t n_t_tiles = (T + TILE_T - 1u) / TILE_T;
    uint32_t total_tiles = B * n_t_tiles;

    for (uint32_t tile = blkIdx; tile < total_tiles; tile += blkNum) {
        uint32_t b = tile / n_t_tiles;
        uint32_t t0 = (tile % n_t_tiles) * TILE_T;
        uint32_t cur_t = (t0 + TILE_T <= T) ? TILE_T : (T - t0);
        uint32_t cur_rows = cur_t * H;
        uint32_t cur_el = cur_rows * D;
        uint32_t rows_pad8 = ((cur_rows + 7u) / 8u) * 8u;

        uint64_t tok_base = static_cast<uint64_t>(b) * T + t0;
        uint64_t in_base = tok_base * hd;
        uint64_t dqkv_base = tok_base * (3u * hd);
        uint64_t row_base = tok_base * H;

        auto inUb   = inQ.AllocTensor<bfloat16_t>();
        auto rstdUb = rstdInQ.AllocTensor<float>();
        auto csUb   = csInQ.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(inUb[0],           qOutGm[in_base], cur_el);
        AscendC::DataCopy(inUb[max_el],      kOutGm[in_base], cur_el);
        AscendC::DataCopy(inUb[2u * max_el], dqInGm[in_base], cur_el);
        AscendC::DataCopy(inUb[3u * max_el], dkInGm[in_base], cur_el);
        AscendC::DataCopy(inUb[4u * max_el], dvInGm[in_base], cur_el);
        AscendC::DataCopy(rstdUb[0],         qRstdGm[row_base], rows_pad8);
        AscendC::DataCopy(rstdUb[rstd_pad],  kRstdGm[row_base], rows_pad8);
        AscendC::DataCopy(csUb[0],           cosGm[static_cast<uint64_t>(t0) * D2], cur_t * D2);
        AscendC::DataCopy(csUb[TILE_T * D2], sinGm[static_cast<uint64_t>(t0) * D2], cur_t * D2);
        inQ.EnQue(inUb);
        rstdInQ.EnQue(rstdUb);
        csInQ.EnQue(csUb);

        inUb   = inQ.DeQue<bfloat16_t>();
        rstdUb = rstdInQ.DeQue<float>();
        csUb   = csInQ.DeQue<bfloat16_t>();
        auto dqkvUb = outQ.AllocTensor<bfloat16_t>();

        auto qyUb = inUb[0];
        auto kyUb = inUb[max_el];
        auto qgUb = inUb[2u * max_el];
        auto kgUb = inUb[3u * max_el];
        auto dvUb = inUb[4u * max_el];
        auto qRstdUb = rstdUb[0];
        auto kRstdUb = rstdUb[rstd_pad];

        AscendC::Cast(cosF, csUb[0],           AscendC::RoundMode::CAST_NONE, cur_t * D2);
        AscendC::Cast(sinF, csUb[TILE_T * D2], AscendC::RoundMode::CAST_NONE, cur_t * D2);
        csInQ.FreeTensor(csUb);
        AscendC::PipeBarrier<PIPE_V>();

        RoPENormOneBwd(qyUb, qgUb, qRstdUb, qyUb, cosF, sinF, yF, gF, tmpF, dxF, meanF, brcbMean, brcbRstd, cur_t, H);
        RoPENormOneBwd(kyUb, kgUb, kRstdUb, kyUb, cosF, sinF, yF, gF, tmpF, dxF, meanF, brcbMean, brcbRstd, cur_t, H);
        rstdInQ.FreeTensor(rstdUb);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t ti = 0; ti < cur_t; ++ti) {
            AscendC::DataCopy(dqkvUb[ti * 3u * hd],           qyUb[ti * hd], hd);
            AscendC::DataCopy(dqkvUb[ti * 3u * hd + hd],      kyUb[ti * hd], hd);
            AscendC::DataCopy(dqkvUb[ti * 3u * hd + 2u * hd], dvUb[ti * hd], hd);
        }
        inQ.FreeTensor(inUb);
        outQ.EnQue(dqkvUb);

        dqkvUb = outQ.DeQue<bfloat16_t>();
        AscendC::DataCopy(dqkvGm[dqkv_base], dqkvUb, 3u * cur_el);
        outQ.FreeTensor(dqkvUb);
    }
}

// ============================================================================
// Kernel 2A: TQue<2> True Double-Buffered ReLU^2 Forward!
// ============================================================================
extern "C" __global__ __aicore__ void fused_relu2_fwd_kernel(
    GM_ADDR x_addr, GM_ADDR r_addr, GM_ADDR h_addr, uint64_t total_el)
{
    constexpr uint32_t TILE = 4096;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<bfloat16_t> xGm, rGm, hGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr, total_el);
    rGm.SetGlobalBuffer((__gm__ bfloat16_t*)r_addr, total_el);
    hGm.SetGlobalBuffer((__gm__ bfloat16_t*)h_addr, total_el);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outRQ, outHQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;
    pipe.InitBuffer(inQ, 2, TILE * sizeof(bfloat16_t));    // 16 KB
    pipe.InitBuffer(outRQ, 2, TILE * sizeof(bfloat16_t));  // 16 KB
    pipe.InitBuffer(outHQ, 2, TILE * sizeof(bfloat16_t));  // 16 KB
    pipe.InitBuffer(tmpBuf, 2 * TILE * sizeof(float));     // 32 KB
    // Total = 80 KB << 192 KB!

    auto xF = tmpBuf.Get<float>(TILE);
    auto hF = tmpBuf.GetWithOffset<float>(TILE, TILE * sizeof(float));

    uint64_t n_tiles = (total_el + TILE - 1) / TILE;
    for (uint64_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint64_t base = t * TILE;
        uint32_t cur = static_cast<uint32_t>((base + TILE <= total_el) ? TILE : (total_el - base));
        uint32_t cur_pad = ((cur + 15u) / 16u) * 16u;

        auto xUb = inQ.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(xUb, xGm[base], cur_pad);
        inQ.EnQue(xUb);

        xUb = inQ.DeQue<bfloat16_t>();
        auto rUb = outRQ.AllocTensor<bfloat16_t>();
        auto hUb = outHQ.AllocTensor<bfloat16_t>();
        AscendC::Cast(xF, xUb, AscendC::RoundMode::CAST_NONE, cur_pad);
        inQ.FreeTensor(xUb);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(xF, xF, 0.0f, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(hF, xF, xF, cur_pad);
        AscendC::Cast(rUb, xF, AscendC::RoundMode::CAST_RINT, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(hUb, hF, AscendC::RoundMode::CAST_RINT, cur_pad);
        outRQ.EnQue(rUb);
        outHQ.EnQue(hUb);

        rUb = outRQ.DeQue<bfloat16_t>();
        hUb = outHQ.DeQue<bfloat16_t>();
        AscendC::DataCopy(rGm[base], rUb, cur_pad);
        AscendC::DataCopy(hGm[base], hUb, cur_pad);
        outRQ.FreeTensor(rUb);
        outHQ.FreeTensor(hUb);
    }
}

extern "C" __global__ __aicore__ void fused_mul_bf16_kernel(
    GM_ADDR a_addr, GM_ADDR b_addr, GM_ADDR out_addr, uint64_t total_el)
{
    constexpr uint32_t TILE = 4096;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<bfloat16_t> aGm, bGm, oGm;
    aGm.SetGlobalBuffer((__gm__ bfloat16_t*)a_addr, total_el);
    bGm.SetGlobalBuffer((__gm__ bfloat16_t*)b_addr, total_el);
    oGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_addr, total_el);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inAQ, inBQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;
    pipe.InitBuffer(inAQ, 2, TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(inBQ, 2, TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(outQ, 2, TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(tmpBuf, 2 * TILE * sizeof(float));

    auto aF = tmpBuf.Get<float>(TILE);
    auto bF = tmpBuf.GetWithOffset<float>(TILE, TILE * sizeof(float));

    uint64_t n_tiles = (total_el + TILE - 1) / TILE;
    for (uint64_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint64_t base = t * TILE;
        uint32_t cur = static_cast<uint32_t>((base + TILE <= total_el) ? TILE : (total_el - base));
        uint32_t cur_pad = ((cur + 15u) / 16u) * 16u;

        auto aUb = inAQ.AllocTensor<bfloat16_t>();
        auto bUb = inBQ.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(aUb, aGm[base], cur_pad);
        AscendC::DataCopy(bUb, bGm[base], cur_pad);
        inAQ.EnQue(aUb);
        inBQ.EnQue(bUb);

        aUb = inAQ.DeQue<bfloat16_t>();
        bUb = inBQ.DeQue<bfloat16_t>();
        auto oUb = outQ.AllocTensor<bfloat16_t>();
        AscendC::Cast(aF, aUb, AscendC::RoundMode::CAST_NONE, cur_pad);
        AscendC::Cast(bF, bUb, AscendC::RoundMode::CAST_NONE, cur_pad);
        inAQ.FreeTensor(aUb);
        inBQ.FreeTensor(bUb);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(aF, aF, bF, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(oUb, aF, AscendC::RoundMode::CAST_RINT, cur_pad);
        outQ.EnQue(oUb);

        oUb = outQ.DeQue<bfloat16_t>();
        AscendC::DataCopy(oGm[base], oUb, cur_pad);
        outQ.FreeTensor(oUb);
    }
}

// ============================================================================
// Kernel 3: Unweighted RMSNorm Backward (D=1536, const EVENT_ID0)
// ============================================================================
extern "C" __global__ __aicore__ void fused_rmsnorm_bwd_1536_kernel(
    GM_ADDR y_addr, GM_ADDR g_addr, GM_ADDR rstd_addr, GM_ADDR dx_addr, uint32_t n_rows)
{
    constexpr uint32_t D = 1536;
    constexpr uint32_t TILE_R = 4;

    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<bfloat16_t> yGm, gGm, dxGm;
    AscendC::GlobalTensor<float> rstdGm;
    yGm.SetGlobalBuffer((__gm__ bfloat16_t*)y_addr, static_cast<uint64_t>(n_rows) * D);
    gGm.SetGlobalBuffer((__gm__ bfloat16_t*)g_addr, static_cast<uint64_t>(n_rows) * D);
    dxGm.SetGlobalBuffer((__gm__ bfloat16_t*)dx_addr, static_cast<uint64_t>(n_rows) * D);
    rstdGm.SetGlobalBuffer((__gm__ float*)rstd_addr, n_rows);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 128 * 1024);

    uint32_t off = 0;
    auto yUb    = UbAlloc<bfloat16_t>(buf, TILE_R * D, off);
    auto gUb    = UbAlloc<bfloat16_t>(buf, TILE_R * D, off);
    auto dxUb   = UbAlloc<bfloat16_t>(buf, TILE_R * D, off);
    auto yF     = UbAlloc<float>(buf, TILE_R * D, off);
    auto gF     = UbAlloc<float>(buf, TILE_R * D, off);
    auto tmpF   = UbAlloc<float>(buf, TILE_R * D, off);
    auto rstdF  = UbAlloc<float>(buf, 16, off);
    auto sumTmp = UbAlloc<float>(buf, 128, off);
    auto sumOut = UbAlloc<float>(buf, 32, off);

    uint32_t n_tiles = (n_rows + TILE_R - 1u) / TILE_R;
    for (uint32_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint32_t r0 = t * TILE_R;
        uint32_t cur_r = (r0 + TILE_R <= n_rows) ? TILE_R : (n_rows - r0);
        uint32_t n_el = cur_r * D;

        AscendC::DataCopy(yUb, yGm[static_cast<uint64_t>(r0) * D], n_el);
        AscendC::DataCopy(gUb, gGm[static_cast<uint64_t>(r0) * D], n_el);
        AscendC::DataCopy(rstdF, rstdGm[r0], 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Cast(yF, yUb, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::Cast(gF, gUb, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(tmpF, yF, gF, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(sumTmp, tmpF, 64, static_cast<int32_t>(cur_r * 24), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < cur_r; ++i) {
            AscendC::WholeReduceSum(sumOut[i * 8], sumTmp[i * 24], 24, 1, 1, 1, 8);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        for (uint32_t i = 0; i < cur_r; ++i) {
            uint32_t ro = i * D;
            float mean_yg = sumOut.GetValue(i * 8) * (1.0f / 1536.0f);
            float rstd = rstdF.GetValue(i);
            AscendC::Axpy(gF[ro], yF[ro], -mean_yg, D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(gF[ro], gF[ro], rstd, D);
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(dxUb, gF, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

        AscendC::DataCopy(dxGm[static_cast<uint64_t>(r0) * D], dxUb, n_el);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// Kernel 4A & 4B: TQue<2> Softcap Fwd & Bwd (with fused scale!)
// ============================================================================
extern "C" __global__ __aicore__ void fused_softcap_fwd_kernel(
    GM_ADDR x_addr, GM_ADDR capped_addr, GM_ADDR th_addr, uint64_t total_el, float cap)
{
    constexpr uint32_t TILE = 4096;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();
    float inv_cap = 1.0f / cap;

    AscendC::GlobalTensor<bfloat16_t> xGm;
    AscendC::GlobalTensor<float> capGm, thGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr, total_el);
    capGm.SetGlobalBuffer((__gm__ float*)capped_addr, total_el);
    thGm.SetGlobalBuffer((__gm__ float*)th_addr, total_el);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outCapQ, outThQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;
    pipe.InitBuffer(inQ, 2, TILE * sizeof(bfloat16_t));    // 16 KB
    pipe.InitBuffer(outCapQ, 2, TILE * sizeof(float));     // 32 KB
    pipe.InitBuffer(outThQ, 2, TILE * sizeof(float));      // 32 KB
    pipe.InitBuffer(tmpBuf, TILE * sizeof(float));         // 16 KB
    auto xF = tmpBuf.Get<float>(TILE);

    uint64_t n_tiles = (total_el + TILE - 1) / TILE;
    for (uint64_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint64_t base = t * TILE;
        uint32_t cur = static_cast<uint32_t>((base + TILE <= total_el) ? TILE : (total_el - base));
        uint32_t cur_pad = ((cur + 15u) / 16u) * 16u;

        auto xUb = inQ.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(xUb, xGm[base], cur_pad);
        inQ.EnQue(xUb);

        xUb = inQ.DeQue<bfloat16_t>();
        auto capF = outCapQ.AllocTensor<float>();
        auto thF = outThQ.AllocTensor<float>();
        AscendC::Cast(xF, xUb, AscendC::RoundMode::CAST_NONE, cur_pad);
        inQ.FreeTensor(xUb);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(xF, xF, inv_cap, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Tanh(thF, xF, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(capF, thF, cap, cur_pad);
        outCapQ.EnQue(capF);
        outThQ.EnQue(thF);

        capF = outCapQ.DeQue<float>();
        thF = outThQ.DeQue<float>();
        AscendC::DataCopy(capGm[base], capF, cur_pad);
        AscendC::DataCopy(thGm[base], thF, cur_pad);
        outCapQ.FreeTensor(capF);
        outThQ.FreeTensor(thF);
    }
}

extern "C" __global__ __aicore__ void fused_softcap_bwd_kernel(
    GM_ADDR g_addr, GM_ADDR th_addr, GM_ADDR dx_addr, uint64_t total_el, float scale)
{
    constexpr uint32_t TILE = 4096;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<float> gGm, thGm;
    AscendC::GlobalTensor<bfloat16_t> dxGm;
    gGm.SetGlobalBuffer((__gm__ float*)g_addr, total_el);
    thGm.SetGlobalBuffer((__gm__ float*)th_addr, total_el);
    dxGm.SetGlobalBuffer((__gm__ bfloat16_t*)dx_addr, total_el);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inGQ, inTQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ;
    pipe.InitBuffer(inGQ, 2, TILE * sizeof(float));        // 32 KB
    pipe.InitBuffer(inTQ, 2, TILE * sizeof(float));        // 32 KB
    pipe.InitBuffer(outQ, 2, TILE * sizeof(bfloat16_t));   // 16 KB

    uint64_t n_tiles = (total_el + TILE - 1) / TILE;
    for (uint64_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint64_t base = t * TILE;
        uint32_t cur = static_cast<uint32_t>((base + TILE <= total_el) ? TILE : (total_el - base));
        uint32_t cur_pad = ((cur + 15u) / 16u) * 16u;

        auto gF = inGQ.AllocTensor<float>();
        auto thF = inTQ.AllocTensor<float>();
        AscendC::DataCopy(gF, gGm[base], cur_pad);
        AscendC::DataCopy(thF, thGm[base], cur_pad);
        inGQ.EnQue(gF);
        inTQ.EnQue(thF);

        gF = inGQ.DeQue<float>();
        thF = inTQ.DeQue<float>();
        auto dxUb = outQ.AllocTensor<bfloat16_t>();
        AscendC::Mul(thF, thF, thF, cur_pad);
        AscendC::Muls(gF, gF, scale, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(thF, thF, -1.0f, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(thF, thF, 1.0f, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(gF, gF, thF, cur_pad);
        inTQ.FreeTensor(thF);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dxUb, gF, AscendC::RoundMode::CAST_RINT, cur_pad);
        inGQ.FreeTensor(gF);
        outQ.EnQue(dxUb);

        dxUb = outQ.DeQue<bfloat16_t>();
        AscendC::DataCopy(dxGm[base], dxUb, cur_pad);
        outQ.FreeTensor(dxUb);
    }
}

// ============================================================================
// Kernel 5A & 5B: BF16-Matched ResidualMix Fwd & Bwd (const EVENT_ID0)
// ============================================================================
extern "C" __global__ __aicore__ void fused_resmix_fwd_kernel(
    GM_ADDR x_addr, GM_ADDR x0_addr, GM_ADDR out_addr,
    uint64_t total_el, float rl, float xl)
{
    constexpr uint32_t TILE = 8192;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<bfloat16_t> xGm, x0Gm, outGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr, total_el);
    x0Gm.SetGlobalBuffer((__gm__ bfloat16_t*)x0_addr, total_el);
    outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_addr, total_el);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 112 * 1024);

    uint32_t off = 0;
    auto xUb  = UbAlloc<bfloat16_t>(buf, TILE, off);
    auto x0Ub = UbAlloc<bfloat16_t>(buf, TILE, off);
    auto xF   = UbAlloc<float>(buf, TILE, off);
    auto x0F  = UbAlloc<float>(buf, TILE, off);

    uint64_t n_tiles = (total_el + TILE - 1) / TILE;
    for (uint64_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint64_t base = t * TILE;
        uint32_t cur = static_cast<uint32_t>((base + TILE <= total_el) ? TILE : (total_el - base));
        uint32_t cur_pad = ((cur + 15u) / 16u) * 16u;

        AscendC::DataCopy(xUb, xGm[base], cur_pad);
        AscendC::DataCopy(x0Ub, x0Gm[base], cur_pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Cast(xF, xUb, AscendC::RoundMode::CAST_NONE, cur_pad);
        AscendC::Cast(x0F, x0Ub, AscendC::RoundMode::CAST_NONE, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(xF, xF, rl, cur_pad);
        AscendC::Muls(x0F, x0F, xl, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xUb, xF, AscendC::RoundMode::CAST_RINT, cur_pad);
        AscendC::Cast(x0Ub, x0F, AscendC::RoundMode::CAST_RINT, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xF, xUb, AscendC::RoundMode::CAST_NONE, cur_pad);
        AscendC::Cast(x0F, x0Ub, AscendC::RoundMode::CAST_NONE, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(xF, xF, x0F, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xUb, xF, AscendC::RoundMode::CAST_RINT, cur_pad);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

        AscendC::DataCopy(outGm[base], xUb, cur_pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

extern "C" __global__ __aicore__ void fused_resmix_bwd_kernel(
    GM_ADDR g_addr, GM_ADDR x_addr, GM_ADDR x0_addr,
    GM_ADDR gx_addr, GM_ADDR gx0_addr, GM_ADDR part_addr,
    uint64_t total_el, float rl, float xl)
{
    constexpr uint32_t TILE = 4096;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<bfloat16_t> gGm, xGm, x0Gm, gxGm, gx0Gm;
    AscendC::GlobalTensor<float> partGm;
    gGm.SetGlobalBuffer((__gm__ bfloat16_t*)g_addr, total_el);
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr, total_el);
    x0Gm.SetGlobalBuffer((__gm__ bfloat16_t*)x0_addr, total_el);
    gxGm.SetGlobalBuffer((__gm__ bfloat16_t*)gx_addr, total_el);
    gx0Gm.SetGlobalBuffer((__gm__ bfloat16_t*)gx0_addr, total_el);
    partGm.SetGlobalBuffer((__gm__ float*)part_addr, blkNum * 16);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 128 * 1024);

    uint32_t off = 0;
    auto gUb   = UbAlloc<bfloat16_t>(buf, TILE, off);
    auto xUb   = UbAlloc<bfloat16_t>(buf, TILE, off);
    auto x0Ub  = UbAlloc<bfloat16_t>(buf, TILE, off);
    auto gxUb  = UbAlloc<bfloat16_t>(buf, TILE, off);
    auto gx0Ub = UbAlloc<bfloat16_t>(buf, TILE, off);
    auto gF    = UbAlloc<float>(buf, TILE, off);
    auto xF    = UbAlloc<float>(buf, TILE, off);
    auto x0F   = UbAlloc<float>(buf, TILE, off);
    auto tmpF  = UbAlloc<float>(buf, TILE, off);
    auto accRl = UbAlloc<float>(buf, 64, off);
    auto accXl = UbAlloc<float>(buf, 64, off);
    auto sumT  = UbAlloc<float>(buf, 64, off);
    auto outP  = UbAlloc<float>(buf, 16, off);

    AscendC::Duplicate(accRl, 0.0f, 64);
    AscendC::Duplicate(accXl, 0.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();

    uint64_t n_tiles = (total_el + TILE - 1) / TILE;
    for (uint64_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint64_t base = t * TILE;
        uint32_t cur = static_cast<uint32_t>((base + TILE <= total_el) ? TILE : (total_el - base));
        uint32_t cur_pad = ((cur + 15u) / 16u) * 16u;

        AscendC::DataCopy(gUb, gGm[base], cur_pad);
        AscendC::DataCopy(xUb, xGm[base], cur_pad);
        AscendC::DataCopy(x0Ub, x0Gm[base], cur_pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Cast(gF, gUb, AscendC::RoundMode::CAST_NONE, cur_pad);
        AscendC::Cast(xF, xUb, AscendC::RoundMode::CAST_NONE, cur_pad);
        AscendC::Cast(x0F, x0Ub, AscendC::RoundMode::CAST_NONE, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(xF, gF, xF, cur_pad);
        AscendC::Mul(x0F, gF, x0F, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xUb, xF, AscendC::RoundMode::CAST_RINT, cur_pad);
        AscendC::Cast(x0Ub, x0F, AscendC::RoundMode::CAST_RINT, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xF, xUb, AscendC::RoundMode::CAST_NONE, cur_pad);
        AscendC::Cast(x0F, x0Ub, AscendC::RoundMode::CAST_NONE, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::WholeReduceSum(sumT, xF, 64, static_cast<int32_t>(cur_pad / 64), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(accRl, accRl, sumT, static_cast<int32_t>(cur_pad / 64));
        AscendC::WholeReduceSum(sumT, x0F, 64, static_cast<int32_t>(cur_pad / 64), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(accXl, accXl, sumT, static_cast<int32_t>(cur_pad / 64));

        AscendC::Muls(tmpF, gF, rl, cur_pad);
        AscendC::Muls(gF, gF, xl, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(gxUb, tmpF, AscendC::RoundMode::CAST_RINT, cur_pad);
        AscendC::Cast(gx0Ub, gF, AscendC::RoundMode::CAST_RINT, cur_pad);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

        AscendC::DataCopy(gxGm[base], gxUb, cur_pad);
        AscendC::DataCopy(gx0Gm[base], gx0Ub, cur_pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    AscendC::WholeReduceSum(sumT, accRl, 64, 1, 1, 1, 8);
    AscendC::WholeReduceSum(sumT[8], accXl, 64, 1, 1, 1, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    outP.SetValue(0, sumT.GetValue(0));
    outP.SetValue(1, sumT.GetValue(8));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::DataCopy(partGm[blkIdx * 16], outP, 8);
}

void fused_qkv_rope_norm_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* qkv, uint8_t* cos, uint8_t* sin,
    uint8_t* q_out, uint8_t* k_out, uint8_t* v_out, uint8_t* q_rstd, uint8_t* k_rstd,
    uint32_t B, uint32_t T, uint32_t H, float eps)
{
    fused_qkv_rope_norm_fwd_kernel<<<blockDim, nullptr, stream>>>(
        qkv, cos, sin, q_out, k_out, v_out, q_rstd, k_rstd, B, T, H, eps);
}

void fused_qkv_rope_norm_bwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* q_out, uint8_t* k_out, uint8_t* dq_in, uint8_t* dk_in, uint8_t* dv_in,
    uint8_t* q_rstd, uint8_t* k_rstd, uint8_t* cos, uint8_t* sin, uint8_t* dqkv,
    uint32_t B, uint32_t T, uint32_t H)
{
    fused_qkv_rope_norm_bwd_kernel<<<blockDim, nullptr, stream>>>(
        q_out, k_out, dq_in, dk_in, dv_in, q_rstd, k_rstd, cos, sin, dqkv, B, T, H);
}

void fused_relu2_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* x, uint8_t* r, uint8_t* h, uint64_t total_el)
{
    fused_relu2_fwd_kernel<<<blockDim, nullptr, stream>>>(x, r, h, total_el);
}

void fused_mul_bf16_do(
    uint32_t blockDim, void* stream,
    uint8_t* a, uint8_t* b, uint8_t* out, uint64_t total_el)
{
    fused_mul_bf16_kernel<<<blockDim, nullptr, stream>>>(a, b, out, total_el);
}

void fused_rmsnorm_bwd_1536_do(
    uint32_t blockDim, void* stream,
    uint8_t* y, uint8_t* g, uint8_t* rstd, uint8_t* dx, uint32_t n_rows)
{
    fused_rmsnorm_bwd_1536_kernel<<<blockDim, nullptr, stream>>>(y, g, rstd, dx, n_rows);
}

void fused_softcap_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* x, uint8_t* capped, uint8_t* th, uint64_t total_el, float cap)
{
    fused_softcap_fwd_kernel<<<blockDim, nullptr, stream>>>(x, capped, th, total_el, cap);
}

void fused_softcap_bwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* g, uint8_t* th, uint8_t* dx, uint64_t total_el, float scale)
{
    fused_softcap_bwd_kernel<<<blockDim, nullptr, stream>>>(g, th, dx, total_el, scale);
}

void fused_resmix_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* x, uint8_t* x0, uint8_t* out, uint64_t total_el, float rl, float xl)
{
    fused_resmix_fwd_kernel<<<blockDim, nullptr, stream>>>(x, x0, out, total_el, rl, xl);
}

void fused_resmix_bwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* g, uint8_t* x, uint8_t* x0, uint8_t* gx, uint8_t* gx0, uint8_t* part,
    uint64_t total_el, float rl, float xl)
{
    fused_resmix_bwd_kernel<<<blockDim, nullptr, stream>>>(g, x, x0, gx, gx0, part, total_el, rl, xl);
}

// ============================================================================
// Kernel 6A: Fused Add + Unweighted RMSNorm (D=1536, BF16)
// sum_out = a + b, norm_out, rstd = rms_norm(sum_out, eps)
// UB: ~122 KB (TILE_R = 4)
// ============================================================================
extern "C" __global__ __aicore__ void fused_add_rmsnorm_fwd_kernel(
    GM_ADDR a_addr, GM_ADDR b_addr,
    GM_ADDR sum_addr, GM_ADDR norm_addr, GM_ADDR rstd_addr,
    uint32_t n_rows, float eps)
{
    constexpr uint32_t D = 1536;
    constexpr uint32_t TILE_R = 4;
    constexpr uint32_t MAX_EL = TILE_R * D;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<bfloat16_t> aGm, bGm, sGm, nGm;
    AscendC::GlobalTensor<float> rGm;
    uint64_t total_el = static_cast<uint64_t>(n_rows) * D;
    aGm.SetGlobalBuffer((__gm__ bfloat16_t*)a_addr, total_el);
    bGm.SetGlobalBuffer((__gm__ bfloat16_t*)b_addr, total_el);
    sGm.SetGlobalBuffer((__gm__ bfloat16_t*)sum_addr, total_el);
    nGm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_addr, total_el);
    rGm.SetGlobalBuffer((__gm__ float*)rstd_addr, n_rows);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ, rstdQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(inQ,   2, 2u * MAX_EL * sizeof(bfloat16_t)); // 24 KB
    pipe.InitBuffer(outQ,  2, 2u * MAX_EL * sizeof(bfloat16_t)); // 24 KB
    pipe.InitBuffer(rstdQ, 2, 8u * sizeof(float));               // 64 B
    pipe.InitBuffer(buf, 76 * 1024);                             // 40 KB

    uint32_t off = 0;
    auto aF     = UbAlloc<float>(buf, MAX_EL, off);
    auto bF     = UbAlloc<float>(buf, MAX_EL, off);
    auto sqF    = UbAlloc<float>(buf, MAX_EL, off);
    auto sumTmp = UbAlloc<float>(buf, 128, off);
    auto sumOut = UbAlloc<float>(buf, 32, off);

    uint32_t n_tiles = (n_rows + TILE_R - 1u) / TILE_R;
    for (uint32_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint32_t r0 = t * TILE_R;
        uint32_t cur_r = (r0 + TILE_R <= n_rows) ? TILE_R : (n_rows - r0);
        uint32_t n_el = cur_r * D;

        auto inUb = inQ.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(inUb[0],      aGm[static_cast<uint64_t>(r0) * D], n_el);
        AscendC::DataCopy(inUb[MAX_EL], bGm[static_cast<uint64_t>(r0) * D], n_el);
        inQ.EnQue(inUb);

        inUb = inQ.DeQue<bfloat16_t>();
        auto outUb  = outQ.AllocTensor<bfloat16_t>();
        auto rstdUb = rstdQ.AllocTensor<float>();
        auto sUb = outUb[0];
        auto nUb = outUb[MAX_EL];

        AscendC::Cast(aF, inUb[0],      AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::Cast(bF, inUb[MAX_EL], AscendC::RoundMode::CAST_NONE, n_el);
        inQ.FreeTensor(inUb);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(aF, aF, bF, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(sUb, aF, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(aF, sUb, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(sqF, aF, aF, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(sumTmp, sqF, 64, static_cast<int32_t>(cur_r * 24), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < cur_r; ++i) {
            AscendC::WholeReduceSum(sumOut[i * 8], sumTmp[i * 24], 24, 1, 1, 1, 8);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        for (uint32_t i = 0; i < cur_r; ++i) {
            float rstd = 1.0f / sqrt(sumOut.GetValue(i * 8) * (1.0f / 1536.0f) + eps);
            rstdUb.SetValue(i, rstd);
            AscendC::Muls(aF[i * D], aF[i * D], rstd, D);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(nUb, aF, AscendC::RoundMode::CAST_RINT, n_el);
        outQ.EnQue(outUb);
        rstdQ.EnQue(rstdUb);

        outUb  = outQ.DeQue<bfloat16_t>();
        rstdUb = rstdQ.DeQue<float>();
        AscendC::DataCopy(sGm[static_cast<uint64_t>(r0) * D], outUb[0],      n_el);
        AscendC::DataCopy(nGm[static_cast<uint64_t>(r0) * D], outUb[MAX_EL], n_el);
        AscendC::DataCopyExtParams rCopyParams{1, static_cast<uint32_t>(cur_r * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad(rGm[r0], rstdUb, rCopyParams);
        outQ.FreeTensor(outUb);
        rstdQ.FreeTensor(rstdUb);
    }
}

extern "C" __global__ __aicore__ void fused_add_rmsnorm_bwd_kernel(
    GM_ADDR gsum_addr, GM_ADDR gnorm_addr, GM_ADDR ynorm_addr, GM_ADDR rstd_addr,
    GM_ADDR gout_addr, uint32_t n_rows)
{
    constexpr uint32_t D = 1536;
    constexpr uint32_t TILE_R = 2;
    constexpr uint32_t MAX_EL = TILE_R * D;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<bfloat16_t> gsGm, gnGm, ynGm, goGm;
    AscendC::GlobalTensor<float> rGm;
    uint64_t total_el = static_cast<uint64_t>(n_rows) * D;
    gsGm.SetGlobalBuffer((__gm__ bfloat16_t*)gsum_addr, total_el);
    gnGm.SetGlobalBuffer((__gm__ bfloat16_t*)gnorm_addr, total_el);
    ynGm.SetGlobalBuffer((__gm__ bfloat16_t*)ynorm_addr, total_el);
    rGm.SetGlobalBuffer((__gm__ float*)rstd_addr, n_rows);
    goGm.SetGlobalBuffer((__gm__ bfloat16_t*)gout_addr, total_el);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ, rstdQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(inQ,   2, 3u * MAX_EL * sizeof(bfloat16_t)); // 36 KB
    pipe.InitBuffer(rstdQ, 2, 8u * sizeof(float));               // 64 B
    pipe.InitBuffer(outQ,  2, MAX_EL * sizeof(bfloat16_t));      // 12 KB
    pipe.InitBuffer(buf, 52 * 1024);                             // 52 KB
    // Total ~100 KB << 192 KB!

    uint32_t off = 0;
    auto gsF    = UbAlloc<float>(buf, MAX_EL, off);
    auto gnF    = UbAlloc<float>(buf, MAX_EL, off);
    auto ynF    = UbAlloc<float>(buf, MAX_EL, off);
    auto dotF   = UbAlloc<float>(buf, MAX_EL, off);
    auto sumTmp = UbAlloc<float>(buf, 64, off);
    auto sumOut = UbAlloc<float>(buf, 32, off);

    uint32_t n_tiles = (n_rows + TILE_R - 1u) / TILE_R;
    for (uint32_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint32_t r0 = t * TILE_R;
        uint32_t cur_r = (r0 + TILE_R <= n_rows) ? TILE_R : (n_rows - r0);
        uint32_t n_el = cur_r * D;
        uint64_t el_off = static_cast<uint64_t>(r0) * D;

        auto inUb   = inQ.AllocTensor<bfloat16_t>();
        auto rstdUb = rstdQ.AllocTensor<float>();
        AscendC::DataCopy(inUb[0],           gsGm[el_off], n_el);
        AscendC::DataCopy(inUb[MAX_EL],      gnGm[el_off], n_el);
        AscendC::DataCopy(inUb[2u * MAX_EL], ynGm[el_off], n_el);
        AscendC::DataCopy(rstdUb, rGm[r0 & ~7u], 8);
        inQ.EnQue(inUb);
        rstdQ.EnQue(rstdUb);

        inUb   = inQ.DeQue<bfloat16_t>();
        rstdUb = rstdQ.DeQue<float>();
        auto goUb = outQ.AllocTensor<bfloat16_t>();

        AscendC::Cast(gsF, inUb[0],           AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::Cast(gnF, inUb[MAX_EL],      AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::Cast(ynF, inUb[2u * MAX_EL], AscendC::RoundMode::CAST_NONE, n_el);
        inQ.FreeTensor(inUb);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(dotF, gnF, ynF, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(sumTmp, dotF, 64, static_cast<int32_t>(cur_r * 24), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < cur_r; ++i) {
            AscendC::WholeReduceSum(sumOut[i * 8], sumTmp[i * 24], 24, 1, 1, 1, 8);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        for (uint32_t i = 0; i < cur_r; ++i) {
            float mean_dot = sumOut.GetValue(i * 8) * (1.0f / 1536.0f);
            float rstd = rstdUb.GetValue((r0 & 7u) + i);
            AscendC::Axpy(gnF[i * D], ynF[i * D], -mean_dot, D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(gnF[i * D], gnF[i * D], rstd, D);
        }
        rstdQ.FreeTensor(rstdUb);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(goUb, gnF, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(gnF, goUb, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(gnF, gnF, gsF, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(goUb, gnF, AscendC::RoundMode::CAST_RINT, n_el);
        outQ.EnQue(goUb);

        goUb = outQ.DeQue<bfloat16_t>();
        AscendC::DataCopy(goGm[el_off], goUb, n_el);
        outQ.FreeTensor(goUb);
    }
}

extern "C" __global__ __aicore__ void fused_resmix_rmsnorm_fwd_kernel(
    GM_ADDR x_addr, GM_ADDR x0_addr,
    GM_ADDR mix_addr, GM_ADDR norm_addr, GM_ADDR rstd_addr,
    uint32_t n_rows, float rl, float xl, float eps)
{
    constexpr uint32_t D = 1536;
    constexpr uint32_t TILE_R = 4;
    constexpr uint32_t MAX_EL = TILE_R * D;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<bfloat16_t> xGm, x0Gm, mGm, nGm;
    AscendC::GlobalTensor<float> rGm;
    uint64_t total_el = static_cast<uint64_t>(n_rows) * D;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr, total_el);
    x0Gm.SetGlobalBuffer((__gm__ bfloat16_t*)x0_addr, total_el);
    mGm.SetGlobalBuffer((__gm__ bfloat16_t*)mix_addr, total_el);
    nGm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_addr, total_el);
    rGm.SetGlobalBuffer((__gm__ float*)rstd_addr, n_rows);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ, rstdQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(inQ,   2, 2u * MAX_EL * sizeof(bfloat16_t)); // 24 KB
    pipe.InitBuffer(outQ,  2, 2u * MAX_EL * sizeof(bfloat16_t)); // 24 KB
    pipe.InitBuffer(rstdQ, 2, 8u * sizeof(float));               // 64 B
    pipe.InitBuffer(buf, 76 * 1024);                             // 40 KB

    uint32_t off = 0;
    auto xF     = UbAlloc<float>(buf, MAX_EL, off);
    auto x0F    = UbAlloc<float>(buf, MAX_EL, off);
    auto sqF    = UbAlloc<float>(buf, MAX_EL, off);
    auto sumTmp = UbAlloc<float>(buf, 128, off);
    auto sumOut = UbAlloc<float>(buf, 32, off);

    uint32_t n_tiles = (n_rows + TILE_R - 1u) / TILE_R;
    for (uint32_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint32_t r0 = t * TILE_R;
        uint32_t cur_r = (r0 + TILE_R <= n_rows) ? TILE_R : (n_rows - r0);
        uint32_t n_el = cur_r * D;

        auto inUb = inQ.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(inUb[0],      xGm[static_cast<uint64_t>(r0) * D],  n_el);
        AscendC::DataCopy(inUb[MAX_EL], x0Gm[static_cast<uint64_t>(r0) * D], n_el);
        inQ.EnQue(inUb);

        inUb = inQ.DeQue<bfloat16_t>();
        auto outUb  = outQ.AllocTensor<bfloat16_t>();
        auto rstdUb = rstdQ.AllocTensor<float>();
        auto mUb = outUb[0];
        auto nUb = outUb[MAX_EL];

        AscendC::Cast(xF,  inUb[0],      AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::Cast(x0F, inUb[MAX_EL], AscendC::RoundMode::CAST_NONE, n_el);
        inQ.FreeTensor(inUb);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(xF,  xF,  rl, n_el);
        AscendC::Muls(x0F, x0F, xl, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(mUb, xF,  AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::Cast(nUb, x0F, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xF,  mUb, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::Cast(x0F, nUb, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(xF, xF, x0F, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(mUb, xF, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xF, mUb, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(sqF, xF, xF, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(sumTmp, sqF, 64, static_cast<int32_t>(cur_r * 24), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < cur_r; ++i) {
            AscendC::WholeReduceSum(sumOut[i * 8], sumTmp[i * 24], 24, 1, 1, 1, 8);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        for (uint32_t i = 0; i < cur_r; ++i) {
            float rstd = 1.0f / sqrt(sumOut.GetValue(i * 8) * (1.0f / 1536.0f) + eps);
            rstdUb.SetValue(i, rstd);
            AscendC::Muls(xF[i * D], xF[i * D], rstd, D);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(nUb, xF, AscendC::RoundMode::CAST_RINT, n_el);
        outQ.EnQue(outUb);
        rstdQ.EnQue(rstdUb);

        outUb  = outQ.DeQue<bfloat16_t>();
        rstdUb = rstdQ.DeQue<float>();
        AscendC::DataCopy(mGm[static_cast<uint64_t>(r0) * D], outUb[0],      n_el);
        AscendC::DataCopy(nGm[static_cast<uint64_t>(r0) * D], outUb[MAX_EL], n_el);
        AscendC::DataCopyExtParams rCopyParams{1, static_cast<uint32_t>(cur_r * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad(rGm[r0], rstdUb, rCopyParams);
        outQ.FreeTensor(outUb);
        rstdQ.FreeTensor(rstdUb);
    }
}

extern "C" __global__ __aicore__ void fused_resmix_rmsnorm_bwd_kernel(
    GM_ADDR gmix_addr, GM_ADDR gnorm_addr, GM_ADDR ynorm_addr, GM_ADDR rstd_addr,
    GM_ADDR x_addr, GM_ADDR x0_addr,
    GM_ADDR gx_addr, GM_ADDR gx0_addr, GM_ADDR part_addr,
    uint32_t n_rows, float rl, float xl)
{
    constexpr uint32_t D = 1536;
    constexpr uint32_t TILE_R = 2;
    constexpr uint32_t MAX_EL = TILE_R * D;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<bfloat16_t> gmGm, gnGm, ynGm, xGm, x0Gm, gxGm, gx0Gm;
    AscendC::GlobalTensor<float> rGm, partGm;
    uint64_t total_el = static_cast<uint64_t>(n_rows) * D;
    gmGm.SetGlobalBuffer((__gm__ bfloat16_t*)gmix_addr, total_el);
    gnGm.SetGlobalBuffer((__gm__ bfloat16_t*)gnorm_addr, total_el);
    ynGm.SetGlobalBuffer((__gm__ bfloat16_t*)ynorm_addr, total_el);
    rGm.SetGlobalBuffer((__gm__ float*)rstd_addr, n_rows);
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr, total_el);
    x0Gm.SetGlobalBuffer((__gm__ bfloat16_t*)x0_addr, total_el);
    gxGm.SetGlobalBuffer((__gm__ bfloat16_t*)gx_addr, total_el);
    gx0Gm.SetGlobalBuffer((__gm__ bfloat16_t*)gx0_addr, total_el);
    partGm.SetGlobalBuffer((__gm__ float*)part_addr, blkNum * 16);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ, rstdQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(inQ,   2, 5u * MAX_EL * sizeof(bfloat16_t)); // 60 KB (ALL 5 inputs in ONE MTE2 batch!)
    pipe.InitBuffer(rstdQ, 2, 8u * sizeof(float));               // 64 B
    pipe.InitBuffer(outQ,  2, 2u * MAX_EL * sizeof(bfloat16_t)); // 24 KB
    pipe.InitBuffer(buf, 52 * 1024);                             // 52 KB
    // Total ~136 KB <= 192 KB!

    uint32_t off = 0;
    auto fA     = UbAlloc<float>(buf, MAX_EL, off);
    auto fB     = UbAlloc<float>(buf, MAX_EL, off);
    auto fC     = UbAlloc<float>(buf, MAX_EL, off);
    auto ubTmp  = UbAlloc<bfloat16_t>(buf, MAX_EL, off);
    auto ubTmp2 = UbAlloc<bfloat16_t>(buf, MAX_EL, off);
    auto accRl  = UbAlloc<float>(buf, 64, off);
    auto accXl  = UbAlloc<float>(buf, 64, off);
    auto sumTmp = UbAlloc<float>(buf, 64, off);
    auto sumOut = UbAlloc<float>(buf, 32, off);
    auto outP   = UbAlloc<float>(buf, 16, off);

    AscendC::Duplicate(accRl, 0.0f, 64);
    AscendC::Duplicate(accXl, 0.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();

    uint32_t n_tiles = (n_rows + TILE_R - 1u) / TILE_R;
    for (uint32_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint32_t r0 = t * TILE_R;
        uint32_t cur_r = (r0 + TILE_R <= n_rows) ? TILE_R : (n_rows - r0);
        uint32_t n_el = cur_r * D;
        uint64_t el_off = static_cast<uint64_t>(r0) * D;

        // ONE single MTE2 batch for all 5 BF16 inputs + rstd!
        auto inUb   = inQ.AllocTensor<bfloat16_t>();
        auto rstdUb = rstdQ.AllocTensor<float>();
        AscendC::DataCopy(inUb[0],           gmGm[el_off], n_el);
        AscendC::DataCopy(inUb[MAX_EL],      gnGm[el_off], n_el);
        AscendC::DataCopy(inUb[2u * MAX_EL], ynGm[el_off], n_el);
        AscendC::DataCopy(inUb[3u * MAX_EL], xGm[el_off],  n_el);
        AscendC::DataCopy(inUb[4u * MAX_EL], x0Gm[el_off], n_el);
        AscendC::DataCopy(rstdUb, rGm[r0 & ~7u], 8);
        inQ.EnQue(inUb);
        rstdQ.EnQue(rstdUb);

        inUb   = inQ.DeQue<bfloat16_t>();
        rstdUb = rstdQ.DeQue<float>();
        auto outUb = outQ.AllocTensor<bfloat16_t>();

        // 1) RMSNorm bwd + gmix
        AscendC::Cast(fA, inUb[MAX_EL],      AscendC::RoundMode::CAST_NONE, n_el); // gnorm
        AscendC::Cast(fB, inUb[2u * MAX_EL], AscendC::RoundMode::CAST_NONE, n_el); // ynorm
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(fC, fA, fB, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(sumTmp, fC, 64, static_cast<int32_t>(cur_r * 24), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < cur_r; ++i) {
            AscendC::WholeReduceSum(sumOut[i * 8], sumTmp[i * 24], 24, 1, 1, 1, 8);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        for (uint32_t i = 0; i < cur_r; ++i) {
            float mean_dot = sumOut.GetValue(i * 8) * (1.0f / 1536.0f);
            float rstd = rstdUb.GetValue((r0 & 7u) + i);
            AscendC::Axpy(fA[i * D], fB[i * D], -mean_dot, D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(fA[i * D], fA[i * D], rstd, D);
        }
        rstdQ.FreeTensor(rstdUb);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubTmp, fA, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::Cast(fB, inUb[0], AscendC::RoundMode::CAST_NONE, n_el); // gmix
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(fA, ubTmp, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(fA, fA, fB, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubTmp, fA, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(fA, ubTmp, AscendC::RoundMode::CAST_NONE, n_el); // exact BF16 g_tot in fA!

        // 2) BF16-matched sum(g_tot * x) and sum(g_tot * x0)
        AscendC::Cast(fB, inUb[3u * MAX_EL], AscendC::RoundMode::CAST_NONE, n_el); // x
        AscendC::Cast(fC, inUb[4u * MAX_EL], AscendC::RoundMode::CAST_NONE, n_el); // x0
        inQ.FreeTensor(inUb);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(fB, fA, fB, n_el);
        AscendC::Mul(fC, fA, fC, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubTmp,  fB, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::Cast(ubTmp2, fC, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(fB, ubTmp,  AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::Cast(fC, ubTmp2, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();

        int32_t n_rep = static_cast<int32_t>(cur_r * 24); // <= 48
        AscendC::WholeReduceSum(sumTmp, fB, 64, n_rep, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(accRl, accRl, sumTmp, n_rep);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(sumTmp, fC, 64, n_rep, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(accXl, accXl, sumTmp, n_rep);
        AscendC::PipeBarrier<PIPE_V>();

        // gx = g_tot * rl, gx0 = g_tot * xl
        AscendC::Muls(fB, fA, rl, n_el);
        AscendC::Muls(fC, fA, xl, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outUb[0],      fB, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::Cast(outUb[MAX_EL], fC, AscendC::RoundMode::CAST_RINT, n_el);
        outQ.EnQue(outUb);

        outUb = outQ.DeQue<bfloat16_t>();
        AscendC::DataCopy(gxGm[el_off],  outUb[0],      n_el);
        AscendC::DataCopy(gx0Gm[el_off], outUb[MAX_EL], n_el);
        outQ.FreeTensor(outUb);
    }

    // Reduce 48 floats in accRl / accXl -> 2 scalars
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(sumTmp,     accRl, 48, 1, 1, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(sumTmp[8],  accXl, 48, 1, 1, 1, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    outP.SetValue(0, sumTmp.GetValue(0));
    outP.SetValue(1, sumTmp.GetValue(8));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::DataCopy(partGm[blkIdx * 16], outP, 8);
}

void fused_add_rmsnorm_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* a, uint8_t* b, uint8_t* sum_out, uint8_t* norm_out, uint8_t* rstd,
    uint32_t n_rows, float eps)
{
    fused_add_rmsnorm_fwd_kernel<<<blockDim, nullptr, stream>>>(a, b, sum_out, norm_out, rstd, n_rows, eps);
}

void fused_add_rmsnorm_bwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* gsum, uint8_t* gnorm, uint8_t* ynorm, uint8_t* rstd, uint8_t* gout, uint32_t n_rows)
{
    fused_add_rmsnorm_bwd_kernel<<<blockDim, nullptr, stream>>>(gsum, gnorm, ynorm, rstd, gout, n_rows);
}

void fused_resmix_rmsnorm_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* x, uint8_t* x0, uint8_t* mix_out, uint8_t* norm_out, uint8_t* rstd,
    uint32_t n_rows, float rl, float xl, float eps)
{
    fused_resmix_rmsnorm_fwd_kernel<<<blockDim, nullptr, stream>>>(x, x0, mix_out, norm_out, rstd, n_rows, rl, xl, eps);
}

void fused_resmix_rmsnorm_bwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* gmix, uint8_t* gnorm, uint8_t* ynorm, uint8_t* rstd,
    uint8_t* x, uint8_t* x0, uint8_t* gx, uint8_t* gx0, uint8_t* part,
    uint32_t n_rows, float rl, float xl)
{
    fused_resmix_rmsnorm_bwd_kernel<<<blockDim, nullptr, stream>>>(
        gmix, gnorm, ynorm, rstd, x, x0, gx, gx0, part, n_rows, rl, xl);
}

// ============================================================================
// Kernel 8A & 8B: Fused Value-Embedding Gate Forward & Backward
// Fwd: sig2 = 2 * sigmoid(gate_raw), v_out = v + sig2 * ve
// Bwd: dve = dv * sig2, dgate_raw = sum_d(dv * ve) * sig2 * (1 - 0.5 * sig2)
// UB: ~110 KB (TILE_R = 48 rows = 6144 elems)
// ============================================================================
extern "C" __global__ __aicore__ void fused_ve_gate_fwd_kernel(
    GM_ADDR v_addr, GM_ADDR ve_addr, GM_ADDR gr_addr,
    GM_ADDR vout_addr, GM_ADDR sig2_addr, uint32_t n_rows)
{
    constexpr uint32_t D = 128;
    constexpr uint32_t D2 = 64;
    constexpr uint32_t TILE_R = 16;
    constexpr uint32_t MAX_EL = TILE_R * D; // 3072
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    uint64_t total_el = static_cast<uint64_t>(n_rows) * D;
    AscendC::GlobalTensor<bfloat16_t> vGm, veGm, grGm, voGm;
    AscendC::GlobalTensor<float> s2Gm;
    vGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_addr, total_el);
    veGm.SetGlobalBuffer((__gm__ bfloat16_t*)ve_addr, total_el);
    grGm.SetGlobalBuffer((__gm__ bfloat16_t*)gr_addr, n_rows);
    voGm.SetGlobalBuffer((__gm__ bfloat16_t*)vout_addr, total_el);
    s2Gm.SetGlobalBuffer((__gm__ float*)sig2_addr, n_rows);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ, grQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ, s2Q;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(inQ,  2, 2u * MAX_EL * sizeof(bfloat16_t)); // 24 KB
    pipe.InitBuffer(grQ,  2, 32u * sizeof(bfloat16_t));         // 128 B
    pipe.InitBuffer(outQ, 2, MAX_EL * sizeof(bfloat16_t));      // 12 KB
    pipe.InitBuffer(s2Q,  2, 32u * sizeof(float));              // 256 B
    pipe.InitBuffer(buf, 28 * 1024);                            // 28 KB
    // Total ~65 KB << 192 KB!

    uint32_t off = 0;
    auto vF    = UbAlloc<float>(buf, MAX_EL, off);
    auto veF   = UbAlloc<float>(buf, MAX_EL, off);
    auto brcbS = UbAlloc<float>(buf, TILE_R * 8 + 64, off);
    AscendC::BinaryRepeatParams rpRowScalar(1, 1, 0, 16, 16, 1);

    uint32_t n_tiles = (n_rows + TILE_R - 1u) / TILE_R;
    for (uint32_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint32_t r0 = t * TILE_R;
        uint32_t cur_r = (r0 + TILE_R <= n_rows) ? TILE_R : (n_rows - r0);
        uint32_t cur_el = cur_r * D;
        uint32_t r_pad16 = ((cur_r + 15u) / 16u) * 16u;
        uint32_t r_pad8  = ((cur_r + 7u) / 8u) * 8u;
        uint64_t el_off = static_cast<uint64_t>(r0) * D;

        auto inUb = inQ.AllocTensor<bfloat16_t>();
        auto grUb = grQ.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(inUb[0],      vGm[el_off],  cur_el);
        AscendC::DataCopy(inUb[MAX_EL], veGm[el_off], cur_el);
        AscendC::DataCopy(grUb,         grGm[r0], r_pad16);
        inQ.EnQue(inUb);
        grQ.EnQue(grUb);

        inUb = inQ.DeQue<bfloat16_t>();
        grUb = grQ.DeQue<bfloat16_t>();
        auto voUb = outQ.AllocTensor<bfloat16_t>();
        auto s2Ub = s2Q.AllocTensor<float>();

        AscendC::Cast(s2Ub, grUb, AscendC::RoundMode::CAST_NONE, r_pad16);
        grQ.FreeTensor(grUb);
        AscendC::Cast(vF,  inUb[0],      AscendC::RoundMode::CAST_NONE, cur_el);
        AscendC::Cast(veF, inUb[MAX_EL], AscendC::RoundMode::CAST_NONE, cur_el);
        inQ.FreeTensor(inUb);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Muls(s2Ub, s2Ub, -1.0f, r_pad8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(s2Ub, s2Ub, r_pad8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(s2Ub, s2Ub, 1.0f, r_pad8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(s2Ub, s2Ub, r_pad8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(s2Ub, s2Ub, 2.0f, r_pad8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(brcbS, s2Ub, static_cast<uint8_t>(r_pad8 / 8u), {1, 8});
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(veF[0],  veF[0],  brcbS, 64, static_cast<uint8_t>(cur_r), rpRowScalar);
        AscendC::Mul(veF[D2], veF[D2], brcbS, 64, static_cast<uint8_t>(cur_r), rpRowScalar);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(vF, vF, veF, cur_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(voUb, vF, AscendC::RoundMode::CAST_RINT, cur_el);
        outQ.EnQue(voUb);
        s2Q.EnQue(s2Ub);

        voUb = outQ.DeQue<bfloat16_t>();
        s2Ub = s2Q.DeQue<float>();
        AscendC::DataCopy(voGm[el_off], voUb, cur_el);
        AscendC::DataCopy(s2Gm[r0], s2Ub, r_pad8);
        outQ.FreeTensor(voUb);
        s2Q.FreeTensor(s2Ub);
    }
}

extern "C" __global__ __aicore__ void fused_ve_gate_bwd_kernel(
    GM_ADDR dv_addr, GM_ADDR ve_addr, GM_ADDR sig2_addr,
    GM_ADDR dve_addr, GM_ADDR dgr_addr, uint32_t n_rows)
{
    constexpr uint32_t D = 128;
    constexpr uint32_t D2 = 64;
    constexpr uint32_t TILE_R = 16;
    constexpr uint32_t MAX_EL = TILE_R * D;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    uint64_t total_el = static_cast<uint64_t>(n_rows) * D;
    AscendC::GlobalTensor<bfloat16_t> dvGm, veGm, dveGm, dgrGm;
    AscendC::GlobalTensor<float> s2Gm;
    dvGm.SetGlobalBuffer((__gm__ bfloat16_t*)dv_addr, total_el);
    veGm.SetGlobalBuffer((__gm__ bfloat16_t*)ve_addr, total_el);
    s2Gm.SetGlobalBuffer((__gm__ float*)sig2_addr, n_rows);
    dveGm.SetGlobalBuffer((__gm__ bfloat16_t*)dve_addr, total_el);
    dgrGm.SetGlobalBuffer((__gm__ bfloat16_t*)dgr_addr, n_rows);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ, s2Q;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> dveQ, dgrQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(inQ,  2, 2u * MAX_EL * sizeof(bfloat16_t)); // 24 KB
    pipe.InitBuffer(s2Q,  2, 32u * sizeof(float));              // 256 B
    pipe.InitBuffer(dveQ, 2, MAX_EL * sizeof(bfloat16_t));      // 12 KB
    pipe.InitBuffer(dgrQ, 2, 32u * sizeof(bfloat16_t));         // 128 B
    pipe.InitBuffer(buf, 40 * 1024);                            // 40 KB
    // Total ~77 KB << 192 KB!

    uint32_t off = 0;
    auto dvF   = UbAlloc<float>(buf, MAX_EL, off);
    auto veF   = UbAlloc<float>(buf, MAX_EL, off);
    auto tmpF  = UbAlloc<float>(buf, MAX_EL, off);
    auto dgrF  = UbAlloc<float>(buf, 32, off);
    auto derF  = UbAlloc<float>(buf, 32, off);
    auto brcbS = UbAlloc<float>(buf, TILE_R * 8 + 64, off);
    AscendC::BinaryRepeatParams rpSame(1, 1, 1, 16, 16, 16);
    AscendC::BinaryRepeatParams rpRowScalar(1, 1, 0, 16, 16, 1);

    uint32_t n_tiles = (n_rows + TILE_R - 1u) / TILE_R;
    for (uint32_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint32_t r0 = t * TILE_R;
        uint32_t cur_r = (r0 + TILE_R <= n_rows) ? TILE_R : (n_rows - r0);
        uint32_t cur_el = cur_r * D;
        uint32_t r_pad8 = ((cur_r + 7u) / 8u) * 8u;
        uint64_t el_off = static_cast<uint64_t>(r0) * D;

        auto inUb = inQ.AllocTensor<bfloat16_t>();
        auto s2Ub = s2Q.AllocTensor<float>();
        AscendC::DataCopy(inUb[0],      dvGm[el_off], cur_el);
        AscendC::DataCopy(inUb[MAX_EL], veGm[el_off], cur_el);
        AscendC::DataCopy(s2Ub,         s2Gm[r0], r_pad8);
        inQ.EnQue(inUb);
        s2Q.EnQue(s2Ub);

        inUb = inQ.DeQue<bfloat16_t>();
        s2Ub = s2Q.DeQue<float>();
        auto dveUb = dveQ.AllocTensor<bfloat16_t>();
        auto dgrUb = dgrQ.AllocTensor<bfloat16_t>();

        AscendC::Cast(dvF, inUb[0],      AscendC::RoundMode::CAST_NONE, cur_el);
        AscendC::Cast(veF, inUb[MAX_EL], AscendC::RoundMode::CAST_NONE, cur_el);
        inQ.FreeTensor(inUb);
        AscendC::Brcb(brcbS, s2Ub, static_cast<uint8_t>(r_pad8 / 8u), {1, 8});
        AscendC::PipeBarrier<PIPE_V>();

        // dve = dv * sig2
        AscendC::Mul(tmpF[0],  dvF[0],  brcbS, 64, static_cast<uint8_t>(cur_r), rpRowScalar);
        AscendC::Mul(tmpF[D2], dvF[D2], brcbS, 64, static_cast<uint8_t>(cur_r), rpRowScalar);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dveUb, tmpF, AscendC::RoundMode::CAST_RINT, cur_el);
        dveQ.EnQue(dveUb);

        // Zero-scalar-loop dot(dv, ve) * sig2 * (1 - 0.5 * sig2)
        AscendC::Mul(dvF, dvF, veF, cur_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(dvF[0], dvF[0], dvF[D2], 64, static_cast<uint8_t>(cur_r), rpSame);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(dgrF, dvF, 64, static_cast<int32_t>(cur_r), 1, 1, 16);
        AscendC::Muls(derF, s2Ub, -0.5f, r_pad8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(derF, derF, 1.0f, r_pad8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(derF, derF, s2Ub, r_pad8);
        s2Q.FreeTensor(s2Ub);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(dgrF, dgrF, derF, r_pad8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dgrUb, dgrF, AscendC::RoundMode::CAST_RINT, r_pad8);
        dgrQ.EnQue(dgrUb);

        dveUb = dveQ.DeQue<bfloat16_t>();
        dgrUb = dgrQ.DeQue<bfloat16_t>();
        AscendC::DataCopy(dveGm[el_off], dveUb, cur_el);
        AscendC::DataCopy(dgrGm[r0], dgrUb, ((cur_r + 15u) / 16u) * 16u);
        dveQ.FreeTensor(dveUb);
        dgrQ.FreeTensor(dgrUb);
    }
}

void fused_ve_gate_fwd_do(uint32_t bd, void* s, uint8_t* v, uint8_t* ve, uint8_t* gr, uint8_t* vo, uint8_t* s2, uint32_t nr) {
    fused_ve_gate_fwd_kernel<<<bd, nullptr, s>>>(v, ve, gr, vo, s2, nr);
}
void fused_ve_gate_bwd_do(uint32_t bd, void* s, uint8_t* dv, uint8_t* ve, uint8_t* s2, uint8_t* dve, uint8_t* dgr, uint32_t nr) {
    fused_ve_gate_bwd_kernel<<<bd, nullptr, s>>>(dv, ve, s2, dve, dgr, nr);
}

// ============================================================================
// Kernel 9: Fused Softcap + CrossEntropy Forward+Backward in ONE Kernel!
// Eliminates ALL FP32 logits/th/d_capped HBM tensors (8x less HBM traffic)!
// Uses constant shift M = cap (15.0f) since cap*tanh(x/cap) in [-cap, +cap]!
// UB: ~85 KB (TILE = 4096) << 192 KB.
// ============================================================================
extern "C" __global__ __aicore__ void fused_softcap_ce_fwd_bwd_kernel(
    GM_ADDR logits_addr, GM_ADDR targets_addr,
    GM_ADDR dlogits_addr, GM_ADDR losses_addr,
    uint32_t N, uint32_t V, float cap, float scale_n)
{
    constexpr uint32_t TILE = 2048;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();
    float inv_cap = 1.0f / cap;

    AscendC::GlobalTensor<bfloat16_t> xGm, dxGm;
    AscendC::GlobalTensor<int32_t> tGm;
    AscendC::GlobalTensor<float> lGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)logits_addr, static_cast<uint64_t>(N) * V);
    dxGm.SetGlobalBuffer((__gm__ bfloat16_t*)dlogits_addr, static_cast<uint64_t>(N) * V);
    tGm.SetGlobalBuffer((__gm__ int32_t*)targets_addr, N);
    lGm.SetGlobalBuffer((__gm__ float*)losses_addr, blkNum * 8);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(inQ,  2, TILE * sizeof(bfloat16_t)); // 8 KB
    pipe.InitBuffer(outQ, 2, TILE * sizeof(bfloat16_t)); // 8 KB
    pipe.InitBuffer(buf, 148 * 1024);                    // 148 KB (128KB thAll + 16KB xF/capF + 0.6KB)
    // Total = 164 KB << 192 KB!

    uint32_t off = 0;
    auto thAll  = UbAlloc<float>(buf, 32768, off);       // 128 KB (holds entire row of FP32 tanh!)
    auto xF     = UbAlloc<float>(buf, TILE, off);        // 8 KB
    auto capF   = UbAlloc<float>(buf, TILE, off);        // 8 KB
    auto sumAcc = UbAlloc<float>(buf, 64, off);
    auto sumT   = UbAlloc<float>(buf, 64, off);
    auto lossUb = UbAlloc<float>(buf, 8, off);

    uint32_t n_tiles = V / TILE;  // 32768 / 2048 = 16
    float core_loss = 0.0f;

    for (uint32_t row = blkIdx; row < N; row += blkNum) {
        uint64_t row_base = static_cast<uint64_t>(row) * V;
        int32_t tgt = tGm.GetValue(row);
        uint32_t tgt_tile = (tgt >= 0) ? (static_cast<uint32_t>(tgt) / TILE) : 0xFFFFFFFFu;
        uint32_t tgt_off  = (tgt >= 0) ? (static_cast<uint32_t>(tgt) % TILE) : 0u;

        AscendC::Duplicate(sumAcc, 0.0f, 32);
        AscendC::PipeBarrier<PIPE_V>();
        float tgt_val = 0.0f;

        // Pass 1: Load logits ONCE, compute tanh ONCE into thAll, accumulate sum_exp!
        for (uint32_t t = 0; t < n_tiles; ++t) {
            uint64_t t_base = row_base + static_cast<uint64_t>(t) * TILE;
            auto xUb = inQ.AllocTensor<bfloat16_t>();
            AscendC::DataCopy(xUb, xGm[t_base], TILE);
            inQ.EnQue(xUb);

            xUb = inQ.DeQue<bfloat16_t>();
            AscendC::Cast(xF, xUb, AscendC::RoundMode::CAST_NONE, TILE);
            inQ.FreeTensor(xUb);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(xF, xF, inv_cap, TILE);
            AscendC::PipeBarrier<PIPE_V>();
            auto thSlice = thAll[t * TILE];
            AscendC::Tanh(thSlice, xF, TILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(capF, thSlice, cap, TILE);
            AscendC::PipeBarrier<PIPE_V>();
            if (t == tgt_tile) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                tgt_val = capF.GetValue(tgt_off);
            }
            AscendC::Adds(capF, capF, -cap, TILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(capF, capF, TILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(sumT, capF, 64, 32, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(sumAcc, sumAcc, sumT, 32);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::WholeReduceSum(sumT, sumAcc, 32, 1, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float sum_exp = sumT.GetValue(0);
        float inv_sum = 1.0f / sum_exp;
        sumT.SetValue(0, sum_exp);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Ln(sumT, sumT, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        core_loss += (cap - tgt_val) + sumT.GetValue(0);

        // Pass 2: ZERO GM reads, ZERO Tanh! Read th directly from UB thAll!
        for (uint32_t t = 0; t < n_tiles; ++t) {
            uint64_t t_base = row_base + static_cast<uint64_t>(t) * TILE;
            auto dxUb = outQ.AllocTensor<bfloat16_t>();
            auto thSlice = thAll[t * TILE];
            AscendC::Muls(capF, thSlice, cap, TILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(capF, capF, -cap, TILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(capF, capF, TILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(capF, capF, inv_sum, TILE);
            if (t == tgt_tile) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                capF.SetValue(tgt_off, capF.GetValue(tgt_off) - 1.0f);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            } else {
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Mul(xF, thSlice, thSlice, TILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(xF, xF, -scale_n, TILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(xF, xF, scale_n, TILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(capF, capF, xF, TILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(dxUb, capF, AscendC::RoundMode::CAST_RINT, TILE);
            outQ.EnQue(dxUb);

            dxUb = outQ.DeQue<bfloat16_t>();
            AscendC::DataCopy(dxGm[t_base], dxUb, TILE);
            outQ.FreeTensor(dxUb);
        }
    }
    lossUb.SetValue(0, core_loss);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::DataCopy(lGm[blkIdx * 8], lossUb, 8);
}

extern "C" __global__ __aicore__ void fused_relu2_h_only_fwd_kernel(
    GM_ADDR x_addr, GM_ADDR h_addr, uint64_t total_el)
{
    constexpr uint32_t TILE = 8192;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<bfloat16_t> xGm, hGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr, total_el);
    hGm.SetGlobalBuffer((__gm__ bfloat16_t*)h_addr, total_el);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;
    pipe.InitBuffer(inQ, 2, TILE * sizeof(bfloat16_t));   // 32 KB
    pipe.InitBuffer(outQ, 2, TILE * sizeof(bfloat16_t));  // 32 KB
    pipe.InitBuffer(tmpBuf, TILE * sizeof(float));        // 32 KB
    // Total = 96 KB << 192 KB!
    auto xF = tmpBuf.Get<float>(TILE);

    uint64_t n_tiles = (total_el + TILE - 1) / TILE;
    for (uint64_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint64_t base = t * TILE;
        uint32_t cur = static_cast<uint32_t>((base + TILE <= total_el) ? TILE : (total_el - base));
        uint32_t cur_pad = ((cur + 15u) / 16u) * 16u;

        auto xUb = inQ.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(xUb, xGm[base], cur_pad);
        inQ.EnQue(xUb);

        xUb = inQ.DeQue<bfloat16_t>();
        auto hUb = outQ.AllocTensor<bfloat16_t>();
        AscendC::Cast(xF, xUb, AscendC::RoundMode::CAST_NONE, cur_pad);
        inQ.FreeTensor(xUb);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(xF, xF, 0.0f, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(xF, xF, xF, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(hUb, xF, AscendC::RoundMode::CAST_RINT, cur_pad);
        outQ.EnQue(hUb);

        hUb = outQ.DeQue<bfloat16_t>();
        AscendC::DataCopy(hGm[base], hUb, cur_pad);
        outQ.FreeTensor(hUb);
    }
}

extern "C" __global__ __aicore__ void fused_relu2_from_h_bwd_kernel(
    GM_ADDR g_addr, GM_ADDR h_addr, GM_ADDR gx_addr, uint64_t total_el)
{
    constexpr uint32_t TILE = 8192;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<bfloat16_t> gGm, hGm, gxGm;
    gGm.SetGlobalBuffer((__gm__ bfloat16_t*)g_addr, total_el);
    hGm.SetGlobalBuffer((__gm__ bfloat16_t*)h_addr, total_el);
    gxGm.SetGlobalBuffer((__gm__ bfloat16_t*)gx_addr, total_el);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inGQ, inHQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;
    pipe.InitBuffer(inGQ, 2, TILE * sizeof(bfloat16_t));  // 32 KB
    pipe.InitBuffer(inHQ, 2, TILE * sizeof(bfloat16_t));  // 32 KB
    pipe.InitBuffer(outQ, 2, TILE * sizeof(bfloat16_t));  // 32 KB
    pipe.InitBuffer(tmpBuf, 2 * TILE * sizeof(float));    // 64 KB
    // Total = 160 KB <= 192 KB!
    auto gF = tmpBuf.Get<float>(TILE);
    auto hF = tmpBuf.GetWithOffset<float>(TILE, TILE * sizeof(float));

    uint64_t n_tiles = (total_el + TILE - 1) / TILE;
    for (uint64_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint64_t base = t * TILE;
        uint32_t cur = static_cast<uint32_t>((base + TILE <= total_el) ? TILE : (total_el - base));
        uint32_t cur_pad = ((cur + 15u) / 16u) * 16u;

        auto gUb = inGQ.AllocTensor<bfloat16_t>();
        auto hUb = inHQ.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(gUb, gGm[base], cur_pad);
        AscendC::DataCopy(hUb, hGm[base], cur_pad);
        inGQ.EnQue(gUb);
        inHQ.EnQue(hUb);

        gUb = inGQ.DeQue<bfloat16_t>();
        hUb = inHQ.DeQue<bfloat16_t>();
        auto gxUb = outQ.AllocTensor<bfloat16_t>();
        AscendC::Cast(gF, gUb, AscendC::RoundMode::CAST_NONE, cur_pad);
        AscendC::Cast(hF, hUb, AscendC::RoundMode::CAST_NONE, cur_pad);
        inGQ.FreeTensor(gUb);
        inHQ.FreeTensor(hUb);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sqrt(hF, hF, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(hF, hF, 2.0f, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(gF, gF, hF, cur_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(gxUb, gF, AscendC::RoundMode::CAST_RINT, cur_pad);
        outQ.EnQue(gxUb);

        gxUb = outQ.DeQue<bfloat16_t>();
        AscendC::DataCopy(gxGm[base], gxUb, cur_pad);
        outQ.FreeTensor(gxUb);
    }
}

void fused_softcap_ce_fwd_bwd_do(
    uint32_t bd, void* s, uint8_t* logits, uint8_t* targets, uint8_t* dlogits, uint8_t* losses,
    uint32_t N, uint32_t V, float cap, float scale_n)
{
    fused_softcap_ce_fwd_bwd_kernel<<<bd, nullptr, s>>>(logits, targets, dlogits, losses, N, V, cap, scale_n);
}
void fused_relu2_h_only_fwd_do(uint32_t bd, void* s, uint8_t* x, uint8_t* h, uint64_t el) {
    fused_relu2_h_only_fwd_kernel<<<bd, nullptr, s>>>(x, h, el);
}
void fused_relu2_from_h_bwd_do(uint32_t bd, void* s, uint8_t* g, uint8_t* h, uint8_t* gx, uint64_t el) {
    fused_relu2_from_h_bwd_kernel<<<bd, nullptr, s>>>(g, h, gx, el);
}

// ============================================================================
// Kernel 10: TQue<2> Fused Add + ResMix + RMSNorm Forward (D=1536, TILE_R=2)
// x_new = (a + b).bf16(), mix = ((rl*x_new).bf16() + (xl*x0).bf16()).bf16()
// norm, rstd = rmsnorm(mix)
// UB: ~110 KB << 192 KB
// ============================================================================
extern "C" __global__ __aicore__ void fused_add_resmix_rmsnorm_fwd_kernel(
    GM_ADDR a_addr, GM_ADDR b_addr, GM_ADDR x0_addr,
    GM_ADDR xnew_addr, GM_ADDR mix_addr, GM_ADDR norm_addr, GM_ADDR rstd_addr,
    uint32_t n_rows, float rl, float xl, float eps)
{
    constexpr uint32_t D = 1536;
    constexpr uint32_t TILE_R = 2;
    constexpr uint32_t MAX_EL = TILE_R * D;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<bfloat16_t> aGm, bGm, x0Gm, xnGm, mGm, nGm;
    AscendC::GlobalTensor<float> rGm;
    uint64_t total_el = static_cast<uint64_t>(n_rows) * D;
    aGm.SetGlobalBuffer((__gm__ bfloat16_t*)a_addr, total_el);
    bGm.SetGlobalBuffer((__gm__ bfloat16_t*)b_addr, total_el);
    x0Gm.SetGlobalBuffer((__gm__ bfloat16_t*)x0_addr, total_el);
    xnGm.SetGlobalBuffer((__gm__ bfloat16_t*)xnew_addr, total_el);
    mGm.SetGlobalBuffer((__gm__ bfloat16_t*)mix_addr, total_el);
    nGm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_addr, total_el);
    rGm.SetGlobalBuffer((__gm__ float*)rstd_addr, n_rows);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ, rstdQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(inQ,   2, 3u * MAX_EL * sizeof(bfloat16_t)); // 36 KB
    pipe.InitBuffer(outQ,  2, 3u * MAX_EL * sizeof(bfloat16_t)); // 36 KB
    pipe.InitBuffer(rstdQ, 2, 8u * sizeof(float));               // 64 B
    pipe.InitBuffer(buf, 40 * 1024);                             // 40 KB
    // Total ~112 KB << 192 KB!

    uint32_t off = 0;
    auto xF     = UbAlloc<float>(buf, MAX_EL, off);
    auto x0F    = UbAlloc<float>(buf, MAX_EL, off);
    auto sqF    = UbAlloc<float>(buf, MAX_EL, off);
    auto sumTmp = UbAlloc<float>(buf, 64, off);
    auto sumOut = UbAlloc<float>(buf, 32, off);

    uint32_t n_tiles = (n_rows + TILE_R - 1u) / TILE_R;
    for (uint32_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint32_t r0 = t * TILE_R;
        uint32_t cur_r = (r0 + TILE_R <= n_rows) ? TILE_R : (n_rows - r0);
        uint32_t n_el = cur_r * D;
        uint64_t el_off = static_cast<uint64_t>(r0) * D;

        auto inUb = inQ.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(inUb[0],           aGm[el_off],  n_el);
        AscendC::DataCopy(inUb[MAX_EL],      bGm[el_off],  n_el);
        AscendC::DataCopy(inUb[2u * MAX_EL], x0Gm[el_off], n_el);
        inQ.EnQue(inUb);

        inUb = inQ.DeQue<bfloat16_t>();
        auto outUb  = outQ.AllocTensor<bfloat16_t>();
        auto rstdUb = rstdQ.AllocTensor<float>();
        auto xnUb = outUb[0];
        auto mUb  = outUb[MAX_EL];
        auto nUb  = outUb[2u * MAX_EL];

        // 1. x_new = (a + b).bf16()
        AscendC::Cast(xF,  inUb[0],           AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::Cast(sqF, inUb[MAX_EL],      AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::Cast(x0F, inUb[2u * MAX_EL], AscendC::RoundMode::CAST_NONE, n_el);
        inQ.FreeTensor(inUb);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(xF, xF, sqF, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xnUb, xF, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xF, xnUb, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();

        // 2. mix = ((rl * x_new).bf16() + (xl * x0).bf16()).bf16()
        AscendC::Muls(xF,  xF,  rl, n_el);
        AscendC::Muls(x0F, x0F, xl, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(mUb, xF,  AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::Cast(nUb, x0F, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xF,  mUb, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::Cast(x0F, nUb, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(xF, xF, x0F, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(mUb, xF, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::PipeBarrier<PIPE_V>();

        // 3. RMSNorm on exact BF16 mix
        AscendC::Cast(xF, mUb, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(sqF, xF, xF, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(sumTmp, sqF, 64, static_cast<int32_t>(cur_r * 24), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < cur_r; ++i) {
            AscendC::WholeReduceSum(sumOut[i * 8], sumTmp[i * 24], 24, 1, 1, 1, 8);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        for (uint32_t i = 0; i < cur_r; ++i) {
            float rstd = 1.0f / sqrt(sumOut.GetValue(i * 8) * (1.0f / 1536.0f) + eps);
            rstdUb.SetValue(i, rstd);
            AscendC::Muls(xF[i * D], xF[i * D], rstd, D);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(nUb, xF, AscendC::RoundMode::CAST_RINT, n_el);
        outQ.EnQue(outUb);
        rstdQ.EnQue(rstdUb);

        outUb  = outQ.DeQue<bfloat16_t>();
        rstdUb = rstdQ.DeQue<float>();
        AscendC::DataCopy(xnGm[el_off], outUb[0],           n_el);
        AscendC::DataCopy(mGm[el_off],  outUb[MAX_EL],      n_el);
        AscendC::DataCopy(nGm[el_off],  outUb[2u * MAX_EL], n_el);
        AscendC::DataCopyExtParams rCopyParams{1, static_cast<uint32_t>(cur_r * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad(rGm[r0], rstdUb, rCopyParams);
        outQ.FreeTensor(outUb);
        rstdQ.FreeTensor(rstdUb);
    }
}

// ============================================================================
// Kernel 11: TQue<2> Fused Embedding Bwd Accum (BF16 dy -> FP32 AtomicAdd w_grad)
// Eliminates Cast(BF16->FP32) + MemSet + EmbeddingDenseGradV2 + Add!
// UB: ~73 KB << 192 KB (TILE_R = 4, D = 1536)
// ============================================================================
extern "C" __global__ __aicore__ void fused_embedding_bwd_accum_kernel(
    GM_ADDR dy_addr, GM_ADDR idx_addr, GM_ADDR wgrad_addr,
    uint32_t n_rows, uint32_t V)
{
    constexpr uint32_t D = 1536;
    constexpr uint32_t TILE_R = 4;
    constexpr uint32_t MAX_EL = TILE_R * D;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<bfloat16_t> dyGm;
    AscendC::GlobalTensor<int32_t> idxGm;
    AscendC::GlobalTensor<float> wgGm;
    dyGm.SetGlobalBuffer((__gm__ bfloat16_t*)dy_addr, static_cast<uint64_t>(n_rows) * D);
    idxGm.SetGlobalBuffer((__gm__ int32_t*)idx_addr, n_rows);
    wgGm.SetGlobalBuffer((__gm__ float*)wgrad_addr, static_cast<uint64_t>(V) * D);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> dyQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idxBuf;
    pipe.InitBuffer(dyQ,  2, MAX_EL * sizeof(bfloat16_t)); // 24 KB
    pipe.InitBuffer(outQ, 2, MAX_EL * sizeof(float));      // 48 KB
    pipe.InitBuffer(idxBuf, 64);                           // 64 B
    // Total ~72 KB << 192 KB!
    auto idxUb = idxBuf.Get<int32_t>(8);

    uint32_t n_tiles = (n_rows + TILE_R - 1u) / TILE_R;
    for (uint32_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint32_t r0 = t * TILE_R;
        uint32_t cur_r = (r0 + TILE_R <= n_rows) ? TILE_R : (n_rows - r0);
        uint32_t n_el = cur_r * D;

        auto dyUb = dyQ.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(dyUb, dyGm[static_cast<uint64_t>(r0) * D], n_el);
        dyQ.EnQue(dyUb);

        AscendC::DataCopy(idxUb, idxGm[r0 & ~7u], 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        uint32_t rem = r0 & 7u;
        int32_t toks[4];
        for (uint32_t i = 0; i < cur_r; ++i) {
            toks[i] = idxUb.GetValue(rem + i);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);

        dyUb = dyQ.DeQue<bfloat16_t>();
        auto outUb = outQ.AllocTensor<float>();
        AscendC::Cast(outUb, dyUb, AscendC::RoundMode::CAST_NONE, n_el);
        dyQ.FreeTensor(dyUb);
        outQ.EnQue(outUb);

        outUb = outQ.DeQue<float>();
        AscendC::SetAtomicAdd<float>();
        for (uint32_t i = 0; i < cur_r; ++i) {
            int32_t tok = toks[i];
            if (tok >= 0 && static_cast<uint32_t>(tok) < V) {
                AscendC::DataCopy(wgGm[static_cast<uint64_t>(tok) * D], outUb[i * D], D);
            }
        }
        AscendC::SetAtomicNone();
        outQ.FreeTensor(outUb);
    }
}

void fused_add_resmix_rmsnorm_fwd_do(
    uint32_t bd, void* s,
    uint8_t* a, uint8_t* b, uint8_t* x0,
    uint8_t* xnew, uint8_t* mix, uint8_t* norm, uint8_t* rstd,
    uint32_t n_rows, float rl, float xl, float eps)
{
    fused_add_resmix_rmsnorm_fwd_kernel<<<bd, nullptr, s>>>(a, b, x0, xnew, mix, norm, rstd, n_rows, rl, xl, eps);
}

void fused_embedding_bwd_accum_do(
    uint32_t bd, void* s, uint8_t* dy, uint8_t* idx, uint8_t* wgrad, uint32_t n_rows, uint32_t V)
{
    fused_embedding_bwd_accum_kernel<<<bd, nullptr, s>>>(dy, idx, wgrad, n_rows, V);
}

// ============================================================================
// Kernel 12A & 12B: Fast TQue<2> BNSD <-> BSND Transpose (H=12, D=128, TILE_T=4)
// UB: 48 KB << 192 KB, 100% 32B aligned (256B / 1024B / 12KB bursts)
// ============================================================================
extern "C" __global__ __aicore__ void fast_bnsd_to_bsnd_kernel(
    GM_ADDR in_addr, GM_ADDR out_addr, uint32_t B, uint32_t T, uint32_t H)
{
    constexpr uint32_t D = 128;
    constexpr uint32_t TILE_T = 4;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    uint64_t total_el = static_cast<uint64_t>(B) * T * H * D;
    AscendC::GlobalTensor<bfloat16_t> inGm, outGm;
    inGm.SetGlobalBuffer((__gm__ bfloat16_t*)in_addr, total_el);
    outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_addr, total_el);

    uint32_t max_el = TILE_T * H * D; // 6144 bf16 = 12 KB
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ;
    pipe.InitBuffer(inQ,  2, max_el * sizeof(bfloat16_t)); // 24 KB
    pipe.InitBuffer(outQ, 2, max_el * sizeof(bfloat16_t)); // 24 KB

    uint32_t n_t_tiles = T / TILE_T;
    uint32_t total_tiles = B * n_t_tiles;
    for (uint32_t tile = blkIdx; tile < total_tiles; tile += blkNum) {
        uint32_t b = tile / n_t_tiles;
        uint32_t t0 = (tile % n_t_tiles) * TILE_T;

        auto inUb = inQ.AllocTensor<bfloat16_t>();
        for (uint32_t h = 0; h < H; ++h) {
            uint64_t src_off = (static_cast<uint64_t>(b * H + h) * T + t0) * D;
            AscendC::DataCopy(inUb[h * TILE_T * D], inGm[src_off], TILE_T * D);
        }
        inQ.EnQue(inUb);

        inUb = inQ.DeQue<bfloat16_t>();
        auto outUb = outQ.AllocTensor<bfloat16_t>();
        for (uint32_t ti = 0; ti < TILE_T; ++ti) {
            for (uint32_t h = 0; h < H; ++h) {
                AscendC::DataCopy(outUb[(ti * H + h) * D], inUb[(h * TILE_T + ti) * D], D);
            }
        }
        inQ.FreeTensor(inUb);
        outQ.EnQue(outUb);

        outUb = outQ.DeQue<bfloat16_t>();
        uint64_t dst_off = (static_cast<uint64_t>(b) * T + t0) * H * D;
        AscendC::DataCopy(outGm[dst_off], outUb, max_el);
        outQ.FreeTensor(outUb);
    }
}

extern "C" __global__ __aicore__ void fast_bsnd_to_bnsd_kernel(
    GM_ADDR in_addr, GM_ADDR out_addr, uint32_t B, uint32_t T, uint32_t H)
{
    constexpr uint32_t D = 128;
    constexpr uint32_t TILE_T = 4;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    uint64_t total_el = static_cast<uint64_t>(B) * T * H * D;
    AscendC::GlobalTensor<bfloat16_t> inGm, outGm;
    inGm.SetGlobalBuffer((__gm__ bfloat16_t*)in_addr, total_el);
    outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_addr, total_el);

    uint32_t max_el = TILE_T * H * D;
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ;
    pipe.InitBuffer(inQ,  2, max_el * sizeof(bfloat16_t)); // 24 KB
    pipe.InitBuffer(outQ, 2, max_el * sizeof(bfloat16_t)); // 24 KB

    uint32_t n_t_tiles = T / TILE_T;
    uint32_t total_tiles = B * n_t_tiles;
    for (uint32_t tile = blkIdx; tile < total_tiles; tile += blkNum) {
        uint32_t b = tile / n_t_tiles;
        uint32_t t0 = (tile % n_t_tiles) * TILE_T;

        auto inUb = inQ.AllocTensor<bfloat16_t>();
        uint64_t src_off = (static_cast<uint64_t>(b) * T + t0) * H * D;
        AscendC::DataCopy(inUb, inGm[src_off], max_el);
        inQ.EnQue(inUb);

        inUb = inQ.DeQue<bfloat16_t>();
        auto outUb = outQ.AllocTensor<bfloat16_t>();
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t ti = 0; ti < TILE_T; ++ti) {
                AscendC::DataCopy(outUb[(h * TILE_T + ti) * D], inUb[(ti * H + h) * D], D);
            }
        }
        inQ.FreeTensor(inUb);
        outQ.EnQue(outUb);

        outUb = outQ.DeQue<bfloat16_t>();
        for (uint32_t h = 0; h < H; ++h) {
            uint64_t dst_off = (static_cast<uint64_t>(b * H + h) * T + t0) * D;
            AscendC::DataCopy(outGm[dst_off], outUb[h * TILE_T * D], TILE_T * D);
        }
        outQ.FreeTensor(outUb);
    }
}

// ============================================================================
// Kernel 13A & 13B: TILE_T=4 Pipelined BNSD QKV RoPE+Norm Fwd/Bwd (1024B bursts/head!)
// UB: Fwd ~153 KB, Bwd ~177 KB <= 192 KB, 100% 32B aligned
// ============================================================================
extern "C" __global__ __aicore__ void fused_qkv_rope_norm_fwd_bnsd_kernel(
    GM_ADDR qkv_addr, GM_ADDR cos_addr, GM_ADDR sin_addr,
    GM_ADDR q_out_addr, GM_ADDR k_out_addr, GM_ADDR v_out_addr,
    GM_ADDR q_rstd_addr, GM_ADDR k_rstd_addr,
    uint32_t B, uint32_t T, uint32_t H, float eps)
{
    constexpr uint32_t D = 128;
    constexpr uint32_t D2 = 64;
    constexpr uint32_t TILE_T = 4;

    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    uint64_t total_el = static_cast<uint64_t>(B) * T * H * D;
    uint64_t total_rows = static_cast<uint64_t>(B) * T * H;
    AscendC::GlobalTensor<bfloat16_t> qkvGm, cosGm, sinGm, qOutGm, kOutGm, vOutGm;
    AscendC::GlobalTensor<float> qRstdGm, kRstdGm;
    qkvGm.SetGlobalBuffer((__gm__ bfloat16_t*)qkv_addr, total_el * 3u);
    cosGm.SetGlobalBuffer((__gm__ bfloat16_t*)cos_addr, static_cast<uint64_t>(T) * D2);
    sinGm.SetGlobalBuffer((__gm__ bfloat16_t*)sin_addr, static_cast<uint64_t>(T) * D2);
    qOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_out_addr, total_el);
    kOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_out_addr, total_el);
    vOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_out_addr, total_el);
    qRstdGm.SetGlobalBuffer((__gm__ float*)q_rstd_addr, total_rows);
    kRstdGm.SetGlobalBuffer((__gm__ float*)k_rstd_addr, total_rows);

    uint32_t hd = H * D;
    uint32_t max_rows = TILE_T * H;   // 48
    uint32_t max_el = max_rows * D;   // 6144 bf16 = 12 KB
    uint32_t rstd_pad = 48;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> qkvInQ, csInQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ, rstdQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(qkvInQ, 1, 3u * max_el * sizeof(bfloat16_t));       // 36 KB
    pipe.InitBuffer(csInQ,  1, 2u * TILE_T * D2 * sizeof(bfloat16_t));  // 1 KB
    pipe.InitBuffer(outQ,   2, max_el * sizeof(bfloat16_t));            // 24 KB (pipelined V -> Q -> K!)
    pipe.InitBuffer(rstdQ,  2, rstd_pad * sizeof(float));               // 384 B
    pipe.InitBuffer(buf, 92 * 1024);                                    // 92 KB
    // Total ~154 KB << 192 KB!

    uint32_t off = 0;
    auto xF    = UbAlloc<float>(buf, max_el, off);       // 24 KB
    auto yF    = UbAlloc<float>(buf, max_el, off);       // 24 KB
    auto sqF   = UbAlloc<float>(buf, max_el, off);       // 24 KB
    auto tmpBf = UbAlloc<bfloat16_t>(buf, max_el, off);  // 12 KB
    auto cosF  = UbAlloc<float>(buf, TILE_T * D2, off);  // 1 KB
    auto sinF  = UbAlloc<float>(buf, TILE_T * D2, off);  // 1 KB
    auto brcbF = UbAlloc<float>(buf, max_rows * 8 + 64, off); // 1.8 KB

    uint32_t n_t_tiles = T / TILE_T;
    uint32_t total_tiles = B * n_t_tiles;

    for (uint32_t tile = blkIdx; tile < total_tiles; tile += blkNum) {
        uint32_t b = tile / n_t_tiles;
        uint32_t t0 = (tile % n_t_tiles) * TILE_T;
        uint64_t tok_base = static_cast<uint64_t>(b) * T + t0;
        uint64_t qkv_base = tok_base * (3u * hd);
        uint64_t row_base = tok_base * H;

        auto qkvUb = qkvInQ.AllocTensor<bfloat16_t>();
        auto csUb  = csInQ.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(qkvUb, qkvGm[qkv_base], 3u * max_el);
        AscendC::DataCopy(csUb[0],           cosGm[static_cast<uint64_t>(t0) * D2], TILE_T * D2);
        AscendC::DataCopy(csUb[TILE_T * D2], sinGm[static_cast<uint64_t>(t0) * D2], TILE_T * D2);
        qkvInQ.EnQue(qkvUb);
        csInQ.EnQue(csUb);

        qkvUb = qkvInQ.DeQue<bfloat16_t>();
        csUb  = csInQ.DeQue<bfloat16_t>();
        AscendC::Cast(cosF, csUb[0],           AscendC::RoundMode::CAST_NONE, TILE_T * D2);
        AscendC::Cast(sinF, csUb[TILE_T * D2], AscendC::RoundMode::CAST_NONE, TILE_T * D2);
        csInQ.FreeTensor(csUb);

        // 1. V -> BNSD + async MTE3!
        auto vOut = outQ.AllocTensor<bfloat16_t>();
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t ti = 0; ti < TILE_T; ++ti) {
                AscendC::DataCopy(vOut[(h * TILE_T + ti) * D], qkvUb[ti * 3u * hd + 2u * hd + h * D], D);
            }
        }
        outQ.EnQue(vOut);
        vOut = outQ.DeQue<bfloat16_t>();
        for (uint32_t h = 0; h < H; ++h) {
            uint64_t ho = (static_cast<uint64_t>(b * H + h) * T + t0) * D;
            AscendC::DataCopy(vOutGm[ho], vOut[h * TILE_T * D], TILE_T * D);
        }
        outQ.FreeTensor(vOut);

        // 2. Q -> RoPE+Norm -> BNSD + async MTE3!
        for (uint32_t ti = 0; ti < TILE_T; ++ti) {
            AscendC::DataCopy(tmpBf[ti * hd], qkvUb[ti * 3u * hd], hd);
        }
        auto qOut  = outQ.AllocTensor<bfloat16_t>();
        auto qRstd = rstdQ.AllocTensor<float>();
        AscendC::PipeBarrier<PIPE_V>();
        RoPENormOneFwd(tmpBf, tmpBf, cosF, sinF, xF, yF, sqF, qRstd, brcbF, TILE_T, H, eps);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t ti = 0; ti < TILE_T; ++ti) {
                AscendC::DataCopy(qOut[(h * TILE_T + ti) * D], tmpBf[(ti * H + h) * D], D);
            }
        }
        outQ.EnQue(qOut);
        rstdQ.EnQue(qRstd);
        qOut  = outQ.DeQue<bfloat16_t>();
        qRstd = rstdQ.DeQue<float>();
        for (uint32_t h = 0; h < H; ++h) {
            uint64_t ho = (static_cast<uint64_t>(b * H + h) * T + t0) * D;
            AscendC::DataCopy(qOutGm[ho], qOut[h * TILE_T * D], TILE_T * D);
        }
        AscendC::DataCopy(qRstdGm[row_base], qRstd, rstd_pad);
        outQ.FreeTensor(qOut);
        rstdQ.FreeTensor(qRstd);

        // 3. K -> RoPE+Norm -> BNSD + async MTE3!
        for (uint32_t ti = 0; ti < TILE_T; ++ti) {
            AscendC::DataCopy(tmpBf[ti * hd], qkvUb[ti * 3u * hd + hd], hd);
        }
        qkvInQ.FreeTensor(qkvUb);
        auto kOut  = outQ.AllocTensor<bfloat16_t>();
        auto kRstd = rstdQ.AllocTensor<float>();
        AscendC::PipeBarrier<PIPE_V>();
        RoPENormOneFwd(tmpBf, tmpBf, cosF, sinF, xF, yF, sqF, kRstd, brcbF, TILE_T, H, eps);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t ti = 0; ti < TILE_T; ++ti) {
                AscendC::DataCopy(kOut[(h * TILE_T + ti) * D], tmpBf[(ti * H + h) * D], D);
            }
        }
        outQ.EnQue(kOut);
        rstdQ.EnQue(kRstd);
        kOut  = outQ.DeQue<bfloat16_t>();
        kRstd = rstdQ.DeQue<float>();
        for (uint32_t h = 0; h < H; ++h) {
            uint64_t ho = (static_cast<uint64_t>(b * H + h) * T + t0) * D;
            AscendC::DataCopy(kOutGm[ho], kOut[h * TILE_T * D], TILE_T * D);
        }
        AscendC::DataCopy(kRstdGm[row_base], kRstd, rstd_pad);
        outQ.FreeTensor(kOut);
        rstdQ.FreeTensor(kRstd);
    }
}

extern "C" __global__ __aicore__ void fused_qkv_rope_norm_bwd_bnsd_kernel(
    GM_ADDR q_out_addr, GM_ADDR k_out_addr,
    GM_ADDR dq_in_addr, GM_ADDR dk_in_addr, GM_ADDR dv_in_addr,
    GM_ADDR q_rstd_addr, GM_ADDR k_rstd_addr,
    GM_ADDR cos_addr, GM_ADDR sin_addr,
    GM_ADDR dqkv_addr,
    uint32_t B, uint32_t T, uint32_t H)
{
    constexpr uint32_t D = 128;
    constexpr uint32_t D2 = 64;
    constexpr uint32_t TILE_T = 4;

    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    uint64_t total_el = static_cast<uint64_t>(B) * T * H * D;
    uint64_t total_rows = static_cast<uint64_t>(B) * T * H;
    AscendC::GlobalTensor<bfloat16_t> qOutGm, kOutGm, dqInGm, dkInGm, dvInGm, cosGm, sinGm, dqkvGm;
    AscendC::GlobalTensor<float> qRstdGm, kRstdGm;
    qOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_out_addr, total_el);
    kOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_out_addr, total_el);
    dqInGm.SetGlobalBuffer((__gm__ bfloat16_t*)dq_in_addr, total_el);
    dkInGm.SetGlobalBuffer((__gm__ bfloat16_t*)dk_in_addr, total_el);
    dvInGm.SetGlobalBuffer((__gm__ bfloat16_t*)dv_in_addr, total_el);
    qRstdGm.SetGlobalBuffer((__gm__ float*)q_rstd_addr, total_rows);
    kRstdGm.SetGlobalBuffer((__gm__ float*)k_rstd_addr, total_rows);
    cosGm.SetGlobalBuffer((__gm__ bfloat16_t*)cos_addr, static_cast<uint64_t>(T) * D2);
    sinGm.SetGlobalBuffer((__gm__ bfloat16_t*)sin_addr, static_cast<uint64_t>(T) * D2);
    dqkvGm.SetGlobalBuffer((__gm__ bfloat16_t*)dqkv_addr, total_el * 3u);

    uint32_t hd = H * D;
    uint32_t max_rows = TILE_T * H;   // 48
    uint32_t max_el = max_rows * D;   // 6144 bf16 = 12 KB
    uint32_t rstd_pad = 48;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> rstdInQ, csInQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(inQ,     2, 2u * max_el * sizeof(bfloat16_t));       // 48 KB (pipelined (Q,dQ) -> (K,dK) -> dV!)
    pipe.InitBuffer(rstdInQ, 1, 2u * rstd_pad * sizeof(float));          // 384 B
    pipe.InitBuffer(csInQ,   1, 2u * TILE_T * D2 * sizeof(bfloat16_t));  // 1 KB
    pipe.InitBuffer(outQ,    1, 3u * max_el * sizeof(bfloat16_t));       // 36 KB
    pipe.InitBuffer(buf, 92 * 1024);                                     // 92 KB
    // Total ~178 KB <= 192 KB!

    uint32_t off = 0;
    auto yF       = UbAlloc<float>(buf, max_el, off);       // 24 KB (reused as dxF safely!)
    auto gF       = UbAlloc<float>(buf, max_el, off);       // 24 KB
    auto tmpF     = UbAlloc<float>(buf, max_el, off);       // 24 KB
    auto tmpY     = UbAlloc<bfloat16_t>(buf, max_el, off);  // 12 KB
    auto cosF     = UbAlloc<float>(buf, TILE_T * D2, off);
    auto sinF     = UbAlloc<float>(buf, TILE_T * D2, off);
    auto meanF    = UbAlloc<float>(buf, max_rows + 16, off);
    auto brcbMean = UbAlloc<float>(buf, max_rows * 8 + 64, off);
    auto brcbRstd = UbAlloc<float>(buf, max_rows * 8 + 64, off);

    uint32_t n_t_tiles = T / TILE_T;
    uint32_t total_tiles = B * n_t_tiles;

    for (uint32_t tile = blkIdx; tile < total_tiles; tile += blkNum) {
        uint32_t b = tile / n_t_tiles;
        uint32_t t0 = (tile % n_t_tiles) * TILE_T;
        uint64_t tok_base = static_cast<uint64_t>(b) * T + t0;
        uint64_t dqkv_base = tok_base * (3u * hd);
        uint64_t row_base = tok_base * H;

        // Load rstd + cos/sin + (Q, dQ)
        auto rstdUb = rstdInQ.AllocTensor<float>();
        auto csUb   = csInQ.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(rstdUb[0],        qRstdGm[row_base], rstd_pad);
        AscendC::DataCopy(rstdUb[rstd_pad], kRstdGm[row_base], rstd_pad);
        AscendC::DataCopy(csUb[0],           cosGm[static_cast<uint64_t>(t0) * D2], TILE_T * D2);
        AscendC::DataCopy(csUb[TILE_T * D2], sinGm[static_cast<uint64_t>(t0) * D2], TILE_T * D2);
        rstdInQ.EnQue(rstdUb);
        csInQ.EnQue(csUb);

        auto qIn = inQ.AllocTensor<bfloat16_t>();
        for (uint32_t h = 0; h < H; ++h) {
            uint64_t ho = (static_cast<uint64_t>(b * H + h) * T + t0) * D;
            AscendC::DataCopy(qIn[h * TILE_T * D],          qOutGm[ho], TILE_T * D);
            AscendC::DataCopy(qIn[max_el + h * TILE_T * D], dqInGm[ho], TILE_T * D);
        }
        inQ.EnQue(qIn);

        // Prefetch (K, dK) into 2nd slot of inQ!
        auto kIn = inQ.AllocTensor<bfloat16_t>();
        for (uint32_t h = 0; h < H; ++h) {
            uint64_t ho = (static_cast<uint64_t>(b * H + h) * T + t0) * D;
            AscendC::DataCopy(kIn[h * TILE_T * D],          kOutGm[ho], TILE_T * D);
            AscendC::DataCopy(kIn[max_el + h * TILE_T * D], dkInGm[ho], TILE_T * D);
        }
        inQ.EnQue(kIn);

        rstdUb = rstdInQ.DeQue<float>();
        csUb   = csInQ.DeQue<bfloat16_t>();
        AscendC::Cast(cosF, csUb[0],           AscendC::RoundMode::CAST_NONE, TILE_T * D2);
        AscendC::Cast(sinF, csUb[TILE_T * D2], AscendC::RoundMode::CAST_NONE, TILE_T * D2);
        csInQ.FreeTensor(csUb);

        auto dqkvUb = outQ.AllocTensor<bfloat16_t>();

        // 1. Process (Q, dQ) using dqkvUb[0..max_el] as scratch for tmpG!
        qIn = inQ.DeQue<bfloat16_t>();
        for (uint32_t ti = 0; ti < TILE_T; ++ti) {
            for (uint32_t h = 0; h < H; ++h) {
                AscendC::DataCopy(tmpY[(ti * H + h) * D],   qIn[(h * TILE_T + ti) * D], D);
                AscendC::DataCopy(dqkvUb[(ti * H + h) * D], qIn[max_el + (h * TILE_T + ti) * D], D);
            }
        }
        inQ.FreeTensor(qIn);
        AscendC::PipeBarrier<PIPE_V>();
        auto qRstdL = rstdUb[0];
        RoPENormOneBwd(tmpY, dqkvUb, qRstdL, tmpY, cosF, sinF, yF, gF, tmpF, yF, meanF, brcbMean, brcbRstd, TILE_T, H);
        AscendC::PipeBarrier<PIPE_V>();
        // Prefetch dV into freed inQ slot!
        auto vIn = inQ.AllocTensor<bfloat16_t>();
        for (uint32_t h = 0; h < H; ++h) {
            uint64_t ho = (static_cast<uint64_t>(b * H + h) * T + t0) * D;
            AscendC::DataCopy(vIn[h * TILE_T * D], dvInGm[ho], TILE_T * D);
        }
        inQ.EnQue(vIn);
        // Copy dQ into final dqkvUb[ti*3*hd] (note: do reverse ti order so dqkvUb[0..max_el] is not clobbered?
        // Actually tmpY holds dQ, dqkvUb is free to overwrite now!)
        for (uint32_t ti = 0; ti < TILE_T; ++ti) {
            AscendC::DataCopy(dqkvUb[ti * 3u * hd], tmpY[ti * hd], hd);
        }

        // 2. Process (K, dK) using dqkvUb[2*max_el..3*max_el] as scratch for tmpG?
        // Safer: unpack dK into tmpY? Need 2 buffers: use dqkvUb[ti*3*hd+hd] after! Wait: we can unpack K into tmpY,
        // and dK into dqkvUb[2*max_el] ONLY IF dqkvUb[2*max_el] doesn't overlap dqkvUb[ti*3*hd] — IT DOES overlap ti=2,3!
        // Instead, cast directly from kIn (BNSD) -> yF/gF via per-head transpose? No, even simpler: unpack K into tmpY,
        // Cast tmpY -> yF FIRST, then unpack dK into tmpY, Cast tmpY -> gF! ZERO extra buffer!!
        kIn = inQ.DeQue<bfloat16_t>();
        for (uint32_t ti = 0; ti < TILE_T; ++ti) {
            for (uint32_t h = 0; h < H; ++h) {
                AscendC::DataCopy(tmpY[(ti * H + h) * D], kIn[(h * TILE_T + ti) * D], D);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        // Wait: RoPENormOneBwd casts yUb->yF and gUb->gF! Let's reuse vIn[max_el] as scratch? vIn is inQ (MTE2), don't write to it!
        // Look at dqkvUb: ti=0..3 wrote [0, 3*hd, 6*hd, 9*hd] (slots 0, 3, 6, 9 out of 12). Not contiguous.
        // Just transpose K in-place into kIn[0]? Wait: kIn is already DeQued (V owns it)! No, don't alias.
        // We have 14 KB free in UB (178 -> 190 KB) OR just do K->tmpY, Cast->yF, dK->tmpY, and write inline Bwd!
        // Even cleaner: unpack K into tmpY, unpack dK into dqkvUb[...], NO — just write RoPENormOneBwdPreCast!
        AscendC::Cast(yF, tmpY, AscendC::RoundMode::CAST_NONE, max_el);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t ti = 0; ti < TILE_T; ++ti) {
            for (uint32_t h = 0; h < H; ++h) {
                AscendC::DataCopy(tmpY[(ti * H + h) * D], kIn[max_el + (h * TILE_T + ti) * D], D);
            }
        }
        inQ.FreeTensor(kIn);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(gF, tmpY, AscendC::RoundMode::CAST_NONE, max_el);
        AscendC::PipeBarrier<PIPE_V>();
        {
            AscendC::BinaryRepeatParams rpBcast(1, 1, 1, 16, 16, 0);
            AscendC::BinaryRepeatParams rpSame(1, 1, 1, 16, 16, 16);
            AscendC::BinaryRepeatParams rpRowScalar(1, 1, 0, 16, 16, 1);
            AscendC::Mul(tmpF, yF, gF, max_el);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(tmpF[0], tmpF[0], tmpF[D2], 64, static_cast<uint8_t>(max_rows), rpSame);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(meanF, tmpF, 64, static_cast<int32_t>(max_rows), 1, 1, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(meanF, meanF, 1.0f / 128.0f, rstd_pad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(brcbMean, meanF, static_cast<uint8_t>(rstd_pad / 8u), {1, 8});
            AscendC::Brcb(brcbRstd, rstdUb[rstd_pad], static_cast<uint8_t>(rstd_pad / 8u), {1, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmpF[0],  yF[0],  brcbMean, 64, static_cast<uint8_t>(max_rows), rpRowScalar);
            AscendC::Mul(tmpF[D2], yF[D2], brcbMean, 64, static_cast<uint8_t>(max_rows), rpRowScalar);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(gF, gF, tmpF, max_el);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(gF[0],  gF[0],  brcbRstd, 64, static_cast<uint8_t>(max_rows), rpRowScalar);
            AscendC::Mul(gF[D2], gF[D2], brcbRstd, 64, static_cast<uint8_t>(max_rows), rpRowScalar);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t ti = 0; ti < TILE_T; ++ti) {
                uint32_t ro = ti * H * D;
                uint32_t co = ti * D2;
                AscendC::Mul(yF[ro],       gF[ro],       cosF[co], 64, static_cast<uint8_t>(H), rpBcast);
                AscendC::Mul(tmpF[ro],     gF[ro + D2],  sinF[co], 64, static_cast<uint8_t>(H), rpBcast);
                AscendC::Mul(yF[ro + D2],  gF[ro + D2],  cosF[co], 64, static_cast<uint8_t>(H), rpBcast);
                AscendC::Mul(tmpF[ro + D2],gF[ro],       sinF[co], 64, static_cast<uint8_t>(H), rpBcast);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(yF[0],  yF[0],  tmpF[0],  64, static_cast<uint8_t>(max_rows), rpSame);
            AscendC::Add(yF[D2], yF[D2], tmpF[D2], 64, static_cast<uint8_t>(max_rows), rpSame);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpY, yF, AscendC::RoundMode::CAST_RINT, max_el);
        }
        rstdInQ.FreeTensor(rstdUb);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t ti = 0; ti < TILE_T; ++ti) {
            AscendC::DataCopy(dqkvUb[ti * 3u * hd + hd], tmpY[ti * hd], hd);
        }

        // 3. Pack dV from vIn
        vIn = inQ.DeQue<bfloat16_t>();
        for (uint32_t ti = 0; ti < TILE_T; ++ti) {
            for (uint32_t h = 0; h < H; ++h) {
                AscendC::DataCopy(dqkvUb[ti * 3u * hd + 2u * hd + h * D], vIn[(h * TILE_T + ti) * D], D);
            }
        }
        inQ.FreeTensor(vIn);
        outQ.EnQue(dqkvUb);

        dqkvUb = outQ.DeQue<bfloat16_t>();
        AscendC::DataCopy(dqkvGm[dqkv_base], dqkvUb, 3u * max_el);
        outQ.FreeTensor(dqkvUb);
    }
}

void fast_bnsd_to_bsnd_do(uint32_t bd, void* s, uint8_t* inp, uint8_t* out, uint32_t B, uint32_t T, uint32_t H) {
    fast_bnsd_to_bsnd_kernel<<<bd, nullptr, s>>>(inp, out, B, T, H);
}
void fast_bsnd_to_bnsd_do(uint32_t bd, void* s, uint8_t* inp, uint8_t* out, uint32_t B, uint32_t T, uint32_t H) {
    fast_bsnd_to_bnsd_kernel<<<bd, nullptr, s>>>(inp, out, B, T, H);
}
void fused_qkv_rope_norm_fwd_bnsd_do(
    uint32_t bd, void* s, uint8_t* qkv, uint8_t* cos, uint8_t* sin,
    uint8_t* qo, uint8_t* ko, uint8_t* vo, uint8_t* qr, uint8_t* kr,
    uint32_t B, uint32_t T, uint32_t H, float eps) {
    fused_qkv_rope_norm_fwd_bnsd_kernel<<<bd, nullptr, s>>>(qkv, cos, sin, qo, ko, vo, qr, kr, B, T, H, eps);
}
void fused_qkv_rope_norm_bwd_bnsd_do(
    uint32_t bd, void* s, uint8_t* q, uint8_t* k, uint8_t* dq, uint8_t* dk, uint8_t* dv,
    uint8_t* qr, uint8_t* kr, uint8_t* cos, uint8_t* sin, uint8_t* dqkv,
    uint32_t B, uint32_t T, uint32_t H) {
    fused_qkv_rope_norm_bwd_bnsd_kernel<<<bd, nullptr, s>>>(q, k, dq, dk, dv, qr, kr, cos, sin, dqkv, B, T, H);
}

// ============================================================================
// Kernel 14: TQue<2> Fused ResMix+RMSNorm Bwd with In-Place gx0 Accumulation
// Eliminates 92 Add(16,2048,1536) + 92 100MB allocs in autograd!
// UB: ~148 KB << 192 KB, 100% 32B aligned
// ============================================================================
extern "C" __global__ __aicore__ void fused_resmix_rmsnorm_bwd_accum_kernel(
    GM_ADDR gmix_addr, GM_ADDR gnorm_addr, GM_ADDR ynorm_addr, GM_ADDR rstd_addr,
    GM_ADDR x_addr, GM_ADDR x0_addr,
    GM_ADDR gx_addr, GM_ADDR gx0_accum_addr, GM_ADDR part_addr,
    uint32_t n_rows, float rl, float xl)
{
    constexpr uint32_t D = 1536;
    constexpr uint32_t TILE_R = 2;
    constexpr uint32_t MAX_EL = TILE_R * D;
    uint32_t blkIdx = AscendC::GetBlockIdx();
    uint32_t blkNum = AscendC::GetBlockNum();

    AscendC::GlobalTensor<bfloat16_t> gmGm, gnGm, ynGm, xGm, x0Gm, gxGm, gx0Gm;
    AscendC::GlobalTensor<float> rGm, partGm;
    uint64_t total_el = static_cast<uint64_t>(n_rows) * D;
    gmGm.SetGlobalBuffer((__gm__ bfloat16_t*)gmix_addr, total_el);
    gnGm.SetGlobalBuffer((__gm__ bfloat16_t*)gnorm_addr, total_el);
    ynGm.SetGlobalBuffer((__gm__ bfloat16_t*)ynorm_addr, total_el);
    rGm.SetGlobalBuffer((__gm__ float*)rstd_addr, n_rows);
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr, total_el);
    x0Gm.SetGlobalBuffer((__gm__ bfloat16_t*)x0_addr, total_el);
    gxGm.SetGlobalBuffer((__gm__ bfloat16_t*)gx_addr, total_el);
    gx0Gm.SetGlobalBuffer((__gm__ bfloat16_t*)gx0_accum_addr, total_el);
    partGm.SetGlobalBuffer((__gm__ float*)part_addr, blkNum * 16);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQ, rstdQ;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(inQ,   2, 6u * MAX_EL * sizeof(bfloat16_t)); // 72 KB (gmix, gnorm, ynorm, x, x0, gx0_prev)
    pipe.InitBuffer(rstdQ, 2, 8u * sizeof(float));               // 64 B
    pipe.InitBuffer(outQ,  2, 2u * MAX_EL * sizeof(bfloat16_t)); // 24 KB (gx, gx0_new)
    pipe.InitBuffer(buf, 52 * 1024);                             // 52 KB
    // Total ~148 KB << 192 KB!

    uint32_t off = 0;
    auto fA     = UbAlloc<float>(buf, MAX_EL, off);
    auto fB     = UbAlloc<float>(buf, MAX_EL, off);
    auto fC     = UbAlloc<float>(buf, MAX_EL, off);
    auto ubTmp  = UbAlloc<bfloat16_t>(buf, MAX_EL, off);
    auto ubTmp2 = UbAlloc<bfloat16_t>(buf, MAX_EL, off);
    auto accRl  = UbAlloc<float>(buf, 64, off);
    auto accXl  = UbAlloc<float>(buf, 64, off);
    auto sumTmp = UbAlloc<float>(buf, 64, off);
    auto sumOut = UbAlloc<float>(buf, 32, off);
    auto outP   = UbAlloc<float>(buf, 16, off);

    AscendC::Duplicate(accRl, 0.0f, 64);
    AscendC::Duplicate(accXl, 0.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();

    uint32_t n_tiles = (n_rows + TILE_R - 1u) / TILE_R;
    for (uint32_t t = blkIdx; t < n_tiles; t += blkNum) {
        uint32_t r0 = t * TILE_R;
        uint32_t cur_r = (r0 + TILE_R <= n_rows) ? TILE_R : (n_rows - r0);
        uint32_t n_el = cur_r * D;
        uint64_t el_off = static_cast<uint64_t>(r0) * D;

        auto inUb   = inQ.AllocTensor<bfloat16_t>();
        auto rstdUb = rstdQ.AllocTensor<float>();
        AscendC::DataCopy(inUb[0],           gmGm[el_off],  n_el);
        AscendC::DataCopy(inUb[MAX_EL],      gnGm[el_off],  n_el);
        AscendC::DataCopy(inUb[2u * MAX_EL], ynGm[el_off],  n_el);
        AscendC::DataCopy(inUb[3u * MAX_EL], xGm[el_off],   n_el);
        AscendC::DataCopy(inUb[4u * MAX_EL], x0Gm[el_off],  n_el);
        AscendC::DataCopy(inUb[5u * MAX_EL], gx0Gm[el_off], n_el);
        AscendC::DataCopy(rstdUb, rGm[r0 & ~7u], 8);
        inQ.EnQue(inUb);
        rstdQ.EnQue(rstdUb);

        inUb   = inQ.DeQue<bfloat16_t>();
        rstdUb = rstdQ.DeQue<float>();
        auto outUb = outQ.AllocTensor<bfloat16_t>();

        AscendC::Cast(fA, inUb[MAX_EL],      AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::Cast(fB, inUb[2u * MAX_EL], AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(fC, fA, fB, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(sumTmp, fC, 64, static_cast<int32_t>(cur_r * 24), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < cur_r; ++i) {
            AscendC::WholeReduceSum(sumOut[i * 8], sumTmp[i * 24], 24, 1, 1, 1, 8);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        for (uint32_t i = 0; i < cur_r; ++i) {
            float mean_dot = sumOut.GetValue(i * 8) * (1.0f / 1536.0f);
            float rstd = rstdUb.GetValue((r0 & 7u) + i);
            AscendC::Axpy(fA[i * D], fB[i * D], -mean_dot, D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(fA[i * D], fA[i * D], rstd, D);
        }
        rstdQ.FreeTensor(rstdUb);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubTmp, fA, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::Cast(fB, inUb[0], AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(fA, ubTmp, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(fA, fA, fB, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubTmp, fA, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(fA, ubTmp, AscendC::RoundMode::CAST_NONE, n_el);

        AscendC::Cast(fB, inUb[3u * MAX_EL], AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::Cast(fC, inUb[4u * MAX_EL], AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(fB, fA, fB, n_el);
        AscendC::Mul(fC, fA, fC, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubTmp,  fB, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::Cast(ubTmp2, fC, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(fB, ubTmp,  AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::Cast(fC, ubTmp2, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();

        int32_t n_rep = static_cast<int32_t>(cur_r * 24);
        AscendC::WholeReduceSum(sumTmp, fB, 64, n_rep, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(accRl, accRl, sumTmp, n_rep);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(sumTmp, fC, 64, n_rep, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(accXl, accXl, sumTmp, n_rep);
        AscendC::PipeBarrier<PIPE_V>();

        // gx = (g_tot * rl).bf16(), gx0_new = (gx0_prev + (g_tot * xl).bf16()).bf16()
        AscendC::Muls(fB, fA, rl, n_el);
        AscendC::Muls(fC, fA, xl, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outUb[0], fB, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::Cast(ubTmp,    fC, AscendC::RoundMode::CAST_RINT, n_el);
        AscendC::Cast(fA, inUb[5u * MAX_EL], AscendC::RoundMode::CAST_NONE, n_el); // gx0_prev
        inQ.FreeTensor(inUb);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(fC, ubTmp, AscendC::RoundMode::CAST_NONE, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(fC, fC, fA, n_el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outUb[MAX_EL], fC, AscendC::RoundMode::CAST_RINT, n_el);
        outQ.EnQue(outUb);

        outUb = outQ.DeQue<bfloat16_t>();
        AscendC::DataCopy(gxGm[el_off],  outUb[0],      n_el);
        AscendC::DataCopy(gx0Gm[el_off], outUb[MAX_EL], n_el);
        outQ.FreeTensor(outUb);
    }

    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(sumTmp,    accRl, 48, 1, 1, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(sumTmp[8], accXl, 48, 1, 1, 1, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    outP.SetValue(0, sumTmp.GetValue(0));
    outP.SetValue(1, sumTmp.GetValue(8));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::DataCopy(partGm[blkIdx * 16], outP, 8);
}

void fused_resmix_rmsnorm_bwd_accum_do(
    uint32_t bd, void* s,
    uint8_t* gmix, uint8_t* gnorm, uint8_t* ynorm, uint8_t* rstd,
    uint8_t* x, uint8_t* x0, uint8_t* gx, uint8_t* gx0_accum, uint8_t* part,
    uint32_t n_rows, float rl, float xl)
{
    fused_resmix_rmsnorm_bwd_accum_kernel<<<bd, nullptr, s>>>(
        gmix, gnorm, ynorm, rstd, x, x0, gx, gx0_accum, part, n_rows, rl, xl);
}
