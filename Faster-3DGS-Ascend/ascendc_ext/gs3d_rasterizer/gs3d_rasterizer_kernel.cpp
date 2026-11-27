#include "kernel_operator.h"

constexpr int32_t TILE_W = 16;
constexpr int32_t TILE_H = 16;
constexpr int32_t TILE_PIX = 256;          // 16 x 16 pixels = 1024 bytes FP32
constexpr int32_t G_STRIDE = 16;           // 16 floats = 64 bytes per Gaussian (32B aligned)
constexpr int32_t G_BATCH  = 64;           // 64 Gaussians per DMA burst (4096 bytes)

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAlloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

// ============================================================================
// Round 3 Forward Rasterization Kernel (Ascend C, AI Vector Core)
//   - Precomputed -px, -py per tile
//   - Fused Axpy FMAs for quadratic form power
//   - Scalar Select for n_contrib (no per-Gaussian Duplicate)
//   - Sub(ones, alpha) for transmittance update
// ============================================================================
extern "C" __global__ __aicore__ void gs3d_rasterize_fwd_kernel(
    GM_ADDR sorted_params,
    GM_ADDR active_tiles,
    GM_ADDR active_ranges,
    GM_ADDR out_tile_rgb,
    GM_ADDR out_final_T,
    GM_ADDR out_n_contrib,
    uint32_t num_active,
    uint32_t grid_x,
    float bg_r,
    float bg_g,
    float bg_b)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 40 * 1024);

    uint32_t off = 0;
    auto lxLoc     = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto lyLoc     = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto negPxLoc  = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto negPyLoc  = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto onesLoc   = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto TLoc      = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto outRLoc   = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto outGLoc   = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto outBLoc   = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto dxLoc     = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto dyLoc     = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto powerLoc  = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto tmp1Loc   = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto tmp2Loc   = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto alphaLoc  = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto wLoc      = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto workLoc   = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto redOutLoc = UbAlloc<float>(ubBuf, 8, off);
    auto nContLoc  = UbAlloc<int32_t>(ubBuf, TILE_PIX, off);
    auto nContFLoc = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto gBatchLoc = UbAlloc<float>(ubBuf, G_BATCH * G_STRIDE, off);
    auto mask1     = UbAlloc<uint8_t>(ubBuf, 64, off);
    auto mask2     = UbAlloc<uint8_t>(ubBuf, 64, off);
    auto mask3     = UbAlloc<uint8_t>(ubBuf, 64, off);

    for (int32_t i = 0; i < TILE_PIX; ++i) {
        lxLoc.SetValue(i, -static_cast<float>(i & 15));
        lyLoc.SetValue(i, -static_cast<float>(i >> 4));
    }
    AscendC::Duplicate(onesLoc, 1.0f, TILE_PIX);

    AscendC::GlobalTensor<float> paramsGm;
    paramsGm.SetGlobalBuffer((__gm__ float*)sorted_params);
    AscendC::GlobalTensor<int32_t> tilesGm;
    tilesGm.SetGlobalBuffer((__gm__ int32_t*)active_tiles);
    AscendC::GlobalTensor<int32_t> rangesGm;
    rangesGm.SetGlobalBuffer((__gm__ int32_t*)active_ranges);
    AscendC::GlobalTensor<float> outRgbGm;
    outRgbGm.SetGlobalBuffer((__gm__ float*)out_tile_rgb);
    AscendC::GlobalTensor<float> outTGm;
    outTGm.SetGlobalBuffer((__gm__ float*)out_final_T);
    AscendC::GlobalTensor<int32_t> outNGm;
    outNGm.SetGlobalBuffer((__gm__ int32_t*)out_n_contrib);

    constexpr float MIN_ALPHA = 1.0f / 255.0f;
    constexpr float MAX_ALPHA = 0.99f;
    constexpr float MIN_T     = 1e-4f;

    for (uint32_t idx = blockIdx; idx < num_active; idx += blockNum) {
        int32_t tile_id = tilesGm.GetValue(idx);
        int32_t start   = rangesGm.GetValue(idx * 2);
        int32_t end     = rangesGm.GetValue(idx * 2 + 1);
        int32_t count   = end - start;

        float neg_base_x = -static_cast<float>((tile_id % static_cast<int32_t>(grid_x)) * TILE_W);
        float neg_base_y = -static_cast<float>((tile_id / static_cast<int32_t>(grid_x)) * TILE_H);
        AscendC::Adds(negPxLoc, lxLoc, neg_base_x, TILE_PIX);
        AscendC::Adds(negPyLoc, lyLoc, neg_base_y, TILE_PIX);

        AscendC::Duplicate(TLoc, 1.0f, TILE_PIX);
        AscendC::Duplicate(outRLoc, 0.0f, TILE_PIX);
        AscendC::Duplicate(outGLoc, 0.0f, TILE_PIX);
        AscendC::Duplicate(outBLoc, 0.0f, TILE_PIX);
        AscendC::Duplicate(nContFLoc, 0.0f, TILE_PIX);

        bool tile_done = false;
        for (int32_t k0 = 0; k0 < count && !tile_done; k0 += G_BATCH) {
            int32_t curB = (k0 + G_BATCH <= count) ? G_BATCH : (count - k0);
            AscendC::DataCopy(gBatchLoc, paramsGm[(start + k0) * G_STRIDE], curB * G_STRIDE);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (int32_t j = 0; j < curB; ++j) {
                int32_t base = j * G_STRIDE;
                float mx   = gBatchLoc.GetValue(base + 0);
                float my   = gBatchLoc.GetValue(base + 1);
                float conA = gBatchLoc.GetValue(base + 2);
                float conB = gBatchLoc.GetValue(base + 3);
                float conC = gBatchLoc.GetValue(base + 4);
                float opac = gBatchLoc.GetValue(base + 5);
                float cr   = gBatchLoc.GetValue(base + 6);
                float cg   = gBatchLoc.GetValue(base + 7);
                float cb   = gBatchLoc.GetValue(base + 8);

                AscendC::Adds(dxLoc, negPxLoc, mx, TILE_PIX);
                AscendC::Adds(dyLoc, negPyLoc, my, TILE_PIX);

                AscendC::Mul(tmp1Loc, dxLoc, dxLoc, TILE_PIX);
                AscendC::Muls(powerLoc, tmp1Loc, -0.5f * conA, TILE_PIX);
                AscendC::Mul(tmp2Loc, dyLoc, dyLoc, TILE_PIX);
                AscendC::Axpy(powerLoc, tmp2Loc, -0.5f * conC, TILE_PIX);
                AscendC::Mul(tmp1Loc, dxLoc, dyLoc, TILE_PIX);
                AscendC::Axpy(powerLoc, tmp1Loc, -conB, TILE_PIX);

                AscendC::CompareScalar(mask1, powerLoc, 0.0f, AscendC::CMPMODE::LE, TILE_PIX);
                AscendC::Mins(tmp1Loc, powerLoc, 0.0f, TILE_PIX);
                AscendC::Maxs(tmp1Loc, tmp1Loc, -50.0f, TILE_PIX);
                AscendC::Exp(tmp1Loc, tmp1Loc, TILE_PIX);
                AscendC::Muls(alphaLoc, tmp1Loc, opac, TILE_PIX);
                AscendC::Mins(alphaLoc, alphaLoc, MAX_ALPHA, TILE_PIX);

                AscendC::Select(alphaLoc, mask1, alphaLoc, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_PIX);
                AscendC::CompareScalar(mask2, alphaLoc, MIN_ALPHA, AscendC::CMPMODE::GE, TILE_PIX);
                AscendC::Select(alphaLoc, mask2, alphaLoc, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_PIX);
                AscendC::CompareScalar(mask3, TLoc, MIN_T, AscendC::CMPMODE::GE, TILE_PIX);
                AscendC::Select(alphaLoc, mask3, alphaLoc, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_PIX);

                AscendC::Mul(wLoc, alphaLoc, TLoc, TILE_PIX);

                AscendC::Axpy(outRLoc, wLoc, cr, TILE_PIX);
                AscendC::Axpy(outGLoc, wLoc, cg, TILE_PIX);
                AscendC::Axpy(outBLoc, wLoc, cb, TILE_PIX);

                AscendC::CompareScalar(mask1, wLoc, 0.0f, AscendC::CMPMODE::LE, TILE_PIX);
                AscendC::Select(nContFLoc, mask1, nContFLoc, static_cast<float>(k0 + j + 1), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_PIX);

                AscendC::Sub(tmp1Loc, onesLoc, alphaLoc, TILE_PIX);
                AscendC::Mul(TLoc, TLoc, tmp1Loc, TILE_PIX);

                if (((j + 1) & 15) == 0) {
                    AscendC::ReduceMax(redOutLoc, TLoc, workLoc, TILE_PIX, false);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    if (redOutLoc.GetValue(0) < MIN_T) {
                        tile_done = true;
                        break;
                    }
                }
            }
        }

        AscendC::Axpy(outRLoc, TLoc, bg_r, TILE_PIX);
        AscendC::Axpy(outGLoc, TLoc, bg_g, TILE_PIX);
        AscendC::Axpy(outBLoc, TLoc, bg_b, TILE_PIX);
        AscendC::Cast(nContLoc, nContFLoc, AscendC::RoundMode::CAST_RINT, TILE_PIX);

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(outRgbGm[(idx * 3 + 0) * TILE_PIX], outRLoc, TILE_PIX);
        AscendC::DataCopy(outRgbGm[(idx * 3 + 1) * TILE_PIX], outGLoc, TILE_PIX);
        AscendC::DataCopy(outRgbGm[(idx * 3 + 2) * TILE_PIX], outBLoc, TILE_PIX);
        AscendC::DataCopy(outTGm[idx * TILE_PIX], TLoc, TILE_PIX);
        AscendC::DataCopy(outNGm[idx * TILE_PIX], nContLoc, TILE_PIX);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// ============================================================================
// Round 3 Backward Rasterization Kernel (Ascend C, AI Vector Core)
//   - Eliminates 8/9 PipeBarrier<PIPE_ALL>() per Gaussian by staging all 9
//     ReduceSum outputs into redAllLoc[0..8*8] and doing ONE V->S sync!
//   - Precomputed -px, -py and Axpy FMA fusion
// ============================================================================
extern "C" __global__ __aicore__ void gs3d_rasterize_bwd_kernel(
    GM_ADDR sorted_params,
    GM_ADDR active_tiles,
    GM_ADDR active_ranges,
    GM_ADDR final_T,
    GM_ADDR n_contrib,
    GM_ADDR dL_dtile_rgb,
    GM_ADDR out_pair_grads,
    uint32_t num_active,
    uint32_t grid_x,
    float bg_r,
    float bg_g,
    float bg_b)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 60 * 1024);

    uint32_t off = 0;
    auto lxLoc      = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto lyLoc      = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto negPxLoc   = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto negPyLoc   = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto TLoc       = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto SRLoc      = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto SGLoc      = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto SBLoc      = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto dRLoc      = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto dGLoc      = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto dBLoc      = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto nContFLoc  = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto nContILoc  = UbAlloc<int32_t>(ubBuf, TILE_PIX, off);

    auto dxLoc      = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto dyLoc      = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto powerLoc   = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto GLoc       = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto rawAlpLoc  = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto alphaLoc   = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto inv1mALoc  = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto onesLoc    = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto wLoc       = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto dAlphaLoc  = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto dGLoc2     = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto tmp1Loc    = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto tmp2Loc    = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto workLoc    = UbAlloc<float>(ubBuf, TILE_PIX, off);
    auto redAllLoc  = UbAlloc<float>(ubBuf, 9 * 8, off); // 9 x 32B-aligned slots!

    auto gBatchLoc  = UbAlloc<float>(ubBuf, G_BATCH * G_STRIDE, off);
    auto gradBatch  = UbAlloc<float>(ubBuf, G_BATCH * G_STRIDE, off);
    auto mask1      = UbAlloc<uint8_t>(ubBuf, 64, off);
    auto mask2      = UbAlloc<uint8_t>(ubBuf, 64, off);
    auto mask3      = UbAlloc<uint8_t>(ubBuf, 64, off);

    for (int32_t i = 0; i < TILE_PIX; ++i) {
        lxLoc.SetValue(i, -static_cast<float>(i & 15));
        lyLoc.SetValue(i, -static_cast<float>(i >> 4));
    }
    AscendC::Duplicate(onesLoc, 1.0f, TILE_PIX);

    AscendC::GlobalTensor<float> paramsGm;
    paramsGm.SetGlobalBuffer((__gm__ float*)sorted_params);
    AscendC::GlobalTensor<int32_t> tilesGm;
    tilesGm.SetGlobalBuffer((__gm__ int32_t*)active_tiles);
    AscendC::GlobalTensor<int32_t> rangesGm;
    rangesGm.SetGlobalBuffer((__gm__ int32_t*)active_ranges);
    AscendC::GlobalTensor<float> finalTGm;
    finalTGm.SetGlobalBuffer((__gm__ float*)final_T);
    AscendC::GlobalTensor<int32_t> nContGm;
    nContGm.SetGlobalBuffer((__gm__ int32_t*)n_contrib);
    AscendC::GlobalTensor<float> dRgbGm;
    dRgbGm.SetGlobalBuffer((__gm__ float*)dL_dtile_rgb);
    AscendC::GlobalTensor<float> outGradGm;
    outGradGm.SetGlobalBuffer((__gm__ float*)out_pair_grads);

    constexpr float MIN_ALPHA = 1.0f / 255.0f;
    constexpr float MAX_ALPHA = 0.99f;

    for (uint32_t idx = blockIdx; idx < num_active; idx += blockNum) {
        int32_t tile_id = tilesGm.GetValue(idx);
        int32_t start   = rangesGm.GetValue(idx * 2);
        int32_t end     = rangesGm.GetValue(idx * 2 + 1);
        int32_t count   = end - start;
        if (count <= 0) continue;

        float neg_base_x = -static_cast<float>((tile_id % static_cast<int32_t>(grid_x)) * TILE_W);
        float neg_base_y = -static_cast<float>((tile_id / static_cast<int32_t>(grid_x)) * TILE_H);
        AscendC::Adds(negPxLoc, lxLoc, neg_base_x, TILE_PIX);
        AscendC::Adds(negPyLoc, lyLoc, neg_base_y, TILE_PIX);

        AscendC::DataCopy(TLoc, finalTGm[idx * TILE_PIX], TILE_PIX);
        AscendC::DataCopy(nContILoc, nContGm[idx * TILE_PIX], TILE_PIX);
        AscendC::DataCopy(dRLoc, dRgbGm[(idx * 3 + 0) * TILE_PIX], TILE_PIX);
        AscendC::DataCopy(dGLoc, dRgbGm[(idx * 3 + 1) * TILE_PIX], TILE_PIX);
        AscendC::DataCopy(dBLoc, dRgbGm[(idx * 3 + 2) * TILE_PIX], TILE_PIX);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Cast(nContFLoc, nContILoc, AscendC::RoundMode::CAST_NONE, TILE_PIX);
        AscendC::ReduceMax(redAllLoc, nContFLoc, workLoc, TILE_PIX, false);
        AscendC::PipeBarrier<PIPE_ALL>();
        int32_t max_contrib = static_cast<int32_t>(redAllLoc.GetValue(0));
        if (max_contrib > count) max_contrib = count;

        if (max_contrib < count) {
            AscendC::Duplicate(gradBatch, 0.0f, G_BATCH * G_STRIDE);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (int32_t k0 = max_contrib; k0 < count; k0 += G_BATCH) {
                int32_t curB = (k0 + G_BATCH <= count) ? G_BATCH : (count - k0);
                AscendC::DataCopy(outGradGm[(start + k0) * G_STRIDE], gradBatch, curB * G_STRIDE);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        if (max_contrib <= 0) continue;

        AscendC::Muls(SRLoc, TLoc, bg_r, TILE_PIX);
        AscendC::Muls(SGLoc, TLoc, bg_g, TILE_PIX);
        AscendC::Muls(SBLoc, TLoc, bg_b, TILE_PIX);

        for (int32_t k_hi = max_contrib; k_hi > 0; k_hi -= G_BATCH) {
            int32_t k_lo = (k_hi > G_BATCH) ? (k_hi - G_BATCH) : 0;
            int32_t curB = k_hi - k_lo;

            AscendC::DataCopy(gBatchLoc, paramsGm[(start + k_lo) * G_STRIDE], curB * G_STRIDE);
            AscendC::Duplicate(gradBatch, 0.0f, curB * G_STRIDE);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (int32_t j = curB - 1; j >= 0; --j) {
                int32_t base = j * G_STRIDE;
                int32_t g_local_1based = k_lo + j + 1;
                float mx   = gBatchLoc.GetValue(base + 0);
                float my   = gBatchLoc.GetValue(base + 1);
                float conA = gBatchLoc.GetValue(base + 2);
                float conB = gBatchLoc.GetValue(base + 3);
                float conC = gBatchLoc.GetValue(base + 4);
                float opac = gBatchLoc.GetValue(base + 5);
                float cr   = gBatchLoc.GetValue(base + 6);
                float cg   = gBatchLoc.GetValue(base + 7);
                float cb   = gBatchLoc.GetValue(base + 8);

                AscendC::Adds(dxLoc, negPxLoc, mx, TILE_PIX);
                AscendC::Adds(dyLoc, negPyLoc, my, TILE_PIX);

                AscendC::Mul(tmp1Loc, dxLoc, dxLoc, TILE_PIX);
                AscendC::Muls(powerLoc, tmp1Loc, -0.5f * conA, TILE_PIX);
                AscendC::Mul(tmp2Loc, dyLoc, dyLoc, TILE_PIX);
                AscendC::Axpy(powerLoc, tmp2Loc, -0.5f * conC, TILE_PIX);
                AscendC::Mul(tmp1Loc, dxLoc, dyLoc, TILE_PIX);
                AscendC::Axpy(powerLoc, tmp1Loc, -conB, TILE_PIX);

                AscendC::CompareScalar(mask1, powerLoc, 0.0f, AscendC::CMPMODE::LE, TILE_PIX);
                AscendC::Mins(tmp1Loc, powerLoc, 0.0f, TILE_PIX);
                AscendC::Maxs(tmp1Loc, tmp1Loc, -50.0f, TILE_PIX);
                AscendC::Exp(GLoc, tmp1Loc, TILE_PIX);

                AscendC::Muls(rawAlpLoc, GLoc, opac, TILE_PIX);
                AscendC::Mins(alphaLoc, rawAlpLoc, MAX_ALPHA, TILE_PIX);

                AscendC::Select(alphaLoc, mask1, alphaLoc, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_PIX);
                AscendC::CompareScalar(mask2, alphaLoc, MIN_ALPHA, AscendC::CMPMODE::GE, TILE_PIX);
                AscendC::Select(alphaLoc, mask2, alphaLoc, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_PIX);
                AscendC::CompareScalar(mask3, nContFLoc, static_cast<float>(g_local_1based), AscendC::CMPMODE::GE, TILE_PIX);
                AscendC::Select(alphaLoc, mask3, alphaLoc, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_PIX);

                AscendC::Sub(tmp1Loc, onesLoc, alphaLoc, TILE_PIX);
                AscendC::Div(inv1mALoc, onesLoc, tmp1Loc, TILE_PIX);
                AscendC::Mul(TLoc, TLoc, inv1mALoc, TILE_PIX);
                AscendC::Mul(wLoc, alphaLoc, TLoc, TILE_PIX);

                // Batched ReduceSum into redAllLoc[0, 8, 16] (ZERO scalar syncs!)
                AscendC::Mul(tmp1Loc, wLoc, dRLoc, TILE_PIX);
                AscendC::ReduceSum(redAllLoc[0], tmp1Loc, workLoc, TILE_PIX);
                AscendC::Mul(tmp1Loc, wLoc, dGLoc, TILE_PIX);
                AscendC::ReduceSum(redAllLoc[8], tmp1Loc, workLoc, TILE_PIX);
                AscendC::Mul(tmp1Loc, wLoc, dBLoc, TILE_PIX);
                AscendC::ReduceSum(redAllLoc[16], tmp1Loc, workLoc, TILE_PIX);

                // dL_dalpha
                AscendC::Muls(tmp1Loc, TLoc, cr, TILE_PIX);
                AscendC::Mul(tmp2Loc, SRLoc, inv1mALoc, TILE_PIX);
                AscendC::Sub(tmp1Loc, tmp1Loc, tmp2Loc, TILE_PIX);
                AscendC::Mul(dAlphaLoc, tmp1Loc, dRLoc, TILE_PIX);

                AscendC::Muls(tmp1Loc, TLoc, cg, TILE_PIX);
                AscendC::Mul(tmp2Loc, SGLoc, inv1mALoc, TILE_PIX);
                AscendC::Sub(tmp1Loc, tmp1Loc, tmp2Loc, TILE_PIX);
                AscendC::Mul(tmp1Loc, tmp1Loc, dGLoc, TILE_PIX);
                AscendC::Add(dAlphaLoc, dAlphaLoc, tmp1Loc, TILE_PIX);

                AscendC::Muls(tmp1Loc, TLoc, cb, TILE_PIX);
                AscendC::Mul(tmp2Loc, SBLoc, inv1mALoc, TILE_PIX);
                AscendC::Sub(tmp1Loc, tmp1Loc, tmp2Loc, TILE_PIX);
                AscendC::Mul(tmp1Loc, tmp1Loc, dBLoc, TILE_PIX);
                AscendC::Add(dAlphaLoc, dAlphaLoc, tmp1Loc, TILE_PIX);

                AscendC::Axpy(SRLoc, wLoc, cr, TILE_PIX);
                AscendC::Axpy(SGLoc, wLoc, cg, TILE_PIX);
                AscendC::Axpy(SBLoc, wLoc, cb, TILE_PIX);

                AscendC::CompareScalar(mask1, alphaLoc, 0.0f, AscendC::CMPMODE::GT, TILE_PIX);
                AscendC::Select(dAlphaLoc, mask1, dAlphaLoc, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_PIX);
                AscendC::CompareScalar(mask2, rawAlpLoc, MAX_ALPHA, AscendC::CMPMODE::LT, TILE_PIX);
                AscendC::Select(dAlphaLoc, mask2, dAlphaLoc, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_PIX);

                // Batched ReduceSum into redAllLoc[24..64] (ZERO scalar syncs until all 9 are done!)
                AscendC::Mul(tmp1Loc, GLoc, dAlphaLoc, TILE_PIX);
                AscendC::ReduceSum(redAllLoc[24], tmp1Loc, workLoc, TILE_PIX);

                AscendC::Muls(dGLoc2, tmp1Loc, opac, TILE_PIX);

                AscendC::Muls(tmp1Loc, dxLoc, -conA, TILE_PIX);
                AscendC::Axpy(tmp1Loc, dyLoc, -conB, TILE_PIX);
                AscendC::Mul(tmp1Loc, tmp1Loc, dGLoc2, TILE_PIX);
                AscendC::ReduceSum(redAllLoc[32], tmp1Loc, workLoc, TILE_PIX);

                AscendC::Muls(tmp1Loc, dyLoc, -conC, TILE_PIX);
                AscendC::Axpy(tmp1Loc, dxLoc, -conB, TILE_PIX);
                AscendC::Mul(tmp1Loc, tmp1Loc, dGLoc2, TILE_PIX);
                AscendC::ReduceSum(redAllLoc[40], tmp1Loc, workLoc, TILE_PIX);

                AscendC::Mul(tmp1Loc, dxLoc, dxLoc, TILE_PIX);
                AscendC::Mul(tmp1Loc, tmp1Loc, dGLoc2, TILE_PIX);
                AscendC::ReduceSum(redAllLoc[48], tmp1Loc, workLoc, TILE_PIX);

                AscendC::Mul(tmp1Loc, dxLoc, dyLoc, TILE_PIX);
                AscendC::Mul(tmp1Loc, tmp1Loc, dGLoc2, TILE_PIX);
                AscendC::ReduceSum(redAllLoc[56], tmp1Loc, workLoc, TILE_PIX);

                AscendC::Mul(tmp1Loc, dyLoc, dyLoc, TILE_PIX);
                AscendC::Mul(tmp1Loc, tmp1Loc, dGLoc2, TILE_PIX);
                AscendC::ReduceSum(redAllLoc[64], tmp1Loc, workLoc, TILE_PIX);

                // SINGLE V->S barrier for all 9 scalar gradients!
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                gradBatch.SetValue(base + 0, redAllLoc.GetValue(32));
                gradBatch.SetValue(base + 1, redAllLoc.GetValue(40));
                gradBatch.SetValue(base + 2, -0.5f * redAllLoc.GetValue(48));
                gradBatch.SetValue(base + 3, -1.0f * redAllLoc.GetValue(56));
                gradBatch.SetValue(base + 4, -0.5f * redAllLoc.GetValue(64));
                gradBatch.SetValue(base + 5, redAllLoc.GetValue(24));
                gradBatch.SetValue(base + 6, redAllLoc.GetValue(0));
                gradBatch.SetValue(base + 7, redAllLoc.GetValue(8));
                gradBatch.SetValue(base + 8, redAllLoc.GetValue(16));
            }

            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(outGradGm[(start + k_lo) * G_STRIDE], gradBatch, curB * G_STRIDE);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

void gs3d_rasterize_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* sorted_params, uint8_t* active_tiles, uint8_t* active_ranges,
    uint8_t* out_tile_rgb, uint8_t* out_final_T, uint8_t* out_n_contrib,
    uint32_t num_active, uint32_t grid_x,
    float bg_r, float bg_g, float bg_b)
{
    gs3d_rasterize_fwd_kernel<<<blockDim, nullptr, stream>>>(
        sorted_params, active_tiles, active_ranges,
        out_tile_rgb, out_final_T, out_n_contrib,
        num_active, grid_x, bg_r, bg_g, bg_b);
}

void gs3d_rasterize_bwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* sorted_params, uint8_t* active_tiles, uint8_t* active_ranges,
    uint8_t* final_T, uint8_t* n_contrib, uint8_t* dL_dtile_rgb,
    uint8_t* out_pair_grads,
    uint32_t num_active, uint32_t grid_x,
    float bg_r, float bg_g, float bg_b)
{
    gs3d_rasterize_bwd_kernel<<<blockDim, nullptr, stream>>>(
        sorted_params, active_tiles, active_ranges,
        final_T, n_contrib, dL_dtile_rgb, out_pair_grads,
        num_active, grid_x, bg_r, bg_g, bg_b);
}

extern "C" __global__ __aicore__ void gs3d_bin_expand_kernel(
    GM_ADDR valid_idx_sorted,
    GM_ADDR rects,
    GM_ADDR offsets,
    GM_ADDR out_keys_f32,
    GM_ADDR out_tile_ids,
    GM_ADDR out_g_ids,
    uint32_t N,
    uint32_t grid_x)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    uint32_t chunk = (N + blockNum - 1) / blockNum;
    uint32_t i_start = blockIdx * chunk;
    uint32_t i_end = i_start + chunk;
    if (i_start >= N) return;
    if (i_end > N) i_end = N;

    constexpr int32_t BUF_CAP = 512;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 16 * 1024);
    uint32_t off = 0;
    auto keysUb = UbAlloc<float>(ubBuf, BUF_CAP, off);
    auto tidsUb = UbAlloc<int32_t>(ubBuf, BUF_CAP, off);
    auto gidsUb = UbAlloc<int32_t>(ubBuf, BUF_CAP, off);

    AscendC::GlobalTensor<int32_t> vidxGm;
    vidxGm.SetGlobalBuffer((__gm__ int32_t*)valid_idx_sorted);
    AscendC::GlobalTensor<int32_t> rectsGm;
    rectsGm.SetGlobalBuffer((__gm__ int32_t*)rects);
    AscendC::GlobalTensor<int32_t> offGm;
    offGm.SetGlobalBuffer((__gm__ int32_t*)offsets);
    AscendC::GlobalTensor<float> keysGm;
    keysGm.SetGlobalBuffer((__gm__ float*)out_keys_f32);
    AscendC::GlobalTensor<int32_t> tidsGm;
    tidsGm.SetGlobalBuffer((__gm__ int32_t*)out_tile_ids);
    AscendC::GlobalTensor<int32_t> gidsGm;
    gidsGm.SetGlobalBuffer((__gm__ int32_t*)out_g_ids);

    float inv_N = 0.998f / static_cast<float>(static_cast<int32_t>(N) + 1);
    int32_t flushPos = offGm.GetValue(i_start);
    int32_t bufCnt = 0;

    for (uint32_t i = i_start; i < i_end; ++i) {
        int32_t g  = vidxGm.GetValue(i);
        int32_t x0 = rectsGm.GetValue(i * 4 + 0);
        int32_t x1 = rectsGm.GetValue(i * 4 + 1);
        int32_t y0 = rectsGm.GetValue(i * 4 + 2);
        int32_t y1 = rectsGm.GetValue(i * 4 + 3);
        float rank_frac = static_cast<float>(static_cast<int32_t>(i)) * inv_N;

        for (int32_t ty = y0; ty < y1; ++ty) {
            int32_t row_base = ty * static_cast<int32_t>(grid_x);
            for (int32_t tx = x0; tx < x1; ++tx) {
                int32_t tid = row_base + tx;
                keysUb.SetValue(bufCnt, static_cast<float>(tid) + rank_frac);
                tidsUb.SetValue(bufCnt, tid);
                gidsUb.SetValue(bufCnt, g);
                ++bufCnt;
                if (bufCnt == BUF_CAP) {
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(bufCnt * 4), 0, 0, 0};
                    AscendC::DataCopyPad(keysGm[flushPos], keysUb, cp);
                    AscendC::DataCopyPad(tidsGm[flushPos], tidsUb, cp);
                    AscendC::DataCopyPad(gidsGm[flushPos], gidsUb, cp);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    flushPos += bufCnt;
                    bufCnt = 0;
                }
            }
        }
    }
    if (bufCnt > 0) {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(bufCnt * 4), 0, 0, 0};
        AscendC::DataCopyPad(keysGm[flushPos], keysUb, cp);
        AscendC::DataCopyPad(tidsGm[flushPos], tidsUb, cp);
        AscendC::DataCopyPad(gidsGm[flushPos], gidsUb, cp);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

void gs3d_bin_expand_do(
    uint32_t blockDim, void* stream,
    uint8_t* valid_idx_sorted, uint8_t* rects, uint8_t* offsets,
    uint8_t* out_keys_f32, uint8_t* out_tile_ids, uint8_t* out_g_ids,
    uint32_t N, uint32_t grid_x)
{
    gs3d_bin_expand_kernel<<<blockDim, nullptr, stream>>>(
        valid_idx_sorted, rects, offsets,
        out_keys_f32, out_tile_ids, out_g_ids, N, grid_x);
}
