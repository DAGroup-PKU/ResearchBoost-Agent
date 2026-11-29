#include "kernel_operator.h"

constexpr int32_t TILE_W    = 16;
constexpr int32_t TILE_H    = 16;
constexpr int32_t TILE_PIX  = 256;
constexpr int32_t G_STRIDE  = 16;
constexpr int32_t G_BATCH   = 64;
constexpr int32_t K_VEC      = 4;
constexpr int32_t KV_PIX     = K_VEC * TILE_PIX;      // 1024 (bwd)
constexpr int32_t K_VEC_FWD  = 8;
constexpr int32_t KV_PIX_FWD = K_VEC_FWD * TILE_PIX;  // 2048 (fwd)

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAllocDir(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

__aicore__ inline float Sum4Dir(AscendC::LocalTensor<float>& buf, int32_t p)
{
    return (buf.GetValue(p) + buf.GetValue(p + 1)) + (buf.GetValue(p + 2) + buf.GetValue(p + 3));
}

// ============================================================================
// Round 17 Forward Rasterization Kernel:
//   - K_VEC_FWD=4 Multi-Gaussian Vector Batching (1024-elem ops: 4x fewer issues!)
//   - 2D strided DataCopyPad + Double-buffered MTE2 prefetch + LTF scheduling
// ============================================================================
extern "C" __global__ __aicore__ void gs3d_rasterize_fwd_direct_kernel(
    GM_ADDR sorted_params,
    GM_ADDR sorted_tiles,
    GM_ADDR ranges,
    GM_ADDR bg_gm,
    GM_ADDR out_img,
    GM_ADDR out_final_T,
    GM_ADDR out_n_contrib,
    uint32_t num_tiles,
    uint32_t grid_x,
    int32_t H,
    int32_t W)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 96 * 1024);

    uint32_t off = 0;
    // Tile-level vectors (14 * 1KB = 14KB)
    auto lxLoc      = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto lyLoc      = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto negPxLoc   = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto negPyLoc   = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto onesLoc    = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto TLoc       = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto outRLoc    = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto outGLoc    = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto outBLoc    = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto wLoc       = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto tmp1Loc    = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto workLoc    = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto nContLoc   = UbAllocDir<int32_t>(ubBuf, TILE_PIX, off);
    auto nContFLoc  = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto redOutLoc  = UbAllocDir<float>(ubBuf, 8, off);

    // K_VEC_FWD=4 batched vectors (6 * 4KB = 24KB)
    auto dxK        = UbAllocDir<float>(ubBuf, KV_PIX_FWD, off);
    auto dyK        = UbAllocDir<float>(ubBuf, KV_PIX_FWD, off);
    auto powerK     = UbAllocDir<float>(ubBuf, KV_PIX_FWD, off);
    auto tmp1K      = UbAllocDir<float>(ubBuf, KV_PIX_FWD, off);
    auto tmp2K      = UbAllocDir<float>(ubBuf, KV_PIX_FWD, off);
    auto alphaK     = UbAllocDir<float>(ubBuf, KV_PIX_FWD, off);

    // Batch & mask buffers (~8.5KB; total ~46.5KB <= 64KB)
    auto gBatch0    = UbAllocDir<float>(ubBuf, G_BATCH * G_STRIDE, off);
    auto gBatch1    = UbAllocDir<float>(ubBuf, G_BATCH * G_STRIDE, off);
    auto mask1K     = UbAllocDir<uint8_t>(ubBuf, KV_PIX_FWD / 8, off);
    auto mask2K     = UbAllocDir<uint8_t>(ubBuf, KV_PIX_FWD / 8, off);
    auto mask1      = UbAllocDir<uint8_t>(ubBuf, 64, off);
    auto mask3      = UbAllocDir<uint8_t>(ubBuf, 64, off);

    for (int32_t i = 0; i < TILE_PIX; ++i) {
        lxLoc.SetValue(i, -static_cast<float>(i & 15));
        lyLoc.SetValue(i, -static_cast<float>(i >> 4));
    }
    AscendC::Duplicate(onesLoc, 1.0f, TILE_PIX);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<float> paramsGm, bgGm, outImgGm, outTGm;
    AscendC::GlobalTensor<int32_t> stilesGm, rangesGm, outNGm;
    paramsGm.SetGlobalBuffer((__gm__ float*)sorted_params);
    stilesGm.SetGlobalBuffer((__gm__ int32_t*)sorted_tiles);
    rangesGm.SetGlobalBuffer((__gm__ int32_t*)ranges);
    bgGm.SetGlobalBuffer((__gm__ float*)bg_gm);
    outImgGm.SetGlobalBuffer((__gm__ float*)out_img);
    outTGm.SetGlobalBuffer((__gm__ float*)out_final_T);
    outNGm.SetGlobalBuffer((__gm__ int32_t*)out_n_contrib);

    float bg_r = bgGm.GetValue(0);
    float bg_g = bgGm.GetValue(1);
    float bg_b = bgGm.GetValue(2);

    constexpr float MIN_ALPHA = 1.0f / 255.0f;
    constexpr float MAX_ALPHA = 0.99f;
    constexpr float MIN_T     = 1e-4f;
    int32_t plane_stride = H * W;

    for (uint32_t round = 0; round * blockNum < num_tiles; ++round) {
        uint32_t lane = (round & 1u) ? (blockNum - 1u - blockIdx) : blockIdx;
        uint32_t idx = round * blockNum + lane;
        if (idx >= num_tiles) break;
        int32_t tile_id = stilesGm.GetValue(idx);
        int32_t start   = rangesGm.GetValue(tile_id * 2 + 0);
        int32_t end     = rangesGm.GetValue(tile_id * 2 + 1);
        int32_t count   = end - start;

        int32_t tx = tile_id % static_cast<int32_t>(grid_x);
        int32_t ty = tile_id / static_cast<int32_t>(grid_x);
        int32_t px0 = tx * TILE_W;
        int32_t py0 = ty * TILE_H;
        int32_t tw = (px0 + TILE_W <= W) ? TILE_W : (W - px0);
        int32_t th = (py0 + TILE_H <= H) ? TILE_H : (H - py0);
        if (tw <= 0 || th <= 0) continue;

        if (count <= 0) {
            AscendC::Duplicate(outRLoc, bg_r, TILE_PIX);
            AscendC::Duplicate(outGLoc, bg_g, TILE_PIX);
            AscendC::Duplicate(outBLoc, bg_b, TILE_PIX);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            if (tw == TILE_W) {
                AscendC::DataCopyExtParams cp2d{
                    static_cast<uint16_t>(th), static_cast<uint32_t>(TILE_W * 4),
                    0u, static_cast<uint32_t>((W - TILE_W) * 4), 0u};
                int32_t pix_off = py0 * W + px0;
                AscendC::DataCopyPad(outImgGm[0 * plane_stride + pix_off], outRLoc, cp2d);
                AscendC::DataCopyPad(outImgGm[1 * plane_stride + pix_off], outGLoc, cp2d);
                AscendC::DataCopyPad(outImgGm[2 * plane_stride + pix_off], outBLoc, cp2d);
            } else {
                AscendC::DataCopyExtParams rowCp{1, static_cast<uint32_t>(tw * 4), 0, 0, 0};
                for (int32_t r = 0; r < th; ++r) {
                    int32_t pix_off = (py0 + r) * W + px0;
                    AscendC::DataCopyPad(outImgGm[0 * plane_stride + pix_off], outRLoc[r * TILE_W], rowCp);
                    AscendC::DataCopyPad(outImgGm[1 * plane_stride + pix_off], outGLoc[r * TILE_W], rowCp);
                    AscendC::DataCopyPad(outImgGm[2 * plane_stride + pix_off], outBLoc[r * TILE_W], rowCp);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            continue;
        }

        AscendC::Adds(negPxLoc, lxLoc, -static_cast<float>(px0), TILE_PIX);
        AscendC::Adds(negPyLoc, lyLoc, -static_cast<float>(py0), TILE_PIX);
        AscendC::Duplicate(TLoc, 1.0f, TILE_PIX);
        AscendC::Duplicate(outRLoc, 0.0f, TILE_PIX);
        AscendC::Duplicate(outGLoc, 0.0f, TILE_PIX);
        AscendC::Duplicate(outBLoc, 0.0f, TILE_PIX);
        AscendC::Duplicate(nContFLoc, 0.0f, TILE_PIX);

        int32_t curB0 = (G_BATCH <= count) ? G_BATCH : count;
        AscendC::DataCopy(gBatch0, paramsGm[start * G_STRIDE], curB0 * G_STRIDE);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);

        int32_t bufSel = 0;
        bool done_tile = false;
        for (int32_t k0 = 0; k0 < count && !done_tile; k0 += G_BATCH) {
            int32_t curB = (k0 + G_BATCH <= count) ? G_BATCH : (count - k0);
            int32_t next_k0 = k0 + G_BATCH;
            bool has_next = (next_k0 < count);
            if (has_next) {
                int32_t nextB = (next_k0 + G_BATCH <= count) ? G_BATCH : (count - next_k0);
                auto& nextBuf = (bufSel == 0) ? gBatch1 : gBatch0;
                AscendC::DataCopy(nextBuf, paramsGm[(start + next_k0) * G_STRIDE], nextB * G_STRIDE);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(1 - bufSel);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(bufSel);
            auto& gBatch = (bufSel == 0) ? gBatch0 : gBatch1;

            for (int32_t j0 = 0; j0 < curB; j0 += K_VEC_FWD) {
                int32_t klen = (j0 + K_VEC_FWD <= curB) ? K_VEC_FWD : (curB - j0);
                int32_t vlen = klen * TILE_PIX;

                float conA_a[K_VEC_FWD], conB_a[K_VEC_FWD], conC_a[K_VEC_FWD];
                float opac_a[K_VEC_FWD], cr_a[K_VEC_FWD], cg_a[K_VEC_FWD], cb_a[K_VEC_FWD];

                for (int32_t k = 0; k < klen; ++k) {
                    int32_t base = (j0 + k) * G_STRIDE;
                    float mx = gBatch.GetValue(base + 0);
                    float my = gBatch.GetValue(base + 1);
                    conA_a[k] = gBatch.GetValue(base + 2);
                    conB_a[k] = gBatch.GetValue(base + 3);
                    conC_a[k] = gBatch.GetValue(base + 4);
                    opac_a[k] = gBatch.GetValue(base + 5);
                    cr_a[k]   = gBatch.GetValue(base + 6);
                    cg_a[k]   = gBatch.GetValue(base + 7);
                    cb_a[k]   = gBatch.GetValue(base + 8);
                    AscendC::Adds(dxK[k * TILE_PIX], negPxLoc, mx, TILE_PIX);
                    AscendC::Adds(dyK[k * TILE_PIX], negPyLoc, my, TILE_PIX);
                }

                // Batched vlen-wide conic evaluation
                AscendC::Mul(tmp1K, dxK, dxK, vlen);
                AscendC::Mul(tmp2K, dyK, dyK, vlen);
                for (int32_t k = 0; k < klen; ++k) {
                    int32_t ko = k * TILE_PIX;
                    AscendC::Muls(powerK[ko], tmp1K[ko], -0.5f * conA_a[k], TILE_PIX);
                }
                for (int32_t k = 0; k < klen; ++k) {
                    int32_t ko = k * TILE_PIX;
                    AscendC::Axpy(powerK[ko], tmp2K[ko], -0.5f * conC_a[k], TILE_PIX);
                }
                AscendC::Mul(tmp1K, dxK, dyK, vlen);
                for (int32_t k = 0; k < klen; ++k) {
                    int32_t ko = k * TILE_PIX;
                    AscendC::Axpy(powerK[ko], tmp1K[ko], -conB_a[k], TILE_PIX);
                }

                // Batched vlen-wide Exp & alpha thresholding
                AscendC::CompareScalar(mask1K, powerK, 0.0f, AscendC::CMPMODE::LE, vlen);
                AscendC::Mins(tmp1K, powerK, 0.0f, vlen);
                AscendC::Maxs(tmp1K, tmp1K, -50.0f, vlen);
                AscendC::Exp(tmp2K, tmp1K, vlen);

                for (int32_t k = 0; k < klen; ++k) {
                    int32_t ko = k * TILE_PIX;
                    AscendC::Muls(alphaK[ko], tmp2K[ko], opac_a[k], TILE_PIX);
                }
                AscendC::Mins(alphaK, alphaK, MAX_ALPHA, vlen);
                AscendC::Select(alphaK, mask1K, alphaK, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
                AscendC::CompareScalar(mask2K, alphaK, MIN_ALPHA, AscendC::CMPMODE::GE, vlen);
                AscendC::Select(alphaK, mask2K, alphaK, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);

                // Minimal sequential alpha-blending for klen Gaussians
                for (int32_t k = 0; k < klen; ++k) {
                    int32_t ko = k * TILE_PIX;
                    AscendC::CompareScalar(mask3, TLoc, MIN_T, AscendC::CMPMODE::GE, TILE_PIX);
                    AscendC::Select(alphaK[ko], mask3, alphaK[ko], 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_PIX);

                    AscendC::Mul(wLoc, alphaK[ko], TLoc, TILE_PIX);
                    AscendC::Axpy(outRLoc, wLoc, cr_a[k], TILE_PIX);
                    AscendC::Axpy(outGLoc, wLoc, cg_a[k], TILE_PIX);
                    AscendC::Axpy(outBLoc, wLoc, cb_a[k], TILE_PIX);

                    AscendC::CompareScalar(mask1, wLoc, 0.0f, AscendC::CMPMODE::LE, TILE_PIX);
                    AscendC::Select(nContFLoc, mask1, nContFLoc, static_cast<float>(k0 + j0 + k + 1), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_PIX);

                    AscendC::Sub(tmp1Loc, onesLoc, alphaK[ko], TILE_PIX);
                    AscendC::Mul(TLoc, TLoc, tmp1Loc, TILE_PIX);
                }
            }

            AscendC::ReduceMax(redOutLoc, TLoc, workLoc, TILE_PIX, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            if (redOutLoc.GetValue(0) < MIN_T) {
                done_tile = true;
                if (has_next) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(1 - bufSel);
                }
            }
            bufSel = 1 - bufSel;
        }

        AscendC::Axpy(outRLoc, TLoc, bg_r, TILE_PIX);
        AscendC::Axpy(outGLoc, TLoc, bg_g, TILE_PIX);
        AscendC::Axpy(outBLoc, TLoc, bg_b, TILE_PIX);
        AscendC::Cast(nContLoc, nContFLoc, AscendC::RoundMode::CAST_RINT, TILE_PIX);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);

        AscendC::DataCopy(outTGm[tile_id * TILE_PIX], TLoc, TILE_PIX);
        AscendC::DataCopy(outNGm[tile_id * TILE_PIX], nContLoc, TILE_PIX);

        if (tw == TILE_W) {
            AscendC::DataCopyExtParams cp2d{
                static_cast<uint16_t>(th), static_cast<uint32_t>(TILE_W * 4),
                0u, static_cast<uint32_t>((W - TILE_W) * 4), 0u};
            int32_t pix_off = py0 * W + px0;
            AscendC::DataCopyPad(outImgGm[0 * plane_stride + pix_off], outRLoc, cp2d);
            AscendC::DataCopyPad(outImgGm[1 * plane_stride + pix_off], outGLoc, cp2d);
            AscendC::DataCopyPad(outImgGm[2 * plane_stride + pix_off], outBLoc, cp2d);
        } else {
            AscendC::DataCopyExtParams rowCp{1, static_cast<uint32_t>(tw * 4), 0, 0, 0};
            for (int32_t r = 0; r < th; ++r) {
                int32_t pix_off = (py0 + r) * W + px0;
                AscendC::DataCopyPad(outImgGm[0 * plane_stride + pix_off], outRLoc[r * TILE_W], rowCp);
                AscendC::DataCopyPad(outImgGm[1 * plane_stride + pix_off], outGLoc[r * TILE_W], rowCp);
                AscendC::DataCopyPad(outImgGm[2 * plane_stride + pix_off], outBLoc[r * TILE_W], rowCp);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
}

// ============================================================================
// Round 17 Backward Rasterization Kernel:
//   - K_VEC_FWD=4 Multi-Gaussian Vector Batching (1024-elem ops!)
//   - ZERO manual 256->128->64 fold ops! Uses 9 direct WholeReduceSum(64, klen*4)
//     reducing 1024->16 floats per gradient in ONE hardware op (eliminates 72 ops/block!)
//   - Pre-tiled dRK/dGK/dBK for vlen-wide color grad Muls!
//   - Reciprocal + 1 Newton-Raphson step with Sub(twosK, ...) (saves 1 op!)
//   - Exact algebraic g_mx/g_my + Double-buffered MTE3 gradBatch0/gradBatch1
// ============================================================================
extern "C" __global__ __aicore__ void gs3d_rasterize_bwd_direct_kernel(
    GM_ADDR sorted_params,
    GM_ADDR sorted_tiles,
    GM_ADDR ranges,
    GM_ADDR final_T,
    GM_ADDR n_contrib,
    GM_ADDR grad_img,
    GM_ADDR bg_gm,
    GM_ADDR out_grad_g,
    uint32_t num_tiles,
    uint32_t grid_x,
    int32_t H,
    int32_t W)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 144 * 1024);

    uint32_t off = 0;
    // Tile-level vectors (14 * 1KB = 14KB)
    auto lxLoc      = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto lyLoc      = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto negPxLoc   = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto negPyLoc   = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto TLoc       = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto accumDot   = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto dRLoc      = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto dGLoc      = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto dBLoc      = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto nContFLoc  = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto nContILoc  = UbAllocDir<int32_t>(ubBuf, TILE_PIX, off);
    auto tmp1Loc    = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto tmp2Loc    = UbAllocDir<float>(ubBuf, TILE_PIX, off);
    auto workLoc    = UbAllocDir<float>(ubBuf, TILE_PIX, off);

    // K_VEC=4 batched vectors (18 * 4KB = 72KB)
    auto onesK      = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto twosK      = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto dRK        = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto dGK        = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto dBK        = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto dxK        = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto dyK        = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto dx2K       = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto dy2K       = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto dxdyK      = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto powerK     = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto GK         = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto rawAlpK    = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto alphaK     = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto inv1mAK    = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto wK         = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto tmp1K      = UbAllocDir<float>(ubBuf, KV_PIX, off);
    auto tmp2K      = UbAllocDir<float>(ubBuf, KV_PIX, off);

    // Reduction & batch buffers (~26KB; total ~112KB <= 144KB!)
    // red4Batch layout: [blkIdx (0..15)][slot (0..8)][16 floats = 4 Gaussians * 4 partial sums]
    // Each [blkIdx][slot] offset is multiple of 16 floats (64B = 2*32B aligned)!
    auto red4Batch  = UbAllocDir<float>(ubBuf, (G_BATCH / K_VEC) * 9 * 16, off);
    auto gBatch0    = UbAllocDir<float>(ubBuf, G_BATCH * G_STRIDE, off);
    auto gBatch1    = UbAllocDir<float>(ubBuf, G_BATCH * G_STRIDE, off);
    auto gradBatch0 = UbAllocDir<float>(ubBuf, G_BATCH * G_STRIDE, off);
    auto gradBatch1 = UbAllocDir<float>(ubBuf, G_BATCH * G_STRIDE, off);
    auto gIdBuf     = UbAllocDir<int32_t>(ubBuf, G_BATCH, off);
    auto mask1K     = UbAllocDir<uint8_t>(ubBuf, KV_PIX / 8, off);
    auto mask2K     = UbAllocDir<uint8_t>(ubBuf, KV_PIX / 8, off);
    auto mask3      = UbAllocDir<uint8_t>(ubBuf, 64, off);

    for (int32_t i = 0; i < TILE_PIX; ++i) {
        lxLoc.SetValue(i, -static_cast<float>(i & 15));
        lyLoc.SetValue(i, -static_cast<float>(i >> 4));
    }
    AscendC::Duplicate(onesK, 1.0f, KV_PIX);
    AscendC::Duplicate(twosK, 2.0f, KV_PIX);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<float> paramsGm, finalTGm, gradImgGm, bgGm, outGradGGm;
    AscendC::GlobalTensor<int32_t> stilesGm, rangesGm, nContGm;
    paramsGm.SetGlobalBuffer((__gm__ float*)sorted_params);
    stilesGm.SetGlobalBuffer((__gm__ int32_t*)sorted_tiles);
    rangesGm.SetGlobalBuffer((__gm__ int32_t*)ranges);
    finalTGm.SetGlobalBuffer((__gm__ float*)final_T);
    nContGm.SetGlobalBuffer((__gm__ int32_t*)n_contrib);
    gradImgGm.SetGlobalBuffer((__gm__ float*)grad_img);
    bgGm.SetGlobalBuffer((__gm__ float*)bg_gm);
    outGradGGm.SetGlobalBuffer((__gm__ float*)out_grad_g);

    float bg_r = bgGm.GetValue(0);
    float bg_g = bgGm.GetValue(1);
    float bg_b = bgGm.GetValue(2);

    constexpr float MIN_ALPHA = 1.0f / 255.0f;
    constexpr float MAX_ALPHA = 0.99f;
    int32_t plane_stride = H * W;

    for (uint32_t round = 0; round * blockNum < num_tiles; ++round) {
        uint32_t lane = (round & 1u) ? (blockNum - 1u - blockIdx) : blockIdx;
        uint32_t idx = round * blockNum + lane;
        if (idx >= num_tiles) break;
        int32_t tile_id = stilesGm.GetValue(idx);
        int32_t start   = rangesGm.GetValue(tile_id * 2 + 0);
        int32_t end     = rangesGm.GetValue(tile_id * 2 + 1);
        int32_t count   = end - start;
        if (count <= 0) break;

        int32_t tx = tile_id % static_cast<int32_t>(grid_x);
        int32_t ty = tile_id / static_cast<int32_t>(grid_x);
        int32_t px0 = tx * TILE_W;
        int32_t py0 = ty * TILE_H;
        int32_t tw = (px0 + TILE_W <= W) ? TILE_W : (W - px0);
        int32_t th = (py0 + TILE_H <= H) ? TILE_H : (H - py0);
        if (tw <= 0 || th <= 0) continue;

        AscendC::Adds(negPxLoc, lxLoc, -static_cast<float>(px0), TILE_PIX);
        AscendC::Adds(negPyLoc, lyLoc, -static_cast<float>(py0), TILE_PIX);

        if (tw < TILE_W || th < TILE_H) {
            AscendC::Duplicate(dRLoc, 0.0f, TILE_PIX);
            AscendC::Duplicate(dGLoc, 0.0f, TILE_PIX);
            AscendC::Duplicate(dBLoc, 0.0f, TILE_PIX);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        }

        AscendC::DataCopy(TLoc, finalTGm[tile_id * TILE_PIX], TILE_PIX);
        AscendC::DataCopy(nContILoc, nContGm[tile_id * TILE_PIX], TILE_PIX);
        AscendC::DataCopyPadExtParams<float> padCp{false, 0, 0, 0.0f};
        if (tw == TILE_W) {
            AscendC::DataCopyExtParams cp2d{
                static_cast<uint16_t>(th), static_cast<uint32_t>(TILE_W * 4),
                static_cast<uint32_t>((W - TILE_W) * 4), 0u, 0u};
            int32_t pix_off = py0 * W + px0;
            AscendC::DataCopyPad(dRLoc, gradImgGm[0 * plane_stride + pix_off], cp2d, padCp);
            AscendC::DataCopyPad(dGLoc, gradImgGm[1 * plane_stride + pix_off], cp2d, padCp);
            AscendC::DataCopyPad(dBLoc, gradImgGm[2 * plane_stride + pix_off], cp2d, padCp);
        } else {
            uint8_t rpad = static_cast<uint8_t>((8 - (tw & 7)) & 7);
            AscendC::DataCopyPadExtParams<float> edgePadCp{rpad > 0, 0, rpad, 0.0f};
            AscendC::DataCopyExtParams rowCp{1, static_cast<uint32_t>(tw * 4), 0, 0, 0};
            for (int32_t r = 0; r < th; ++r) {
                int32_t pix_off = (py0 + r) * W + px0;
                AscendC::DataCopyPad(dRLoc[r * TILE_W], gradImgGm[0 * plane_stride + pix_off], rowCp, edgePadCp);
                AscendC::DataCopyPad(dGLoc[r * TILE_W], gradImgGm[1 * plane_stride + pix_off], rowCp, edgePadCp);
                AscendC::DataCopyPad(dBLoc[r * TILE_W], gradImgGm[2 * plane_stride + pix_off], rowCp, edgePadCp);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

        AscendC::Cast(nContFLoc, nContILoc, AscendC::RoundMode::CAST_NONE, TILE_PIX);
        AscendC::ReduceMax(red4Batch[0], nContFLoc, workLoc, TILE_PIX, false);
        AscendC::ReduceMin(red4Batch[8], nContFLoc, workLoc, TILE_PIX, false);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        int32_t max_contrib = static_cast<int32_t>(red4Batch.GetValue(0));
        int32_t min_contrib = static_cast<int32_t>(red4Batch.GetValue(8));
        if (max_contrib > count) max_contrib = count;
        if (max_contrib <= 0) continue;

        // Replicate dR/dG/dB across K_VEC lanes ONCE per tile (enables vlen=1024 color grad Muls!)
        for (int32_t k = 0; k < K_VEC; ++k) {
            AscendC::DataCopy(dRK[k * TILE_PIX], dRLoc, TILE_PIX);
            AscendC::DataCopy(dGK[k * TILE_PIX], dGLoc, TILE_PIX);
            AscendC::DataCopy(dBK[k * TILE_PIX], dBLoc, TILE_PIX);
        }

        // accumDot = T_final * (bg_r * dR + bg_g * dG + bg_b * dB)
        AscendC::Muls(accumDot, dRLoc, bg_r, TILE_PIX);
        AscendC::Axpy(accumDot, dGLoc, bg_g, TILE_PIX);
        AscendC::Axpy(accumDot, dBLoc, bg_b, TILE_PIX);
        AscendC::Mul(accumDot, accumDot, TLoc, TILE_PIX);

        // Prefetch first backward batch into gBatch0
        int32_t k_lo0 = (max_contrib > G_BATCH) ? (max_contrib - G_BATCH) : 0;
        int32_t curB0 = max_contrib - k_lo0;
        AscendC::DataCopy(gBatch0, paramsGm[(start + k_lo0) * G_STRIDE], curB0 * G_STRIDE);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);

        int32_t bufSel = 0;
        int32_t gradSel = 0;
        bool mte3Busy[2] = {false, false};

        for (int32_t k_hi = max_contrib; k_hi > 0; k_hi -= G_BATCH) {
            int32_t k_lo = (k_hi > G_BATCH) ? (k_hi - G_BATCH) : 0;
            int32_t curB = k_hi - k_lo;

            if (k_lo > 0) {
                int32_t next_lo = (k_lo > G_BATCH) ? (k_lo - G_BATCH) : 0;
                int32_t nextB = k_lo - next_lo;
                auto& nextBuf = (bufSel == 0) ? gBatch1 : gBatch0;
                AscendC::DataCopy(nextBuf, paramsGm[(start + next_lo) * G_STRIDE], nextB * G_STRIDE);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(1 - bufSel);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(bufSel);
            auto& gBatch = (bufSel == 0) ? gBatch0 : gBatch1;
            auto gBatchI32 = gBatch.ReinterpretCast<int32_t>();

            int32_t blkIdx = 0;
            for (int32_t j_hi = curB - 1; j_hi >= 0; j_hi -= K_VEC, ++blkIdx) {
                int32_t klen = (j_hi + 1 >= K_VEC) ? K_VEC : (j_hi + 1);
                int32_t vlen = klen * TILE_PIX;
                int32_t rep4 = klen * 4;
                int32_t rb0  = blkIdx * 9 * 16;

                float conA_a[K_VEC], conB_a[K_VEC], conC_a[K_VEC];
                float opac_a[K_VEC], cr_a[K_VEC], cg_a[K_VEC], cb_a[K_VEC];

                for (int32_t k = 0; k < klen; ++k) {
                    int32_t base = (j_hi - k) * G_STRIDE;
                    float mx = gBatch.GetValue(base + 0);
                    float my = gBatch.GetValue(base + 1);
                    conA_a[k] = gBatch.GetValue(base + 2);
                    conB_a[k] = gBatch.GetValue(base + 3);
                    conC_a[k] = gBatch.GetValue(base + 4);
                    opac_a[k] = gBatch.GetValue(base + 5);
                    cr_a[k]   = gBatch.GetValue(base + 6);
                    cg_a[k]   = gBatch.GetValue(base + 7);
                    cb_a[k]   = gBatch.GetValue(base + 8);
                    AscendC::Adds(dxK[k * TILE_PIX], negPxLoc, mx, TILE_PIX);
                    AscendC::Adds(dyK[k * TILE_PIX], negPyLoc, my, TILE_PIX);
                }

                AscendC::Mul(dx2K, dxK, dxK, vlen);
                AscendC::Mul(dy2K, dyK, dyK, vlen);
                AscendC::Mul(dxdyK, dxK, dyK, vlen);

                for (int32_t k = 0; k < klen; ++k) {
                    int32_t ko = k * TILE_PIX;
                    AscendC::Muls(powerK[ko], dx2K[ko], -0.5f * conA_a[k], TILE_PIX);
                }
                for (int32_t k = 0; k < klen; ++k) {
                    int32_t ko = k * TILE_PIX;
                    AscendC::Axpy(powerK[ko], dy2K[ko], -0.5f * conC_a[k], TILE_PIX);
                }
                for (int32_t k = 0; k < klen; ++k) {
                    int32_t ko = k * TILE_PIX;
                    AscendC::Axpy(powerK[ko], dxdyK[ko], -conB_a[k], TILE_PIX);
                }

                AscendC::CompareScalar(mask1K, powerK, 0.0f, AscendC::CMPMODE::LE, vlen);
                AscendC::Mins(tmp1K, powerK, 0.0f, vlen);
                AscendC::Maxs(tmp1K, tmp1K, -50.0f, vlen);
                AscendC::Exp(GK, tmp1K, vlen);

                for (int32_t k = 0; k < klen; ++k) {
                    int32_t ko = k * TILE_PIX;
                    AscendC::Muls(rawAlpK[ko], GK[ko], opac_a[k], TILE_PIX);
                }

                AscendC::Mins(alphaK, rawAlpK, MAX_ALPHA, vlen);
                AscendC::Select(alphaK, mask1K, alphaK, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
                AscendC::CompareScalar(mask2K, alphaK, MIN_ALPHA, AscendC::CMPMODE::GE, vlen);
                AscendC::Select(alphaK, mask2K, alphaK, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);

                if (k_lo + j_hi + 1 > min_contrib) {
                    for (int32_t k = 0; k < klen; ++k) {
                        int32_t g_local_1based = k_lo + (j_hi - k) + 1;
                        if (g_local_1based > min_contrib) {
                            AscendC::CompareScalar(mask3, nContFLoc, static_cast<float>(g_local_1based), AscendC::CMPMODE::GE, TILE_PIX);
                            AscendC::Select(alphaK[k * TILE_PIX], mask3, alphaK[k * TILE_PIX], 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_PIX);
                        }
                    }
                }

                // 1/(1-alpha) via Reciprocal + 1 Newton-Raphson step (Sub twosK saves 1 op!)
                AscendC::Sub(tmp1K, onesK, alphaK, vlen);
                AscendC::Reciprocal(inv1mAK, tmp1K, vlen);
                AscendC::Mul(tmp2K, tmp1K, inv1mAK, vlen);
                AscendC::Sub(tmp2K, twosK, tmp2K, vlen);
                AscendC::Mul(inv1mAK, inv1mAK, tmp2K, vlen);

                // Precompute cDot = dR*cr + dG*cg + dB*cb into tmp1K (interleaved, zero RAW stalls!)
                for (int32_t k = 0; k < klen; ++k) {
                    int32_t ko = k * TILE_PIX;
                    AscendC::Muls(tmp1K[ko], dRLoc, cr_a[k], TILE_PIX);
                }
                for (int32_t k = 0; k < klen; ++k) {
                    int32_t ko = k * TILE_PIX;
                    AscendC::Axpy(tmp1K[ko], dGLoc, cg_a[k], TILE_PIX);
                }
                for (int32_t k = 0; k < klen; ++k) {
                    int32_t ko = k * TILE_PIX;
                    AscendC::Axpy(tmp1K[ko], dBLoc, cb_a[k], TILE_PIX);
                }

                // Minimal sequential T & accumDot recurrence (reuses powerK as dAlphaK!)
                for (int32_t k = 0; k < klen; ++k) {
                    int32_t ko = k * TILE_PIX;
                    AscendC::Mul(TLoc, TLoc, inv1mAK[ko], TILE_PIX);
                    AscendC::Mul(wK[ko], alphaK[ko], TLoc, TILE_PIX);

                    AscendC::Mul(powerK[ko], TLoc, tmp1K[ko], TILE_PIX);
                    AscendC::Mul(tmp2Loc, accumDot, inv1mAK[ko], TILE_PIX);
                    AscendC::Sub(powerK[ko], powerK[ko], tmp2Loc, TILE_PIX);

                    AscendC::Mul(tmp2Loc, wK[ko], tmp1K[ko], TILE_PIX);
                    AscendC::Add(accumDot, accumDot, tmp2Loc, TILE_PIX);
                }

                // Batched vlen-wide dAlpha mask, dOpac, dG2
                AscendC::CompareScalar(mask1K, alphaK, 0.0f, AscendC::CMPMODE::GT, vlen);
                AscendC::Select(powerK, mask1K, powerK, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
                AscendC::CompareScalar(mask2K, rawAlpK, MAX_ALPHA, AscendC::CMPMODE::LT, vlen);
                AscendC::Select(powerK, mask2K, powerK, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);

                AscendC::Mul(tmp1K, powerK, GK, vlen);
                AscendC::WholeReduceSum(red4Batch[rb0 + 3 * 16], tmp1K, 64, rep4, 1, 1, 8);

                for (int32_t k = 0; k < klen; ++k) {
                    int32_t ko = k * TILE_PIX;
                    AscendC::Muls(inv1mAK[ko], tmp1K[ko], opac_a[k], TILE_PIX);
                }

                // Round 23: 3-way buffer rotation (tmp1K, tmp2K, GK) -> ZERO RAW/WAR stalls!
                AscendC::Mul(tmp1K, wK, dRK, vlen);
                AscendC::Mul(tmp2K, wK, dGK, vlen);
                AscendC::Mul(GK,    wK, dBK, vlen);
                AscendC::WholeReduceSum(red4Batch[rb0 + 0 * 16], tmp1K, 64, rep4, 1, 1, 8);
                AscendC::WholeReduceSum(red4Batch[rb0 + 1 * 16], tmp2K, 64, rep4, 1, 1, 8);
                AscendC::WholeReduceSum(red4Batch[rb0 + 2 * 16], GK,    64, rep4, 1, 1, 8);

                AscendC::Mul(tmp1K, inv1mAK, dx2K,  vlen);
                AscendC::Mul(tmp2K, inv1mAK, dxdyK, vlen);
                AscendC::Mul(GK,    inv1mAK, dy2K,  vlen);
                AscendC::WholeReduceSum(red4Batch[rb0 + 4 * 16], tmp1K, 64, rep4, 1, 1, 8);
                AscendC::WholeReduceSum(red4Batch[rb0 + 5 * 16], tmp2K, 64, rep4, 1, 1, 8);
                AscendC::WholeReduceSum(red4Batch[rb0 + 6 * 16], GK,    64, rep4, 1, 1, 8);

                AscendC::Mul(tmp1K, inv1mAK, dxK, vlen);
                AscendC::Mul(tmp2K, inv1mAK, dyK, vlen);
                AscendC::WholeReduceSum(red4Batch[rb0 + 7 * 16], tmp1K, 64, rep4, 1, 1, 8);
                AscendC::WholeReduceSum(red4Batch[rb0 + 8 * 16], tmp2K, 64, rep4, 1, 1, 8);
            }

            if (mte3Busy[gradSel]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(gradSel);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(gradSel);
                mte3Busy[gradSel] = false;
            }
            auto& gradBatch = (gradSel == 0) ? gradBatch0 : gradBatch1;
            AscendC::Duplicate(gradBatch, 0.0f, curB * G_STRIDE);

            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);

            int32_t numNz = 0;
            int32_t b_idx = 0;
            for (int32_t j_hi = curB - 1; j_hi >= 0; j_hi -= K_VEC, ++b_idx) {
                int32_t klen = (j_hi + 1 >= K_VEC) ? K_VEC : (j_hi + 1);
                int32_t rb0  = b_idx * 9 * 16;
                for (int32_t k = 0; k < klen; ++k) {
                    int32_t j     = j_hi - k;
                    int32_t gbase = j * G_STRIDE;
                    int32_t k4    = k * 4;
                    float g_cr   = Sum4Dir(red4Batch, rb0 + 0 * 16 + k4);
                    float g_cg   = Sum4Dir(red4Batch, rb0 + 1 * 16 + k4);
                    float g_cb   = Sum4Dir(red4Batch, rb0 + 2 * 16 + k4);
                    float g_opac = Sum4Dir(red4Batch, rb0 + 3 * 16 + k4);
                    float s_dx   = Sum4Dir(red4Batch, rb0 + 7 * 16 + k4);
                    float s_dy   = Sum4Dir(red4Batch, rb0 + 8 * 16 + k4);
                    if (g_cr != 0.0f || g_cg != 0.0f || g_cb != 0.0f || g_opac != 0.0f || s_dx != 0.0f || s_dy != 0.0f) {
                        float conA = gBatch.GetValue(gbase + 2);
                        float conB = gBatch.GetValue(gbase + 3);
                        float conC = gBatch.GetValue(gbase + 4);
                        int32_t obase = numNz * G_STRIDE;
                        gradBatch.SetValue(obase + 0, -conA * s_dx - conB * s_dy);
                        gradBatch.SetValue(obase + 1, -conB * s_dx - conC * s_dy);
                        gradBatch.SetValue(obase + 2, -0.5f * Sum4Dir(red4Batch, rb0 + 4 * 16 + k4));
                        gradBatch.SetValue(obase + 3, -1.0f * Sum4Dir(red4Batch, rb0 + 5 * 16 + k4));
                        gradBatch.SetValue(obase + 4, -0.5f * Sum4Dir(red4Batch, rb0 + 6 * 16 + k4));
                        gradBatch.SetValue(obase + 5, g_opac);
                        gradBatch.SetValue(obase + 6, g_cr);
                        gradBatch.SetValue(obase + 7, g_cg);
                        gradBatch.SetValue(obase + 8, g_cb);
                        gIdBuf.SetValue(numNz, gBatchI32.GetValue(gbase + 9));
                        ++numNz;
                    }
                }
            }

            if (numNz > 0) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(gradSel);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(gradSel);
                AscendC::SetAtomicAdd<float>();
                for (int32_t m = 0; m < numNz; ++m) {
                    int32_t g_id = gIdBuf.GetValue(m);
                    AscendC::DataCopy(outGradGGm[static_cast<uint32_t>(g_id) * 16u], gradBatch[m * G_STRIDE], 16);
                }
                AscendC::SetAtomicNone();
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(gradSel);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(gradSel);
                mte3Busy[gradSel] = true;
                gradSel = 1 - gradSel;
            }

            bufSel = 1 - bufSel;
        }

        for (int32_t s = 0; s < 2; ++s) {
            if (mte3Busy[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(s);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(s);
            }
        }
    }
}

void gs3d_rasterize_fwd_direct_do(
    uint32_t blockDim, void* stream,
    uint8_t* sorted_params, uint8_t* sorted_tiles, uint8_t* ranges,
    uint8_t* bg, uint8_t* out_img, uint8_t* out_final_T, uint8_t* out_n_contrib,
    uint32_t num_tiles, uint32_t grid_x, int32_t H, int32_t W)
{
    gs3d_rasterize_fwd_direct_kernel<<<blockDim, nullptr, stream>>>(
        sorted_params, sorted_tiles, ranges, bg, out_img, out_final_T, out_n_contrib,
        num_tiles, grid_x, H, W);
}

void gs3d_rasterize_bwd_direct_do(
    uint32_t blockDim, void* stream,
    uint8_t* sorted_params, uint8_t* sorted_tiles, uint8_t* ranges,
    uint8_t* final_T, uint8_t* n_contrib, uint8_t* grad_img, uint8_t* bg,
    uint8_t* out_grad_g,
    uint32_t num_tiles, uint32_t grid_x, int32_t H, int32_t W)
{
    gs3d_rasterize_bwd_direct_kernel<<<blockDim, nullptr, stream>>>(
        sorted_params, sorted_tiles, ranges, final_T, n_contrib, grad_img, bg, out_grad_g,
        num_tiles, grid_x, H, W);
}
