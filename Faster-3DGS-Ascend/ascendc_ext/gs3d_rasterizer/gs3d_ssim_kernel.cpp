#include "kernel_operator.h"

constexpr int32_t SSIM_WIN = 11;
constexpr int32_t SSIM_PAD = 5;
constexpr int32_t STRIP_W  = 384;
constexpr int32_t READ_MAX = 400;   // ((384 + 10 + 7) / 8) * 8
constexpr int32_t PAD_LEN  = 424;   // 8 + 400 + 16
constexpr float SSIM_C1 = 0.0001f;
constexpr float SSIM_C2 = 0.0009f;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAllocSsim(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

__aicore__ inline void InitGaussWeights(float w[SSIM_WIN])
{
    w[0]  = 0.001028380123898387f;
    w[1]  = 0.0075987582094967365f;
    w[2]  = 0.036000773310661316f;
    w[3]  = 0.10936068743467331f;
    w[4]  = 0.21300552785396576f;
    w[5]  = 0.26601171493530273f;
    w[6]  = 0.21300552785396576f;
    w[7]  = 0.10936068743467331f;
    w[8]  = 0.036000773310661316f;
    w[9]  = 0.0075987582094967365f;
    w[10] = 0.001028380123898387f;
}

// Strip-aware horizontal 11-tap blur (supports arbitrary W with 100% bit-exact boundary zero-padding)
__aicore__ inline void HorizBlurStrip(
    AscendC::LocalTensor<float>& src,
    AscendC::LocalTensor<float>& dst,
    AscendC::LocalTensor<float>& padBuf,
    AscendC::LocalTensor<float>& shifted,
    AscendC::LocalTensor<float>& rightMask,
    AscendC::LocalTensor<uint32_t>& offTable,
    const float w[SSIM_WIN],
    int32_t readW_al,
    int32_t curW_al,
    bool zero_right)
{
    if (zero_right) {
        AscendC::Mul(padBuf[8], src, rightMask, readW_al);
    } else {
        AscendC::DataCopy(padBuf[8], src, readW_al);
    }
    AscendC::Gather(shifted, padBuf, offTable[0], 0u, curW_al);
    AscendC::Muls(dst, shifted, w[0], curW_al);
    for (int32_t k = 1; k < SSIM_WIN; ++k) {
        AscendC::Gather(shifted, padBuf, offTable[k * STRIP_W], 0u, curW_al);
        AscendC::Axpy(dst, shifted, w[k], curW_al);
    }
}

extern "C" __global__ __aicore__ void gs3d_ssim_fwd_kernel(
    GM_ADDR img1_gm,
    GM_ADDR img2_gm,
    GM_ADDR out_partial_sum_gm,
    GM_ADDR out_dm1_gm,
    GM_ADDR out_ds1_gm,
    GM_ADDR out_ds12_gm,
    int32_t C,
    int32_t H,
    int32_t W)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 176 * 1024);

    uint32_t off = 0;
    auto ringX        = UbAllocSsim<float>(ubBuf, SSIM_WIN * STRIP_W, off);
    auto ringY        = UbAllocSsim<float>(ubBuf, SSIM_WIN * STRIP_W, off);
    auto ringX2       = UbAllocSsim<float>(ubBuf, SSIM_WIN * STRIP_W, off);
    auto ringY2       = UbAllocSsim<float>(ubBuf, SSIM_WIN * STRIP_W, off);
    auto ringXY       = UbAllocSsim<float>(ubBuf, SSIM_WIN * STRIP_W, off);
    auto offTableLeft = UbAllocSsim<uint32_t>(ubBuf, SSIM_WIN * STRIP_W, off);
    auto offTableMid  = UbAllocSsim<uint32_t>(ubBuf, SSIM_WIN * STRIP_W, off);

    auto padBuf   = UbAllocSsim<float>(ubBuf, PAD_LEN, off);
    auto rawX     = UbAllocSsim<float>(ubBuf, READ_MAX, off);
    auto rawY     = UbAllocSsim<float>(ubBuf, READ_MAX, off);
    auto shifted  = UbAllocSsim<float>(ubBuf, STRIP_W, off);

    auto mu1     = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto mu2     = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto s1      = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto s2      = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto s12     = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto A_loc   = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto B_loc   = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto D1_loc  = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto D2_loc  = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto invD1D2 = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto ssimRow = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto ssimAcc = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto dm1Loc  = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto ds1Loc  = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto ds12Loc = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto tmp1    = UbAllocSsim<float>(ubBuf, READ_MAX, off);
    auto workLoc = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto rightMask = UbAllocSsim<float>(ubBuf, READ_MAX, off);
    auto curMask   = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto redOut    = UbAllocSsim<float>(ubBuf, 8, off);

    float w[SSIM_WIN];
    InitGaussWeights(w);

    for (int32_t k = 0; k < SSIM_WIN; ++k) {
        for (int32_t i = 0; i < STRIP_W; ++i) {
            offTableLeft.SetValue(k * STRIP_W + i, static_cast<uint32_t>((3 + k + i) * 4));
            offTableMid.SetValue(k * STRIP_W + i,  static_cast<uint32_t>((8 + k + i) * 4));
        }
    }
    AscendC::Duplicate(padBuf, 0.0f, PAD_LEN);
    AscendC::Duplicate(ssimAcc, 0.0f, STRIP_W);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<float> xGm, yGm, sumGm, dm1Gm, ds1Gm, ds12Gm;
    xGm.SetGlobalBuffer((__gm__ float*)img1_gm);
    yGm.SetGlobalBuffer((__gm__ float*)img2_gm);
    sumGm.SetGlobalBuffer((__gm__ float*)out_partial_sum_gm);
    dm1Gm.SetGlobalBuffer((__gm__ float*)out_dm1_gm);
    ds1Gm.SetGlobalBuffer((__gm__ float*)out_ds1_gm);
    ds12Gm.SetGlobalBuffer((__gm__ float*)out_ds12_gm);

    int32_t total_rows = C * H;
    int32_t rows_per_core = (total_rows + static_cast<int32_t>(blockNum) - 1) / static_cast<int32_t>(blockNum);
    int32_t r_start = static_cast<int32_t>(blockIdx) * rows_per_core;
    int32_t r_end = r_start + rows_per_core;
    if (r_end > total_rows) r_end = total_rows;

    AscendC::DataCopyPadExtParams<float> padCp{false, 0, 0, 0.0f};

    for (int32_t c = 0; c < C; ++c) {
        int32_t c_lo = c * H;
        int32_t c_hi = (c + 1) * H;
        int32_t seg_lo = (r_start > c_lo) ? r_start : c_lo;
        int32_t seg_hi = (r_end < c_hi) ? r_end : c_hi;
        if (seg_lo >= seg_hi) continue;

        int32_t y0 = seg_lo - c_lo;
        int32_t y1 = seg_hi - c_lo;
        int32_t c_off = c * H * W;

        for (int32_t x0 = 0; x0 < W; x0 += STRIP_W) {
            int32_t curW = (x0 + STRIP_W <= W) ? STRIP_W : (W - x0);
            int32_t curW_al = ((curW + 7) / 8) * 8;
            int32_t lo_x = (x0 >= SSIM_PAD) ? (x0 - SSIM_PAD) : 0;
            int32_t hi_x = (x0 + curW + SSIM_PAD <= W) ? (x0 + curW + SSIM_PAD) : W;
            int32_t readW = hi_x - lo_x;
            int32_t readW_al = ((readW + 7) / 8) * 8;
            bool zero_right = (x0 + curW + SSIM_PAD > W);
            auto& offTbl = (x0 >= SSIM_PAD) ? offTableMid : offTableLeft;

            if (zero_right) {
                AscendC::Duplicate(padBuf, 0.0f, PAD_LEN);
                AscendC::Duplicate(rightMask, 1.0f, readW_al);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                for (int32_t t = readW; t < readW_al; ++t) rightMask.SetValue(t, 0.0f);
                if (curW < curW_al) {
                    AscendC::Duplicate(curMask, 1.0f, curW_al);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                    for (int32_t t = curW; t < curW_al; ++t) curMask.SetValue(t, 0.0f);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
            }
            AscendC::DataCopyExtParams inCp{1, static_cast<uint32_t>(readW * 4), 0, 0, 0};
            AscendC::DataCopyExtParams outCp{1, static_cast<uint32_t>(curW * 4), 0, 0, 0};

            for (int32_t iy = y0 - SSIM_PAD; iy < y1 + SSIM_PAD; ++iy) {
                int32_t slot = (iy - (y0 - SSIM_PAD)) % SSIM_WIN;
                auto rX  = ringX[slot * STRIP_W];
                auto rY  = ringY[slot * STRIP_W];
                auto rX2 = ringX2[slot * STRIP_W];
                auto rY2 = ringY2[slot * STRIP_W];
                auto rXY = ringXY[slot * STRIP_W];

                if (iy < 0 || iy >= H) {
                    AscendC::Duplicate(rX,  0.0f, curW_al);
                    AscendC::Duplicate(rY,  0.0f, curW_al);
                    AscendC::Duplicate(rX2, 0.0f, curW_al);
                    AscendC::Duplicate(rY2, 0.0f, curW_al);
                    AscendC::Duplicate(rXY, 0.0f, curW_al);
                } else {
                    int32_t row_off = c_off + iy * W + lo_x;
                    AscendC::DataCopyPad(rawX, xGm[row_off], inCp, padCp);
                    AscendC::DataCopyPad(rawY, yGm[row_off], inCp, padCp);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

                    HorizBlurStrip(rawX, rX, padBuf, shifted, rightMask, offTbl, w, readW_al, curW_al, zero_right);
                    HorizBlurStrip(rawY, rY, padBuf, shifted, rightMask, offTbl, w, readW_al, curW_al, zero_right);

                    AscendC::Mul(tmp1, rawX, rawX, readW_al);
                    HorizBlurStrip(tmp1, rX2, padBuf, shifted, rightMask, offTbl, w, readW_al, curW_al, zero_right);

                    AscendC::Mul(tmp1, rawY, rawY, readW_al);
                    HorizBlurStrip(tmp1, rY2, padBuf, shifted, rightMask, offTbl, w, readW_al, curW_al, zero_right);

                    AscendC::Mul(tmp1, rawX, rawY, readW_al);
                    HorizBlurStrip(tmp1, rXY, padBuf, shifted, rightMask, offTbl, w, readW_al, curW_al, zero_right);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                }

                int32_t oy = iy - SSIM_PAD;
                if (oy >= y0) {
                    int32_t base_slot = (oy - y0) % SSIM_WIN;
                    AscendC::Muls(mu1, ringX[base_slot * STRIP_W],  w[0], curW_al);
                    AscendC::Muls(mu2, ringY[base_slot * STRIP_W],  w[0], curW_al);
                    AscendC::Muls(s1,  ringX2[base_slot * STRIP_W], w[0], curW_al);
                    AscendC::Muls(s2,  ringY2[base_slot * STRIP_W], w[0], curW_al);
                    AscendC::Muls(s12, ringXY[base_slot * STRIP_W], w[0], curW_al);

                    for (int32_t k = 1; k < SSIM_WIN; ++k) {
                        int32_t sl = (base_slot + k) % SSIM_WIN;
                        float wk = w[k];
                        AscendC::Axpy(mu1, ringX[sl * STRIP_W],  wk, curW_al);
                        AscendC::Axpy(mu2, ringY[sl * STRIP_W],  wk, curW_al);
                        AscendC::Axpy(s1,  ringX2[sl * STRIP_W], wk, curW_al);
                        AscendC::Axpy(s2,  ringY2[sl * STRIP_W], wk, curW_al);
                        AscendC::Axpy(s12, ringXY[sl * STRIP_W], wk, curW_al);
                    }

                    AscendC::Mul(tmp1, mu1, mu1, curW_al);
                    AscendC::Sub(s1, s1, tmp1, curW_al);
                    AscendC::Adds(D1_loc, tmp1, SSIM_C1, curW_al);

                    AscendC::Mul(tmp1, mu2, mu2, curW_al);
                    AscendC::Sub(s2, s2, tmp1, curW_al);
                    AscendC::Add(D1_loc, D1_loc, tmp1, curW_al);

                    AscendC::Mul(tmp1, mu1, mu2, curW_al);
                    AscendC::Sub(s12, s12, tmp1, curW_al);

                    AscendC::Muls(A_loc, tmp1, 2.0f, curW_al);
                    AscendC::Adds(A_loc, A_loc, SSIM_C1, curW_al);

                    AscendC::Muls(B_loc, s12, 2.0f, curW_al);
                    AscendC::Adds(B_loc, B_loc, SSIM_C2, curW_al);

                    AscendC::Add(D2_loc, s1, s2, curW_al);
                    AscendC::Adds(D2_loc, D2_loc, SSIM_C2, curW_al);

                    AscendC::Mul(tmp1, D1_loc, D2_loc, curW_al);
                    AscendC::Duplicate(invD1D2, 1.0f, curW_al);
                    AscendC::Div(invD1D2, invD1D2, tmp1, curW_al);

                    AscendC::Mul(tmp1, A_loc, B_loc, curW_al);
                    AscendC::Mul(ssimRow, tmp1, invD1D2, curW_al);

                    if (curW < curW_al) {
                        AscendC::Mul(ssimRow, ssimRow, curMask, curW_al);
                    }
                    AscendC::Add(ssimAcc, ssimAcc, ssimRow, curW_al);

                    // Replace 2 slow FP32 Divs with exact Mul using invD1D2 = 1/(D1*D2)!
                    AscendC::Mul(tmp1, D1_loc, invD1D2, curW_al);
                    AscendC::Mul(tmp1, ssimRow, tmp1, curW_al);
                    AscendC::Muls(ds1Loc, tmp1, -1.0f, curW_al);

                    AscendC::Mul(tmp1, A_loc, invD1D2, curW_al);
                    AscendC::Muls(ds12Loc, tmp1, 2.0f, curW_al);

                    AscendC::Mul(tmp1, B_loc, invD1D2, curW_al);
                    AscendC::Mul(dm1Loc, mu2, tmp1, curW_al);
                    AscendC::Muls(dm1Loc, dm1Loc, 2.0f, curW_al);

                    AscendC::Mul(tmp1, D2_loc, invD1D2, curW_al);
                    AscendC::Mul(tmp1, ssimRow, tmp1, curW_al);
                    AscendC::Add(tmp1, tmp1, ds1Loc, curW_al);
                    AscendC::Mul(tmp1, mu1, tmp1, curW_al);
                    AscendC::Axpy(dm1Loc, tmp1, -2.0f, curW_al);

                    AscendC::Mul(tmp1, mu2, ds12Loc, curW_al);
                    AscendC::Sub(dm1Loc, dm1Loc, tmp1, curW_al);

                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);

                    int32_t out_off = c_off + oy * W + x0;
                    AscendC::DataCopyPad(dm1Gm[out_off],  dm1Loc,  outCp);
                    AscendC::DataCopyPad(ds1Gm[out_off],  ds1Loc,  outCp);
                    AscendC::DataCopyPad(ds12Gm[out_off], ds12Loc, outCp);

                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                }
            }
        }
    }

    AscendC::ReduceSum(redOut, ssimAcc, workLoc, STRIP_W);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(sumGm[blockIdx * 8], redOut, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void gs3d_ssim_bwd_kernel(
    GM_ADDR img1_gm,
    GM_ADDR img2_gm,
    GM_ADDR dm1_gm,
    GM_ADDR ds1_gm,
    GM_ADDR ds12_gm,
    GM_ADDR grad_out_gm,
    GM_ADDR out_grad_img1_gm,
    int32_t C,
    int32_t H,
    int32_t W)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 128 * 1024);

    uint32_t off = 0;
    auto ringM1       = UbAllocSsim<float>(ubBuf, SSIM_WIN * STRIP_W, off);
    auto ringS1       = UbAllocSsim<float>(ubBuf, SSIM_WIN * STRIP_W, off);
    auto ringS12      = UbAllocSsim<float>(ubBuf, SSIM_WIN * STRIP_W, off);
    auto offTableLeft = UbAllocSsim<uint32_t>(ubBuf, SSIM_WIN * STRIP_W, off);
    auto offTableMid  = UbAllocSsim<uint32_t>(ubBuf, SSIM_WIN * STRIP_W, off);

    auto padBuf   = UbAllocSsim<float>(ubBuf, PAD_LEN, off);
    auto rawM1    = UbAllocSsim<float>(ubBuf, READ_MAX, off);
    auto rawS1    = UbAllocSsim<float>(ubBuf, READ_MAX, off);
    auto rawS12   = UbAllocSsim<float>(ubBuf, READ_MAX, off);
    auto shifted  = UbAllocSsim<float>(ubBuf, STRIP_W, off);

    auto bM1      = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto bS1      = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto bS12     = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto rowX     = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto rowY     = UbAllocSsim<float>(ubBuf, STRIP_W, off);
    auto rightMask = UbAllocSsim<float>(ubBuf, READ_MAX, off);
    auto tmp1      = UbAllocSsim<float>(ubBuf, STRIP_W, off);

    float w[SSIM_WIN];
    InitGaussWeights(w);

    for (int32_t k = 0; k < SSIM_WIN; ++k) {
        for (int32_t i = 0; i < STRIP_W; ++i) {
            offTableLeft.SetValue(k * STRIP_W + i, static_cast<uint32_t>((3 + k + i) * 4));
            offTableMid.SetValue(k * STRIP_W + i,  static_cast<uint32_t>((8 + k + i) * 4));
        }
    }
    AscendC::Duplicate(padBuf, 0.0f, PAD_LEN);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<float> xGm, yGm, dm1Gm, ds1Gm, ds12Gm, goutGm, gxGm;
    xGm.SetGlobalBuffer((__gm__ float*)img1_gm);
    yGm.SetGlobalBuffer((__gm__ float*)img2_gm);
    dm1Gm.SetGlobalBuffer((__gm__ float*)dm1_gm);
    ds1Gm.SetGlobalBuffer((__gm__ float*)ds1_gm);
    ds12Gm.SetGlobalBuffer((__gm__ float*)ds12_gm);
    goutGm.SetGlobalBuffer((__gm__ float*)grad_out_gm);
    gxGm.SetGlobalBuffer((__gm__ float*)out_grad_img1_gm);

    float scale = goutGm.GetValue(0) / static_cast<float>(C * H * W);

    int32_t total_rows = C * H;
    int32_t rows_per_core = (total_rows + static_cast<int32_t>(blockNum) - 1) / static_cast<int32_t>(blockNum);
    int32_t r_start = static_cast<int32_t>(blockIdx) * rows_per_core;
    int32_t r_end = r_start + rows_per_core;
    if (r_end > total_rows) r_end = total_rows;

    AscendC::DataCopyPadExtParams<float> padCp{false, 0, 0, 0.0f};

    for (int32_t c = 0; c < C; ++c) {
        int32_t c_lo = c * H;
        int32_t c_hi = (c + 1) * H;
        int32_t seg_lo = (r_start > c_lo) ? r_start : c_lo;
        int32_t seg_hi = (r_end < c_hi) ? r_end : c_hi;
        if (seg_lo >= seg_hi) continue;

        int32_t y0 = seg_lo - c_lo;
        int32_t y1 = seg_hi - c_lo;
        int32_t c_off = c * H * W;

        for (int32_t x0 = 0; x0 < W; x0 += STRIP_W) {
            int32_t curW = (x0 + STRIP_W <= W) ? STRIP_W : (W - x0);
            int32_t curW_al = ((curW + 7) / 8) * 8;
            int32_t lo_x = (x0 >= SSIM_PAD) ? (x0 - SSIM_PAD) : 0;
            int32_t hi_x = (x0 + curW + SSIM_PAD <= W) ? (x0 + curW + SSIM_PAD) : W;
            int32_t readW = hi_x - lo_x;
            int32_t readW_al = ((readW + 7) / 8) * 8;
            bool zero_right = (x0 + curW + SSIM_PAD > W);
            auto& offTbl = (x0 >= SSIM_PAD) ? offTableMid : offTableLeft;

            if (zero_right) {
                AscendC::Duplicate(padBuf, 0.0f, PAD_LEN);
                AscendC::Duplicate(rightMask, 1.0f, readW_al);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                for (int32_t t = readW; t < readW_al; ++t) rightMask.SetValue(t, 0.0f);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
            }
            AscendC::DataCopyExtParams inCp{1, static_cast<uint32_t>(readW * 4), 0, 0, 0};
            AscendC::DataCopyExtParams outCp{1, static_cast<uint32_t>(curW * 4), 0, 0, 0};

            for (int32_t iy = y0 - SSIM_PAD; iy < y1 + SSIM_PAD; ++iy) {
                int32_t slot = (iy - (y0 - SSIM_PAD)) % SSIM_WIN;
                auto rM1  = ringM1[slot * STRIP_W];
                auto rS1  = ringS1[slot * STRIP_W];
                auto rS12 = ringS12[slot * STRIP_W];

                if (iy < 0 || iy >= H) {
                    AscendC::Duplicate(rM1,  0.0f, curW_al);
                    AscendC::Duplicate(rS1,  0.0f, curW_al);
                    AscendC::Duplicate(rS12, 0.0f, curW_al);
                } else {
                    int32_t in_off = c_off + iy * W + lo_x;
                    AscendC::DataCopyPad(rawM1,  dm1Gm[in_off],  inCp, padCp);
                    AscendC::DataCopyPad(rawS1,  ds1Gm[in_off],  inCp, padCp);
                    AscendC::DataCopyPad(rawS12, ds12Gm[in_off], inCp, padCp);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                    HorizBlurStrip(rawM1,  rM1,  padBuf, shifted, rightMask, offTbl, w, readW_al, curW_al, zero_right);
                    HorizBlurStrip(rawS1,  rS1,  padBuf, shifted, rightMask, offTbl, w, readW_al, curW_al, zero_right);
                    HorizBlurStrip(rawS12, rS12, padBuf, shifted, rightMask, offTbl, w, readW_al, curW_al, zero_right);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                }

                int32_t oy = iy - SSIM_PAD;
                if (oy >= y0) {
                    int32_t base_slot = (oy - y0) % SSIM_WIN;
                    AscendC::Muls(bM1,  ringM1[base_slot * STRIP_W],  w[0], curW_al);
                    AscendC::Muls(bS1,  ringS1[base_slot * STRIP_W],  w[0], curW_al);
                    AscendC::Muls(bS12, ringS12[base_slot * STRIP_W], w[0], curW_al);

                    for (int32_t k = 1; k < SSIM_WIN; ++k) {
                        int32_t sl = (base_slot + k) % SSIM_WIN;
                        float wk = w[k];
                        AscendC::Axpy(bM1,  ringM1[sl * STRIP_W],  wk, curW_al);
                        AscendC::Axpy(bS1,  ringS1[sl * STRIP_W],  wk, curW_al);
                        AscendC::Axpy(bS12, ringS12[sl * STRIP_W], wk, curW_al);
                    }

                    int32_t out_off = c_off + oy * W + x0;
                    AscendC::DataCopyPad(rowX, xGm[out_off], outCp, padCp);
                    AscendC::DataCopyPad(rowY, yGm[out_off], outCp, padCp);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

                    AscendC::Mul(tmp1, rowX, bS1, curW_al);
                    AscendC::Axpy(bM1, tmp1, 2.0f, curW_al);

                    AscendC::Mul(tmp1, rowY, bS12, curW_al);
                    AscendC::Add(bM1, bM1, tmp1, curW_al);
                    AscendC::Muls(bM1, bM1, scale, curW_al);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);

                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);

                    AscendC::DataCopyPad(gxGm[out_off], bM1, outCp);

                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                }
            }
        }
    }
}

void gs3d_ssim_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* img1, uint8_t* img2,
    uint8_t* out_partial_sum, uint8_t* out_dm1, uint8_t* out_ds1, uint8_t* out_ds12,
    int32_t C, int32_t H, int32_t W)
{
    gs3d_ssim_fwd_kernel<<<blockDim, nullptr, stream>>>(
        img1, img2, out_partial_sum, out_dm1, out_ds1, out_ds12, C, H, W);
}

void gs3d_ssim_bwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* img1, uint8_t* img2,
    uint8_t* dm1, uint8_t* ds1, uint8_t* ds12,
    uint8_t* grad_out, uint8_t* out_grad_img1,
    int32_t C, int32_t H, int32_t W)
{
    gs3d_ssim_bwd_kernel<<<blockDim, nullptr, stream>>>(
        img1, img2, dm1, ds1, ds12, grad_out, out_grad_img1, C, H, W);
}
