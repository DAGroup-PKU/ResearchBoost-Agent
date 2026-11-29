#include "kernel_operator.h"

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAllocD(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

// ============================================================================
// Kernel 1a: gdn_conv1d_silu_decode
// Disjoint-channel in-place conv_state update + depthwise conv1d (k=4) + SiLU.
// Grid: blockDim = min(B * (conv_dim / 128), 48). For B=8, conv_dim=1280 -> 80 tasks / 48 cores.
// Zero race conditions, DataCopyPad for unaligned proj stride (2060).
// UB Budget: ~12 KB (<< 192 KB).
// ============================================================================
extern "C" __global__ __aicore__ void gdn_conv1d_silu_decode_kernel(
    GM_ADDR proj,       // [B, proj_dim] BF16 (first conv_dim elems are mixed_qkv)
    GM_ADDR conv_state, // [B, conv_dim, 4] BF16 (in-place updated)
    GM_ADDR conv_w,     // [conv_dim, 4] BF16
    GM_ADDR qkv_out,    // [B, conv_dim] BF16
    uint32_t B, uint32_t conv_dim, uint32_t proj_dim)
{
    uint32_t cid = AscendC::GetBlockIdx();
    uint32_t ncores = AscendC::GetBlockNum();
    constexpr uint32_t CH = 128;
    constexpr uint32_t KCONV = 4;
    uint32_t n_ch = conv_dim / CH;
    uint32_t total = B * n_ch;
    if (cid >= total) return;

    AscendC::GlobalTensor<bfloat16_t> projGm, csGm, cwGm, outGm;
    projGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(proj));
    csGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_state));
    cwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_w));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_out));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);
    uint32_t off = 0;

    auto csBf16  = UbAllocD<bfloat16_t>(ub, CH * KCONV, off); // 1024 B
    auto cwBf16  = UbAllocD<bfloat16_t>(ub, CH * KCONV, off); // 1024 B
    auto newBf16 = UbAllocD<bfloat16_t>(ub, CH, off);         // 256 B
    auto csF32   = UbAllocD<float>(ub, CH * KCONV, off);      // 2048 B
    auto cwF32   = UbAllocD<float>(ub, CH * KCONV, off);      // 2048 B
    auto outF32  = UbAllocD<float>(ub, CH, off);              // 512 B
    auto tmpF32  = UbAllocD<float>(ub, CH, off);              // 512 B

    AscendC::DataCopyExtParams pCp{1, static_cast<uint32_t>(CH * sizeof(bfloat16_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> pPad{false, 0, 0, 0};

    for (uint32_t task = cid; task < total; task += ncores) {
        uint32_t b = task / n_ch;
        uint32_t ch_off = (task % n_ch) * CH;
        uint64_t cs_base = (static_cast<uint64_t>(b) * conv_dim + ch_off) * KCONV;
        uint64_t cw_base = static_cast<uint64_t>(ch_off) * KCONV;
        uint64_t p_base  = static_cast<uint64_t>(b) * proj_dim + ch_off;

        AscendC::DataCopy(csBf16, csGm[cs_base], CH * KCONV);
        AscendC::DataCopy(cwBf16, cwGm[cw_base], CH * KCONV);
        AscendC::DataCopyPad(newBf16, projGm[p_base], pCp, pPad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        for (uint32_t c = 0; c < CH; ++c) {
            uint32_t row = c * KCONV;
            csBf16.SetValue(row + 0, csBf16.GetValue(row + 1));
            csBf16.SetValue(row + 1, csBf16.GetValue(row + 2));
            csBf16.SetValue(row + 2, csBf16.GetValue(row + 3));
            csBf16.SetValue(row + 3, newBf16.GetValue(c));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopy(csGm[cs_base], csBf16, CH * KCONV);

        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Cast(csF32, csBf16, AscendC::RoundMode::CAST_NONE, CH * KCONV);
        AscendC::Cast(cwF32, cwBf16, AscendC::RoundMode::CAST_NONE, CH * KCONV);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(csF32, csF32, cwF32, CH * KCONV);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (uint32_t c = 0; c < CH; ++c) {
            uint32_t row = c * KCONV;
            float s = csF32.GetValue(row + 0) + csF32.GetValue(row + 1)
                    + csF32.GetValue(row + 2) + csF32.GetValue(row + 3);
            outF32.SetValue(c, s);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

        // SiLU(x) = x / (1 + exp(-x))
        AscendC::Muls(tmpF32, outF32, -1.0f, CH);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(tmpF32, tmpF32, CH);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(tmpF32, tmpF32, 1.0f, CH);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(outF32, outF32, tmpF32, CH);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(newBf16, outF32, AscendC::RoundMode::CAST_RINT, CH);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopy(outGm[static_cast<uint64_t>(b) * conv_dim + ch_off], newBf16, CH);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// Kernel 1b: gdn_recurrent_norm_fused
// Grid: blockDim = min(B * Hv, 48). For B=8, Hv=6 -> 48 cores (1 head/core!).
// Loads 64 KB FP32 state ONCE into UB, performs decay + k@S + delta + S+=k*delta + q@S + RMSNorm*sigmoid(z).
// UB Budget: ~74 KB (<< 192 KB).
// ============================================================================
extern "C" __global__ __aicore__ void gdn_recurrent_norm_fused_kernel(
    GM_ADDR qkv_in,     // [B, 1280] BF16 (from gdn_conv1d_silu_decode)
    GM_ADDR proj,       // [B, 2060] BF16 (for z, b, a)
    GM_ADDR A_log,      // [6] BF16
    GM_ADDR dt_bias,    // [6] BF16
    GM_ADDR norm_w,     // [128] BF16
    GM_ADDR rec_state,  // [B, 6, 128, 128] FP32 (in-place updated)
    GM_ADDR out_gm,     // [B, 768] BF16
    uint32_t B, uint32_t Hk, uint32_t Hv, uint32_t D, float eps)
{
    uint32_t cid = AscendC::GetBlockIdx();
    uint32_t ncores = AscendC::GetBlockNum();
    uint32_t total = B * Hv;
    if (cid >= total) return;

    constexpr uint32_t DIM = 128;
    uint32_t rep = Hv / Hk;
    uint32_t key_dim = Hk * DIM;
    uint32_t val_dim = Hv * DIM;
    uint32_t conv_dim = 2 * key_dim + val_dim;
    uint32_t proj_dim = conv_dim + val_dim + 2 * Hv;

    AscendC::GlobalTensor<bfloat16_t> qkvGm, projGm, alogGm, dtbGm, nwGm, outGm;
    AscendC::GlobalTensor<float> stGm;
    qkvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_in));
    projGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(proj));
    alogGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(A_log));
    dtbGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dt_bias));
    nwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w));
    stGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec_state));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 88 * 1024);
    uint32_t off = 0;

    auto stUb     = UbAllocD<float>(ub, DIM * DIM, off);  // 65536 B
    auto qUb      = UbAllocD<float>(ub, DIM, off);
    auto kUb      = UbAllocD<float>(ub, DIM, off);
    auto vUb      = UbAllocD<float>(ub, DIM, off);
    auto zUb      = UbAllocD<float>(ub, DIM, off);
    auto nwUb     = UbAllocD<float>(ub, DIM, off);
    auto kvMemUb  = UbAllocD<float>(ub, DIM, off);
    auto kvMem1   = UbAllocD<float>(ub, DIM, off);
    auto kvMem2   = UbAllocD<float>(ub, DIM, off);
    auto kvMem3   = UbAllocD<float>(ub, DIM, off);
    auto deltaUb  = UbAllocD<float>(ub, DIM, off);
    auto outUb    = UbAllocD<float>(ub, DIM, off);
    auto out1     = UbAllocD<float>(ub, DIM, off);
    auto out2     = UbAllocD<float>(ub, DIM, off);
    auto out3     = UbAllocD<float>(ub, DIM, off);
    auto tmp128   = UbAllocD<float>(ub, DIM, off);
    auto redUb    = UbAllocD<float>(ub, 64, off);
    auto qBf      = UbAllocD<bfloat16_t>(ub, DIM, off);
    auto kBf      = UbAllocD<bfloat16_t>(ub, DIM, off);
    auto vBf      = UbAllocD<bfloat16_t>(ub, DIM, off);
    auto zBf      = UbAllocD<bfloat16_t>(ub, DIM, off);
    auto smallBf  = UbAllocD<bfloat16_t>(ub, 64, off);
    auto smallF32 = UbAllocD<float>(ub, 64, off);

    AscendC::DataCopy(zBf, nwGm[0], DIM);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(nwUb, zBf, AscendC::RoundMode::CAST_NONE, DIM);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::DataCopyExtParams dCp{1, static_cast<uint32_t>(DIM * sizeof(bfloat16_t)), 0, 0, 0};
    AscendC::DataCopyExtParams baCp{1, static_cast<uint32_t>(2 * Hv * sizeof(bfloat16_t)), 0, 0, 0};
    AscendC::DataCopyExtParams hdCp{1, static_cast<uint32_t>(Hv * sizeof(bfloat16_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> pad0{false, 0, 0, 0};

    for (uint32_t task = cid; task < total; task += ncores) {
        uint32_t b = task / Hv;
        uint32_t hv = task % Hv;
        uint32_t hk = hv / rep;

        uint64_t qkv_base = static_cast<uint64_t>(b) * conv_dim;
        uint64_t p_base   = static_cast<uint64_t>(b) * proj_dim;
        uint64_t st_base  = (static_cast<uint64_t>(b) * Hv + hv) * DIM * DIM;

        AscendC::DataCopy(qBf, qkvGm[qkv_base + hk * DIM], DIM);
        AscendC::DataCopy(kBf, qkvGm[qkv_base + key_dim + hk * DIM], DIM);
        AscendC::DataCopy(vBf, qkvGm[qkv_base + 2 * key_dim + hv * DIM], DIM);
        AscendC::DataCopyPad(zBf, projGm[p_base + conv_dim + hv * DIM], dCp, pad0);
        AscendC::DataCopyPad(smallBf[0], projGm[p_base + conv_dim + val_dim], baCp, pad0);
        AscendC::DataCopyPad(smallBf[16], alogGm[0], hdCp, pad0);
        AscendC::DataCopyPad(smallBf[32], dtbGm[0], hdCp, pad0);
        AscendC::DataCopy(stUb, stGm[st_base], DIM * DIM);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(qUb, qBf, AscendC::RoundMode::CAST_NONE, DIM);
        AscendC::Cast(kUb, kBf, AscendC::RoundMode::CAST_NONE, DIM);
        AscendC::Cast(vUb, vBf, AscendC::RoundMode::CAST_NONE, DIM);
        AscendC::Cast(zUb, zBf, AscendC::RoundMode::CAST_NONE, DIM);
        AscendC::Cast(smallF32, smallBf, AscendC::RoundMode::CAST_NONE, 48);
        AscendC::PipeBarrier<PIPE_V>();

        // L2Norm(q) & L2Norm(k)
        AscendC::Mul(tmp128, qUb, qUb, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redUb[0], tmp128, 64, 2, 1, 1, 8);
        AscendC::Mul(tmp128, kUb, kUb, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redUb[8], tmp128, 64, 2, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        float q_sq = redUb.GetValue(0) + redUb.GetValue(1) + 1.0e-6f;
        float k_sq = redUb.GetValue(8) + redUb.GetValue(9) + 1.0e-6f;
        float b_val = smallF32.GetValue(hv);
        float a_val = smallF32.GetValue(Hv + hv);
        float alog_v = smallF32.GetValue(16 + hv);
        float dtb_v = smallF32.GetValue(32 + hv);
        float sp_in = a_val + dtb_v;

        redUb.SetValue(0, q_sq);
        redUb.SetValue(1, k_sq);
        redUb.SetValue(2, -b_val);
        redUb.SetValue(3, alog_v);
        redUb.SetValue(4, sp_in > 20.0f ? 0.0f : sp_in);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Sqrt(redUb[16], redUb[0], 8);
        AscendC::Exp(redUb[24], redUb[0], 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(redUb[32], redUb[24], 1.0f, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Ln(redUb[40], redUb[32], 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        float q_scale = (1.0f / redUb.GetValue(16)) * 0.08838834764831845f;
        float k_scale = 1.0f / redUb.GetValue(17);
        float beta = 1.0f / (1.0f + redUb.GetValue(26));
        float sp_val = (sp_in > 20.0f) ? sp_in : redUb.GetValue(44);
        float g_val = -redUb.GetValue(27) * sp_val;
        redUb.SetValue(0, g_val);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Exp(redUb[8], redUb[0], 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float decay = redUb.GetValue(8);

        AscendC::Muls(qUb, qUb, q_scale, DIM);
        AscendC::Muls(kUb, kUb, k_scale, DIM);
        AscendC::Muls(stUb, stUb, decay, DIM * DIM);
        AscendC::Duplicate(kvMemUb, 0.0f, DIM);
        AscendC::Duplicate(kvMem1, 0.0f, DIM);
        AscendC::Duplicate(kvMem2, 0.0f, DIM);
        AscendC::Duplicate(kvMem3, 0.0f, DIM);
        AscendC::Duplicate(outUb, 0.0f, DIM);
        AscendC::Duplicate(out1, 0.0f, DIM);
        AscendC::Duplicate(out2, 0.0f, DIM);
        AscendC::Duplicate(out3, 0.0f, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        float k_reg[DIM];
        float q_reg[DIM];
        for (uint32_t i = 0; i < DIM; ++i) {
            k_reg[i] = kUb.GetValue(i);
            q_reg[i] = qUb.GetValue(i);
        }

        for (uint32_t i = 0; i < DIM; i += 4) {
            AscendC::Axpy(kvMemUb, stUb[(i + 0) * DIM], k_reg[i + 0], DIM);
            AscendC::Axpy(kvMem1,  stUb[(i + 1) * DIM], k_reg[i + 1], DIM);
            AscendC::Axpy(kvMem2,  stUb[(i + 2) * DIM], k_reg[i + 2], DIM);
            AscendC::Axpy(kvMem3,  stUb[(i + 3) * DIM], k_reg[i + 3], DIM);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(kvMemUb, kvMemUb, kvMem1, DIM);
        AscendC::Add(kvMem2, kvMem2, kvMem3, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(kvMemUb, kvMemUb, kvMem2, DIM);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Sub(deltaUb, vUb, kvMemUb, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(deltaUb, deltaUb, beta, DIM);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t i = 0; i < DIM; i += 4) {
            AscendC::Axpy(stUb[(i + 0) * DIM], deltaUb, k_reg[i + 0], DIM);
            AscendC::Axpy(stUb[(i + 1) * DIM], deltaUb, k_reg[i + 1], DIM);
            AscendC::Axpy(stUb[(i + 2) * DIM], deltaUb, k_reg[i + 2], DIM);
            AscendC::Axpy(stUb[(i + 3) * DIM], deltaUb, k_reg[i + 3], DIM);
        }
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t i = 0; i < DIM; i += 4) {
            AscendC::Axpy(outUb, stUb[(i + 0) * DIM], q_reg[i + 0], DIM);
            AscendC::Axpy(out1,  stUb[(i + 1) * DIM], q_reg[i + 1], DIM);
            AscendC::Axpy(out2,  stUb[(i + 2) * DIM], q_reg[i + 2], DIM);
            AscendC::Axpy(out3,  stUb[(i + 3) * DIM], q_reg[i + 3], DIM);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(outUb, outUb, out1, DIM);
        AscendC::Add(out2, out2, out3, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(outUb, outUb, out2, DIM);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(stGm[st_base], stUb, DIM * DIM);

        // RMSNorm(outUb, nwUb, eps) * sigmoid(zUb)
        AscendC::Mul(tmp128, outUb, outUb, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redUb[0], tmp128, 64, 2, 1, 1, 8);
        AscendC::Muls(zUb, zUb, -1.0f, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(zUb, zUb, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(zUb, zUb, 1.0f, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        float mean_sq = (redUb.GetValue(0) + redUb.GetValue(1)) * (1.0f / 128.0f) + eps;
        redUb.SetValue(0, mean_sq);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Sqrt(redUb[8], redUb[0], 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float inv_rms = 1.0f / redUb.GetValue(8);

        AscendC::Muls(outUb, outUb, inv_rms, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(outUb, outUb, nwUb, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(outUb, outUb, zUb, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(zBf, outUb, AscendC::RoundMode::CAST_RINT, DIM);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopy(outGm[static_cast<uint64_t>(b) * val_dim + hv * DIM], zBf, DIM);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// Kernel 2: moe_unpermute_add_fused (NaN-safe even when active_toks == 0!)
// ============================================================================
extern "C" __global__ __aicore__ void moe_unpermute_add_fused_kernel(
    GM_ADDR ye, GM_ADDR row_idx, GM_ADDR probs, GM_ADDR shared_out, GM_ADDR out_gm,
    uint32_t B, uint32_t K, uint32_t H, uint32_t M)
{
    uint32_t cid = AscendC::GetBlockIdx();
    uint32_t ncores = AscendC::GetBlockNum();
    constexpr uint32_t CHUNK = 640;
    uint32_t n_chunks = H / CHUNK;
    uint32_t total = B * n_chunks;
    if (cid >= total) return;

    AscendC::GlobalTensor<bfloat16_t> yeGm, shGm, outGm;
    AscendC::GlobalTensor<int32_t> idxGm;
    AscendC::GlobalTensor<float> prGm;
    yeGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ye));
    idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(row_idx));
    prGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(probs));
    shGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_out));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);
    uint32_t off = 0;

    auto accF32  = UbAllocD<float>(ub, CHUNK, off);
    auto rowF32  = UbAllocD<float>(ub, CHUNK, off);
    auto rowBf16 = UbAllocD<bfloat16_t>(ub, CHUNK, off);
    auto idxUb   = UbAllocD<int32_t>(ub, 32, off);
    auto prUb    = UbAllocD<float>(ub, 32, off);

    AscendC::DataCopyExtParams kCp{1, static_cast<uint32_t>(K * sizeof(int32_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> iPad{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> fPad{false, 0, 0, 0};

    for (uint32_t task = cid; task < total; task += ncores) {
        uint32_t b = task / n_chunks;
        uint32_t ch = task % n_chunks;
        uint32_t h_off = ch * CHUNK;

        AscendC::DataCopy(rowBf16, shGm[static_cast<uint64_t>(b) * H + h_off], CHUNK);
        AscendC::DataCopyPad(idxUb, idxGm[static_cast<uint64_t>(b) * K], kCp, iPad);
        AscendC::DataCopyPad(prUb, prGm[static_cast<uint64_t>(b) * K], kCp, fPad);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        AscendC::Cast(accF32, rowBf16, AscendC::RoundMode::CAST_NONE, CHUNK);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t k = 0; k < K; ++k) {
            int32_t r = idxUb.GetValue(k);
            if (r >= 0 && static_cast<uint32_t>(r) < M) {
                float w = prUb.GetValue(k);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(rowBf16, yeGm[static_cast<uint64_t>(r) * H + h_off], CHUNK);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(rowF32, rowBf16, AscendC::RoundMode::CAST_NONE, CHUNK);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Axpy(accF32, rowF32, w, CHUNK);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        AscendC::Cast(rowBf16, accF32, AscendC::RoundMode::CAST_RINT, CHUNK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outGm[static_cast<uint64_t>(b) * H + h_off], rowBf16, CHUNK);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// Kernel 3: hc_pre_mix_fused
// ============================================================================
extern "C" __global__ __aicore__ void hc_pre_mix_fused_kernel(
    GM_ADDR normed, GM_ADDR up_out, GM_ADDR inj_logits, GM_ADDR mixed_out, GM_ADDR inj_out,
    uint32_t B, uint32_t H, uint32_t do_inj)
{
    uint32_t cid = AscendC::GetBlockIdx();
    uint32_t ncores = AscendC::GetBlockNum();
    constexpr uint32_t CHUNK = 640;
    uint32_t n_chunks = H / CHUNK;
    uint32_t total = B * n_chunks;
    if (cid >= total) return;

    AscendC::GlobalTensor<bfloat16_t> normGm, upGm, injInGm, mixGm, injOutGm;
    normGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normed));
    upGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(up_out));
    mixGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mixed_out));
    if (do_inj) {
        injInGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inj_logits));
        injOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inj_out));
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 20 * 1024);
    uint32_t off = 0;

    auto accF32  = UbAllocD<float>(ub, CHUNK, off);
    auto nF32    = UbAllocD<float>(ub, CHUNK, off);
    auto uF32    = UbAllocD<float>(ub, CHUNK, off);
    auto nBf16   = UbAllocD<bfloat16_t>(ub, CHUNK, off);
    auto uBf16   = UbAllocD<bfloat16_t>(ub, CHUNK, off);
    auto injBf16 = UbAllocD<bfloat16_t>(ub, 32, off);
    auto injF32  = UbAllocD<float>(ub, 32, off);

    for (uint32_t task = cid; task < total; task += ncores) {
        uint32_t b = task / n_chunks;
        uint32_t ch = task % n_chunks;
        uint32_t h_off = ch * CHUNK;

        AscendC::Duplicate(accF32, 0.0f, CHUNK);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t c = 0; c < 4; ++c) {
            uint64_t base = (static_cast<uint64_t>(b) * 4 + c) * H + h_off;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(nBf16, normGm[base], CHUNK);
            AscendC::DataCopy(uBf16, upGm[base], CHUNK);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Cast(nF32, nBf16, AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::Cast(uF32, uBf16, AscendC::RoundMode::CAST_NONE, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(uF32, uF32, -1.0f, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(uF32, uF32, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(uF32, uF32, 1.0f, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Div(nF32, nF32, uF32, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accF32, accF32, nF32, CHUNK);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Muls(accF32, accF32, 0.25f, CHUNK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(nBf16, accF32, AscendC::RoundMode::CAST_RINT, CHUNK);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(mixGm[static_cast<uint64_t>(b) * H + h_off], nBf16, CHUNK);

        if (do_inj && ch == 0) {
            AscendC::DataCopyExtParams iCp{1, static_cast<uint32_t>(4 * sizeof(bfloat16_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<bfloat16_t> iPad{false, 0, 0, 0};
            AscendC::DataCopyPad(injBf16, injInGm[static_cast<uint64_t>(b) * 4], iCp, iPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::Cast(injF32, injBf16, AscendC::RoundMode::CAST_NONE, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(injF32, injF32, -1.0f, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(injF32, injF32, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(injF32, injF32, 1.0f, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Duplicate(uF32, 2.0f, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Div(injF32, uF32, injF32, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(injBf16, injF32, AscendC::RoundMode::CAST_RINT, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopyPad(injOutGm[static_cast<uint64_t>(b) * 4], injBf16, iCp);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// Kernel 4: hc_post_add_norm_fused
// ============================================================================
extern "C" __global__ __aicore__ void hc_post_add_norm_fused_kernel(
    GM_ADDR hyper_in, GM_ADDR x_out, GM_ADDR inj, GM_ADDR norm_w,
    GM_ADDR hyper_out, GM_ADDR normed_out,
    uint32_t B, uint32_t H, float eps)
{
    uint32_t cid = AscendC::GetBlockIdx();
    uint32_t ncores = AscendC::GetBlockNum();
    uint32_t total = B * 4;
    if (cid >= total) return;

    constexpr uint32_t HD = 2560;
    AscendC::GlobalTensor<bfloat16_t> hinGm, xGm, injGm, nwGm, houtGm, noutGm;
    hinGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hyper_in));
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_out));
    injGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inj));
    nwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w));
    houtGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hyper_out));
    noutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normed_out));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 64 * 1024);
    uint32_t off = 0;

    auto hF32   = UbAllocD<float>(ub, HD, off);
    auto xF32   = UbAllocD<float>(ub, HD, off);
    auto wF32   = UbAllocD<float>(ub, HD, off);
    auto hBf16  = UbAllocD<bfloat16_t>(ub, HD, off);
    auto xBf16  = UbAllocD<bfloat16_t>(ub, HD, off);
    auto wBf16  = UbAllocD<bfloat16_t>(ub, HD, off);
    auto redUb  = UbAllocD<float>(ub, 64, off);
    auto injBf  = UbAllocD<bfloat16_t>(ub, 16, off);
    auto injF32 = UbAllocD<float>(ub, 16, off);

    AscendC::DataCopyExtParams iCp{1, static_cast<uint32_t>(4 * sizeof(bfloat16_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> iPad{false, 0, 0, 0};

    for (uint32_t task = cid; task < total; task += ncores) {
        uint32_t b = task / 4;
        uint32_t c = task % 4;
        uint64_t hc_off = static_cast<uint64_t>(task) * HD;

        AscendC::DataCopy(hBf16, hinGm[hc_off], HD);
        AscendC::DataCopy(xBf16, xGm[static_cast<uint64_t>(b) * HD], HD);
        AscendC::DataCopy(wBf16, nwGm[static_cast<uint64_t>(c) * HD], HD);
        AscendC::DataCopyPad(injBf, injGm[static_cast<uint64_t>(b) * 4], iCp, iPad);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(hF32, hBf16, AscendC::RoundMode::CAST_NONE, HD);
        AscendC::Cast(xF32, xBf16, AscendC::RoundMode::CAST_NONE, HD);
        AscendC::Cast(wF32, wBf16, AscendC::RoundMode::CAST_NONE, HD);
        AscendC::Cast(injF32, injBf, AscendC::RoundMode::CAST_NONE, 8);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float s_inj = injF32.GetValue(c);

        AscendC::Axpy(hF32, xF32, s_inj, HD);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(hBf16, hF32, AscendC::RoundMode::CAST_RINT, HD);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(houtGm[hc_off], hBf16, HD);

        AscendC::Mul(xF32, hF32, hF32, HD);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(redUb, xF32, 64, 40, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float sum_sq = 0.0f;
        for (uint32_t i = 0; i < 40; ++i) sum_sq += redUb.GetValue(i);
        redUb.SetValue(0, sum_sq * (1.0f / 2560.0f) + eps);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Sqrt(redUb[8], redUb[0], 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float inv_rms = 1.0f / redUb.GetValue(8);

        AscendC::Muls(hF32, hF32, inv_rms, HD);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(hF32, hF32, wF32, HD);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xBf16, hF32, AscendC::RoundMode::CAST_RINT, HD);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopy(noutGm[hc_off], xBf16, HD);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

void gdn_conv1d_silu_decode_do(
    uint32_t blockDim, void* stream,
    uint8_t* proj, uint8_t* conv_state, uint8_t* conv_w, uint8_t* qkv_out,
    uint32_t B, uint32_t conv_dim, uint32_t proj_dim)
{
    gdn_conv1d_silu_decode_kernel<<<blockDim, nullptr, stream>>>(
        proj, conv_state, conv_w, qkv_out, B, conv_dim, proj_dim);
}

void gdn_recurrent_norm_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* qkv_in, uint8_t* proj, uint8_t* A_log, uint8_t* dt_bias,
    uint8_t* norm_w, uint8_t* rec_state, uint8_t* out_gm,
    uint32_t B, uint32_t Hk, uint32_t Hv, uint32_t D, float eps)
{
    gdn_recurrent_norm_fused_kernel<<<blockDim, nullptr, stream>>>(
        qkv_in, proj, A_log, dt_bias, norm_w, rec_state, out_gm, B, Hk, Hv, D, eps);
}

void moe_unpermute_add_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* ye, uint8_t* row_idx, uint8_t* probs, uint8_t* shared_out, uint8_t* out_gm,
    uint32_t B, uint32_t K, uint32_t H, uint32_t M)
{
    moe_unpermute_add_fused_kernel<<<blockDim, nullptr, stream>>>(
        ye, row_idx, probs, shared_out, out_gm, B, K, H, M);
}

void hc_pre_mix_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* normed, uint8_t* up_out, uint8_t* inj_logits, uint8_t* mixed_out, uint8_t* inj_out,
    uint32_t B, uint32_t H, uint32_t do_inj)
{
    hc_pre_mix_fused_kernel<<<blockDim, nullptr, stream>>>(
        normed, up_out, inj_logits, mixed_out, inj_out, B, H, do_inj);
}

void hc_post_add_norm_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* hyper_in, uint8_t* x_out, uint8_t* inj, uint8_t* norm_w,
    uint8_t* hyper_out, uint8_t* normed_out,
    uint32_t B, uint32_t H, float eps)
{
    hc_post_add_norm_fused_kernel<<<blockDim, nullptr, stream>>>(
        hyper_in, x_out, inj, norm_w, hyper_out, normed_out, B, H, eps);
}


extern "C" __global__ __aicore__ void moe_route_stage1_kernel(
    GM_ADDR router_logits, GM_ADDR topk_ids_pad, GM_ADDR topk_w_out,
    uint32_t B, uint32_t E_tot, uint32_t K, uint32_t rl_stride)
{
    uint32_t b = AscendC::GetBlockIdx();
    constexpr uint32_t MAX_B = 16;
    constexpr uint32_t MAX_E = 512;
    constexpr uint32_t MAX_K = 16;
    if (b >= B || B > MAX_B || E_tot != MAX_E || K > MAX_K) return;

    AscendC::GlobalTensor<bfloat16_t> rlGm;
    AscendC::GlobalTensor<int32_t> idsGm;
    AscendC::GlobalTensor<float> twGm;
    rlGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(router_logits));
    idsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_pad));
    twGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_out));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);
    uint32_t off = 0;

    auto rlBf   = UbAllocD<bfloat16_t>(ub, MAX_E, off);
    auto rlF32  = UbAllocD<float>(ub, MAX_E, off);
    auto workUb = UbAllocD<float>(ub, MAX_E, off);
    auto redUb  = UbAllocD<float>(ub, 64, off);
    auto idsUb  = UbAllocD<int32_t>(ub, 16, off);
    auto twUb   = UbAllocD<float>(ub, 16, off);

    uint64_t rl_off = static_cast<uint64_t>(b) * rl_stride;
    if ((rl_stride & 15u) == 0u) {
        AscendC::DataCopy(rlBf, rlGm[rl_off], MAX_E);
    } else {
        AscendC::DataCopyExtParams rlCp{1, static_cast<uint32_t>(MAX_E * sizeof(bfloat16_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<bfloat16_t> pad0{false, 0, 0, 0};
        AscendC::DataCopyPad(rlBf, rlGm[rl_off], rlCp, pad0);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    AscendC::Cast(rlF32, rlBf, AscendC::RoundMode::CAST_NONE, MAX_E);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::ReduceMax<float>(redUb, rlF32, workUb, MAX_E, false);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    float max_v = redUb.GetValue(0);

    AscendC::Adds(rlF32, rlF32, -max_v, MAX_E);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(rlF32, rlF32, MAX_E);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ReduceSum<float>(redUb, rlF32, workUb, MAX_E);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    float inv_sum = 1.0f / redUb.GetValue(0);
    AscendC::Muls(rlF32, rlF32, inv_sum, MAX_E);
    AscendC::PipeBarrier<PIPE_V>();

    float w_sum = 0.0f;
    float w_tmp[MAX_K];
    for (uint32_t k = 0; k < K; ++k) {
        AscendC::ReduceMax<float>(redUb, rlF32, workUb, MAX_E, true);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float mv = redUb.GetValue(0);
        float idx_bits = redUb.GetValue(1);
        int32_t mi = *reinterpret_cast<int32_t*>(&idx_bits);
        if (mi < 0 || mi >= static_cast<int32_t>(MAX_E)) mi = 0;
        w_tmp[k] = mv;
        w_sum += mv;
        idsUb.SetValue(k, mi);
        rlF32.SetValue(mi, -1.0f);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    }
    float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
    for (uint32_t k = 0; k < K; ++k) {
        twUb.SetValue(k, w_tmp[k] * inv_w);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

    AscendC::DataCopy(idsGm[static_cast<uint64_t>(b) * 16], idsUb, 16);
    AscendC::DataCopyExtParams twCp{1, static_cast<uint32_t>(K * sizeof(float)), 0, 0, 0};
    AscendC::DataCopyPad(twGm[static_cast<uint64_t>(b) * K], twUb, twCp);
}

extern "C" __global__ __aicore__ void moe_route_stage2_kernel(
    GM_ADDR topk_ids_pad, GM_ADDR x_in, GM_ADDR exp_x_out,
    GM_ADDR row_idx_out, GM_ADDR group_list_out,
    uint32_t B, uint32_t K, uint32_t H, uint32_t e0, uint32_t e1)
{
    uint32_t b = AscendC::GetBlockIdx();
    constexpr uint32_t MAX_B = 16;
    constexpr uint32_t MAX_ELOC = 64;
    constexpr uint32_t MAX_K = 16;
    constexpr uint32_t HD = 2560;
    if (b >= B || B > MAX_B || K > MAX_K || H != HD || (e1 - e0) != MAX_ELOC) return;

    AscendC::GlobalTensor<int32_t> idsGm, ridxGm;
    AscendC::GlobalTensor<bfloat16_t> xGm, exGm;
    AscendC::GlobalTensor<int64_t> glGm;
    idsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_pad));
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_in));
    exGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(exp_x_out));
    ridxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(row_idx_out));
    glGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(group_list_out));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);
    uint32_t off = 0;

    auto idsUb  = UbAllocD<int32_t>(ub, MAX_B * 16, off);
    auto xRowBf = UbAllocD<bfloat16_t>(ub, HD, off);
    auto ridxUb = UbAllocD<int32_t>(ub, MAX_B * MAX_K, off);
    auto glUb   = UbAllocD<int64_t>(ub, MAX_ELOC, off);

    // Load all B*16 topk_ids (512B for B=8) AND this core's x_in[b, 2560] (5KB) in parallel!
    AscendC::DataCopy(idsUb, idsGm[0], B * 16);
    AscendC::DataCopy(xRowBf, xGm[static_cast<uint64_t>(b) * HD], HD);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    int32_t cnt[MAX_ELOC];
    int32_t prefix[MAX_ELOC];
    for (uint32_t e = 0; e < MAX_ELOC; ++e) cnt[e] = 0;

    for (uint32_t b2 = 0; b2 < B; ++b2) {
        for (uint32_t k = 0; k < K; ++k) {
            int32_t mi = idsUb.GetValue(b2 * 16 + k);
            if (mi >= static_cast<int32_t>(e0) && mi < static_cast<int32_t>(e1)) {
                cnt[mi - static_cast<int32_t>(e0)] += 1;
            }
        }
    }
    int32_t acc = 0;
    for (uint32_t e = 0; e < MAX_ELOC; ++e) {
        prefix[e] = acc;
        acc += cnt[e];
        if (b == 0) {
            glUb.SetValue(e, static_cast<int64_t>(cnt[e]));
        }
    }

    int32_t my_slots[MAX_K];
    for (uint32_t b2 = 0; b2 < B; ++b2) {
        for (uint32_t k = 0; k < K; ++k) {
            int32_t mi = idsUb.GetValue(b2 * 16 + k);
            int32_t slot = -1;
            if (mi >= static_cast<int32_t>(e0) && mi < static_cast<int32_t>(e1)) {
                slot = prefix[mi - static_cast<int32_t>(e0)]++;
            }
            if (b == 0) {
                ridxUb.SetValue(b2 * K + k, slot);
            }
            if (b2 == b) {
                my_slots[k] = slot;
            }
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    if (b == 0) {
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopy(glGm[0], glUb, MAX_ELOC);
        AscendC::DataCopyExtParams rCp{1, static_cast<uint32_t>(B * K * sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPad(ridxGm[0], ridxUb, rCp);
    }

    for (uint32_t k = 0; k < K; ++k) {
        int32_t slot = my_slots[k];
        if (slot >= 0) {
            AscendC::DataCopy(exGm[static_cast<uint64_t>(slot) * HD], xRowBf, HD);
        }
    }
}

void moe_route_local_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* router_logits, uint8_t* x_in, uint8_t* exp_x_out,
    uint8_t* row_idx_out, uint8_t* topk_w_out, uint8_t* group_list_out,
    uint8_t* topk_ids_pad,
    uint32_t B, uint32_t E_tot, uint32_t K, uint32_t H, uint32_t e0, uint32_t e1, uint32_t rl_stride)
{
    uint32_t bd = (B > 0) ? B : 1u;
    moe_route_stage1_kernel<<<bd, nullptr, stream>>>(
        router_logits, topk_ids_pad, topk_w_out, B, E_tot, K, rl_stride);
    moe_route_stage2_kernel<<<bd, nullptr, stream>>>(
        topk_ids_pad, x_in, exp_x_out, row_idx_out, group_list_out, B, K, H, e0, e1);
}


// ============================================================================
// Kernel 9: moe_unpermute_add_gated_fused
// Fuses sigmoid(gate_src[b, gate_col]) * shared_out[b] + sum_k(probs[b,k] * ye[row_idx[b,k]])
// Eliminates 96 kernel launches/step (sigmoid + mul x 48L) with zero-copy gate_src!
// UB Budget: ~16 KB << 192 KB.
// ============================================================================
extern "C" __global__ __aicore__ void moe_unpermute_add_gated_fused_kernel(
    GM_ADDR ye, GM_ADDR row_idx, GM_ADDR probs, GM_ADDR shared_out, GM_ADDR gate_src, GM_ADDR out_gm,
    uint32_t B, uint32_t K, uint32_t H, uint32_t M, uint32_t gate_stride, uint32_t gate_col)
{
    uint32_t cid = AscendC::GetBlockIdx();
    uint32_t ncores = AscendC::GetBlockNum();
    constexpr uint32_t CHUNK = 640;
    uint32_t n_chunks = H / CHUNK;
    uint32_t total = B * n_chunks;
    if (cid >= total) return;

    AscendC::GlobalTensor<bfloat16_t> yeGm, shGm, gGm, outGm;
    AscendC::GlobalTensor<int32_t> idxGm;
    AscendC::GlobalTensor<float> prGm;
    yeGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ye));
    idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(row_idx));
    prGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(probs));
    shGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_out));
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_src));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);
    uint32_t off = 0;

    auto accF32  = UbAllocD<float>(ub, CHUNK, off);
    auto rowF32  = UbAllocD<float>(ub, CHUNK, off);
    auto rowBf16 = UbAllocD<bfloat16_t>(ub, CHUNK, off);
    auto idxUb   = UbAllocD<int32_t>(ub, 32, off);
    auto prUb    = UbAllocD<float>(ub, 32, off);
    auto gBfUb   = UbAllocD<bfloat16_t>(ub, 16, off);
    auto gF32Ub  = UbAllocD<float>(ub, 16, off);

    AscendC::DataCopyExtParams kCp{1, static_cast<uint32_t>(K * sizeof(int32_t)), 0, 0, 0};
    AscendC::DataCopyExtParams gCp{1, static_cast<uint32_t>(sizeof(bfloat16_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> iPad{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> fPad{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> bPad{false, 0, 0, 0};

    for (uint32_t task = cid; task < total; task += ncores) {
        uint32_t b = task / n_chunks;
        uint32_t ch = task % n_chunks;
        uint32_t h_off = ch * CHUNK;

        AscendC::DataCopy(rowBf16, shGm[static_cast<uint64_t>(b) * H + h_off], CHUNK);
        AscendC::DataCopyPad(idxUb, idxGm[static_cast<uint64_t>(b) * K], kCp, iPad);
        AscendC::DataCopyPad(prUb, prGm[static_cast<uint64_t>(b) * K], kCp, fPad);
        AscendC::DataCopyPad(gBfUb, gGm[static_cast<uint64_t>(b) * gate_stride + gate_col], gCp, bPad);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        // Compute sigmoid(g) in FP32
        AscendC::Cast(gF32Ub, gBfUb, AscendC::RoundMode::CAST_NONE, 8);
        AscendC::Cast(accF32, rowBf16, AscendC::RoundMode::CAST_NONE, CHUNK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(gF32Ub, gF32Ub, -1.0f, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(gF32Ub, gF32Ub, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float sg = 1.0f / (1.0f + gF32Ub.GetValue(0));
        AscendC::Muls(accF32, accF32, sg, CHUNK);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t k = 0; k < K; ++k) {
            int32_t r = idxUb.GetValue(k);
            if (r >= 0 && static_cast<uint32_t>(r) < M) {
                float w = prUb.GetValue(k);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(rowBf16, yeGm[static_cast<uint64_t>(r) * H + h_off], CHUNK);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(rowF32, rowBf16, AscendC::RoundMode::CAST_NONE, CHUNK);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Axpy(accF32, rowF32, w, CHUNK);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        AscendC::Cast(rowBf16, accF32, AscendC::RoundMode::CAST_RINT, CHUNK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outGm[static_cast<uint64_t>(b) * H + h_off], rowBf16, CHUNK);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

void moe_unpermute_add_gated_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* ye, uint8_t* row_idx, uint8_t* probs, uint8_t* shared_out, uint8_t* gate_src, uint8_t* out_gm,
    uint32_t B, uint32_t K, uint32_t H, uint32_t M, uint32_t gate_stride, uint32_t gate_col)
{
    moe_unpermute_add_gated_fused_kernel<<<blockDim, nullptr, stream>>>(
        ye, row_idx, probs, shared_out, gate_src, out_gm, B, K, H, M, gate_stride, gate_col);
}
