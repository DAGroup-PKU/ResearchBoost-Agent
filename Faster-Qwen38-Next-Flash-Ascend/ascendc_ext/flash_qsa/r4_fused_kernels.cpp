#include "kernel_operator.h"

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAllocR4(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

// ============================================================================
// R4-1: hc_silu_slice_fused
// Reads proj [B, 324] BF16, outputs silu(proj[:, :320]) [B, 320] BF16 (contiguous!).
// Eliminates strided slice + non-contiguous F.silu across 96 HC calls!
// Grid: blockDim = B (8 cores). UB: ~8 KB.
// ============================================================================
extern "C" __global__ __aicore__ void hc_silu_slice_fused_kernel(
    GM_ADDR proj, GM_ADDR out_gm, uint32_t B)
{
    uint32_t b = AscendC::GetBlockIdx();
    if (b >= B) return;
    constexpr uint32_t IN_D = 324;
    constexpr uint32_t OUT_D = 320;

    AscendC::GlobalTensor<bfloat16_t> pGm, oGm;
    pGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(proj));
    oGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 8 * 1024);
    uint32_t off = 0;
    auto xBf  = UbAllocR4<bfloat16_t>(ub, OUT_D, off);
    auto xF32 = UbAllocR4<float>(ub, OUT_D, off);
    auto tF32 = UbAllocR4<float>(ub, OUT_D, off);

    AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(OUT_D * sizeof(bfloat16_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
    AscendC::DataCopyPad(xBf, pGm[static_cast<uint64_t>(b) * IN_D], cp, pad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    AscendC::Cast(xF32, xBf, AscendC::RoundMode::CAST_NONE, OUT_D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(tF32, xF32, -1.0f, OUT_D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(tF32, tF32, OUT_D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tF32, tF32, 1.0f, OUT_D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(xF32, xF32, tF32, OUT_D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(xBf, xF32, AscendC::RoundMode::CAST_RINT, OUT_D);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(oGm[static_cast<uint64_t>(b) * OUT_D], xBf, OUT_D);
}

// ============================================================================
// R4-2: hc_pre_mix_from_proj_fused
// Same as hc_pre_mix_fused, but reads inj_logits directly from proj [B, 324] at offset 320!
// Eliminates 96 strided .contiguous() copy kernels!
// Grid: blockDim = B * 4 (32 cores). UB: ~20 KB.
// ============================================================================
extern "C" __global__ __aicore__ void hc_pre_mix_from_proj_fused_kernel(
    GM_ADDR normed, GM_ADDR up_out, GM_ADDR proj, GM_ADDR mixed_out, GM_ADDR inj_out,
    uint32_t B, uint32_t H)
{
    uint32_t cid = AscendC::GetBlockIdx();
    uint32_t ncores = AscendC::GetBlockNum();
    constexpr uint32_t CHUNK = 640;
    uint32_t n_chunks = H / CHUNK;
    uint32_t total = B * n_chunks;
    if (cid >= total) return;

    AscendC::GlobalTensor<bfloat16_t> normGm, upGm, projGm, mixGm, injOutGm;
    normGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normed));
    upGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(up_out));
    projGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(proj));
    mixGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mixed_out));
    injOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inj_out));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 20 * 1024);
    uint32_t off = 0;

    auto accF32  = UbAllocR4<float>(ub, CHUNK, off);
    auto nF32    = UbAllocR4<float>(ub, CHUNK, off);
    auto uF32    = UbAllocR4<float>(ub, CHUNK, off);
    auto nBf16   = UbAllocR4<bfloat16_t>(ub, CHUNK, off);
    auto uBf16   = UbAllocR4<bfloat16_t>(ub, CHUNK, off);
    auto injBf16 = UbAllocR4<bfloat16_t>(ub, 32, off);
    auto injF32  = UbAllocR4<float>(ub, 32, off);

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

        if (ch == 0) {
            AscendC::DataCopyExtParams iCp{1, static_cast<uint32_t>(4 * sizeof(bfloat16_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<bfloat16_t> iPad{false, 0, 0, 0};
            AscendC::DataCopyPad(injBf16, projGm[static_cast<uint64_t>(b) * 324 + 320], iCp, iPad);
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
// R4-3: qsa_out_gate_fused
// Fuses attn_out [B, 3, 1, 256] (already contiguous [B, 768]!) * sigmoid(gate [B, 1, 768]) -> [B, 1, 768] BF16!
// Grid: blockDim = B (8 cores). UB: ~12 KB.
// ============================================================================
extern "C" __global__ __aicore__ void qsa_out_gate_fused_kernel(
    GM_ADDR attn_out, GM_ADDR gate, GM_ADDR out_gm, uint32_t B)
{
    uint32_t b = AscendC::GetBlockIdx();
    if (b >= B) return;
    constexpr uint32_t D = 768;
    AscendC::GlobalTensor<bfloat16_t> aGm, gGm, oGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(attn_out));
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate));
    oGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);
    uint32_t off = 0;
    auto aBf  = UbAllocR4<bfloat16_t>(ub, D, off);
    auto gBf  = UbAllocR4<bfloat16_t>(ub, D, off);
    auto aF32 = UbAllocR4<float>(ub, D, off);
    auto gF32 = UbAllocR4<float>(ub, D, off);

    uint64_t base = static_cast<uint64_t>(b) * D;
    AscendC::DataCopy(aBf, aGm[base], D);
    AscendC::DataCopy(gBf, gGm[base], D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(aF32, aBf, AscendC::RoundMode::CAST_NONE, D);
    AscendC::Cast(gF32, gBf, AscendC::RoundMode::CAST_NONE, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(gF32, gF32, -1.0f, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(gF32, gF32, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(gF32, gF32, 1.0f, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(aF32, aF32, gF32, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(aBf, aF32, AscendC::RoundMode::CAST_RINT, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(oGm[base], aBf, D);
}

// ============================================================================
// R4-4: gdn_decode_single_kernel
// SINGLE-KERNEL GDN decode using tap-major per-hv conv_state [B, Hv, 3, 4, 128]
// and conv_w [Hv, 3, 4, 128]!
// Zero race conditions, 100% vectorized conv1d (7 vector ops!), 4x-unrolled recurrence,
// 1 kernel launch instead of 2 across all 36 GDN layers!
// Grid: blockDim = B * Hv (48 cores for B=8, Hv=6). UB: ~96 KB << 192 KB.
// ============================================================================
extern "C" __global__ __aicore__ void gdn_decode_single_kernel(
    GM_ADDR proj,       // [B, 2060] BF16
    GM_ADDR conv_state, // [B, Hv, 3, 4, 128] BF16 (in-place updated!)
    GM_ADDR conv_w,     // [Hv, 3, 4, 128] BF16
    GM_ADDR A_log,      // [6] BF16
    GM_ADDR dt_bias,    // [6] BF16
    GM_ADDR norm_w,     // [128] BF16
    GM_ADDR rec_state,  // [B, 6, 128, 128] FP32 (in-place updated!)
    GM_ADDR out_gm,     // [B, 768] BF16
    uint32_t B, uint32_t Hk, uint32_t Hv, float eps)
{
    uint32_t cid = AscendC::GetBlockIdx();
    uint32_t total = B * Hv;
    if (cid >= total) return;

    constexpr uint32_t DIM = 128;
    uint32_t b = cid / Hv;
    uint32_t hv = cid % Hv;
    uint32_t rep = Hv / Hk;
    uint32_t hk = hv / rep;
    uint32_t key_dim = Hk * DIM;     // 256
    uint32_t val_dim = Hv * DIM;     // 768
    uint32_t conv_dim = 2 * key_dim + val_dim; // 1280
    uint32_t proj_dim = conv_dim + val_dim + 2 * Hv; // 2060

    AscendC::GlobalTensor<bfloat16_t> projGm, csGm, cwGm, alogGm, dtbGm, nwGm, outGm;
    AscendC::GlobalTensor<float> stGm;
    projGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(proj));
    csGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_state));
    cwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_w));
    alogGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(A_log));
    dtbGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dt_bias));
    nwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w));
    stGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec_state));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 108 * 1024);
    uint32_t off = 0;

    auto stUb     = UbAllocR4<float>(ub, DIM * DIM, off);     // 65536 B
    auto csBf     = UbAllocR4<bfloat16_t>(ub, 3 * 4 * DIM, off); // 3072 B
    auto cwBf     = UbAllocR4<bfloat16_t>(ub, 3 * 4 * DIM, off); // 3072 B
    auto newBf    = UbAllocR4<bfloat16_t>(ub, 3 * DIM, off);     // 768 B
    auto csF32    = UbAllocR4<float>(ub, 3 * 4 * DIM, off);      // 6144 B
    auto cwF32    = UbAllocR4<float>(ub, 3 * 4 * DIM, off);      // 6144 B
    auto qkvF32   = UbAllocR4<float>(ub, 3 * DIM, off);          // 1536 B
    auto tmp384   = UbAllocR4<float>(ub, 3 * DIM, off);          // 1536 B
    auto zBf      = UbAllocR4<bfloat16_t>(ub, DIM, off);
    auto nwBf     = UbAllocR4<bfloat16_t>(ub, DIM, off);
    auto zUb      = UbAllocR4<float>(ub, DIM, off);
    auto nwUb     = UbAllocR4<float>(ub, DIM, off);
    auto kvMemUb  = UbAllocR4<float>(ub, DIM, off);
    auto kvMem1   = UbAllocR4<float>(ub, DIM, off);
    auto kvMem2   = UbAllocR4<float>(ub, DIM, off);
    auto kvMem3   = UbAllocR4<float>(ub, DIM, off);
    auto deltaUb  = UbAllocR4<float>(ub, DIM, off);
    auto outUb    = UbAllocR4<float>(ub, DIM, off);
    auto out1     = UbAllocR4<float>(ub, DIM, off);
    auto out2     = UbAllocR4<float>(ub, DIM, off);
    auto out3     = UbAllocR4<float>(ub, DIM, off);
    auto redUb    = UbAllocR4<float>(ub, 64, off);
    auto smallBf  = UbAllocR4<bfloat16_t>(ub, 64, off);
    auto smallF32 = UbAllocR4<float>(ub, 64, off);
    // Total off ~= 95 KB << 108 KB << 192 KB!

    uint64_t p_base  = static_cast<uint64_t>(b) * proj_dim;
    uint64_t cs_base = static_cast<uint64_t>(cid) * 3 * 4 * DIM;
    uint64_t cw_base = static_cast<uint64_t>(hv) * 3 * 4 * DIM;
    uint64_t st_base = static_cast<uint64_t>(cid) * DIM * DIM;

    AscendC::DataCopyExtParams dCp{1, static_cast<uint32_t>(DIM * sizeof(bfloat16_t)), 0, 0, 0};
    AscendC::DataCopyExtParams baCp{1, static_cast<uint32_t>(2 * Hv * sizeof(bfloat16_t)), 0, 0, 0};
    AscendC::DataCopyExtParams hdCp{1, static_cast<uint32_t>(Hv * sizeof(bfloat16_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> pad0{false, 0, 0, 0};

    // Issue ALL HBM loads up front in parallel!
    AscendC::DataCopy(csBf, csGm[cs_base], 3 * 4 * DIM);
    AscendC::DataCopy(cwBf, cwGm[cw_base], 3 * 4 * DIM);
    AscendC::DataCopyPad(newBf[0 * DIM], projGm[p_base + hk * DIM], dCp, pad0);
    AscendC::DataCopyPad(newBf[1 * DIM], projGm[p_base + key_dim + hk * DIM], dCp, pad0);
    AscendC::DataCopyPad(newBf[2 * DIM], projGm[p_base + 2 * key_dim + hv * DIM], dCp, pad0);
    AscendC::DataCopyPad(zBf, projGm[p_base + conv_dim + hv * DIM], dCp, pad0);
    AscendC::DataCopyPad(smallBf[0], projGm[p_base + conv_dim + val_dim], baCp, pad0);
    AscendC::DataCopyPad(smallBf[16], alogGm[0], hdCp, pad0);
    AscendC::DataCopyPad(smallBf[32], dtbGm[0], hdCp, pad0);
    AscendC::DataCopy(nwBf, nwGm[0], DIM);
    AscendC::DataCopy(stUb, stGm[st_base], DIM * DIM);

    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    // Vectorized conv_state shift: for each of 3 (q,k,v), taps [0,1,2] <- [1,2,3], tap [3] <- newBf!
    AscendC::Cast(csF32, csBf, AscendC::RoundMode::CAST_NONE, 3 * 4 * DIM);
    AscendC::Cast(cwF32, cwBf, AscendC::RoundMode::CAST_NONE, 3 * 4 * DIM);
    AscendC::Cast(qkvF32, newBf, AscendC::RoundMode::CAST_NONE, 3 * DIM);
    AscendC::Cast(zUb, zBf, AscendC::RoundMode::CAST_NONE, DIM);
    AscendC::Cast(nwUb, nwBf, AscendC::RoundMode::CAST_NONE, DIM);
    AscendC::Cast(smallF32, smallBf, AscendC::RoundMode::CAST_NONE, 48);
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t p = 0; p < 3; ++p) {
        uint32_t pb = p * 4 * DIM;
        AscendC::Adds(csF32[pb + 0 * DIM], csF32[pb + 1 * DIM], 0.0f, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(csF32[pb + 1 * DIM], csF32[pb + 2 * DIM], 0.0f, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(csF32[pb + 2 * DIM], csF32[pb + 3 * DIM], 0.0f, DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(csF32[pb + 3 * DIM], qkvF32[p * DIM], 0.0f, DIM);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(csBf, csF32, AscendC::RoundMode::CAST_RINT, 3 * 4 * DIM);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(csGm[cs_base], csBf, 3 * 4 * DIM);

    // Vectorized depthwise conv1d + SiLU for all 3 (q, k, v) simultaneously!
    AscendC::Mul(csF32, csF32, cwF32, 3 * 4 * DIM);
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t p = 0; p < 3; ++p) {
        uint32_t pb = p * 4 * DIM;
        AscendC::Add(qkvF32[p * DIM], csF32[pb + 0 * DIM], csF32[pb + 1 * DIM], DIM);
        AscendC::Add(tmp384[p * DIM], csF32[pb + 2 * DIM], csF32[pb + 3 * DIM], DIM);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(qkvF32, qkvF32, tmp384, 3 * DIM);
    AscendC::PipeBarrier<PIPE_V>();
    // SiLU on all 384 floats at once!
    AscendC::Muls(tmp384, qkvF32, -1.0f, 3 * DIM);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(tmp384, tmp384, 3 * DIM);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp384, tmp384, 1.0f, 3 * DIM);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(qkvF32, qkvF32, tmp384, 3 * DIM);
    AscendC::PipeBarrier<PIPE_V>();

    auto qUb = qkvF32[0 * DIM];
    auto kUb = qkvF32[1 * DIM];
    auto vUb = qkvF32[2 * DIM];

    // L2Norm(q) & L2Norm(k)
    AscendC::Mul(tmp384, qkvF32, qkvF32, 2 * DIM);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(redUb[0], tmp384, 64, 4, 1, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    float q_sq = redUb.GetValue(0) + redUb.GetValue(1) + 1.0e-6f;
    float k_sq = redUb.GetValue(2) + redUb.GetValue(3) + 1.0e-6f;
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

    float k_reg[DIM], q_reg[DIM];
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

    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::DataCopy(stGm[st_base], stUb, DIM * DIM);

    // RMSNorm(outUb, nwUb, eps) * sigmoid(zUb)
    AscendC::Mul(tmp384, outUb, outUb, DIM);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(redUb[0], tmp384, 64, 2, 1, 1, 8);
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

    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
    AscendC::DataCopy(outGm[static_cast<uint64_t>(b) * val_dim + hv * DIM], zBf, DIM);
}

void hc_silu_slice_fused_do(uint32_t blockDim, void* stream, uint8_t* proj, uint8_t* out_gm, uint32_t B) {
    hc_silu_slice_fused_kernel<<<blockDim, nullptr, stream>>>(proj, out_gm, B);
}
void hc_pre_mix_from_proj_fused_do(uint32_t blockDim, void* stream, uint8_t* normed, uint8_t* up_out, uint8_t* proj, uint8_t* mixed_out, uint8_t* inj_out, uint32_t B, uint32_t H) {
    hc_pre_mix_from_proj_fused_kernel<<<blockDim, nullptr, stream>>>(normed, up_out, proj, mixed_out, inj_out, B, H);
}
void qsa_out_gate_fused_do(uint32_t blockDim, void* stream, uint8_t* attn_out, uint8_t* gate, uint8_t* out_gm, uint32_t B) {
    qsa_out_gate_fused_kernel<<<blockDim, nullptr, stream>>>(attn_out, gate, out_gm, B);
}
void gdn_decode_single_do(uint32_t blockDim, void* stream, uint8_t* proj, uint8_t* conv_state, uint8_t* conv_w, uint8_t* A_log, uint8_t* dt_bias, uint8_t* norm_w, uint8_t* rec_state, uint8_t* out_gm, uint32_t B, uint32_t Hk, uint32_t Hv, float eps) {
    gdn_decode_single_kernel<<<blockDim, nullptr, stream>>>(proj, conv_state, conv_w, A_log, dt_bias, norm_w, rec_state, out_gm, B, Hk, Hv, eps);
}
