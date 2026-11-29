#include "kernel_operator.h"

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAllocQ(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

// Helper: in-place RMSNorm(vec[D], w[D], eps) + partial RoPE(first 64 dims) in FP32 UB
__aicore__ inline void RmsNormAndPartialRope(
    AscendC::LocalTensor<float>& v,      // [D] FP32
    AscendC::LocalTensor<float>& w,      // [D] FP32
    AscendC::LocalTensor<float>& cos64,  // [64] FP32
    AscendC::LocalTensor<float>& sin64,  // [64] FP32
    AscendC::LocalTensor<float>& tmp,    // [D] FP32
    AscendC::LocalTensor<float>& red,    // [64] FP32
    uint32_t D, float eps)
{
    // RMSNorm
    AscendC::Mul(tmp, v, v, D);
    AscendC::PipeBarrier<PIPE_V>();
    uint32_t nrep = D / 64; // 2 for D=128, 4 for D=256
    AscendC::WholeReduceSum(red, tmp, 64, nrep, 1, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    float s = 0.0f;
    for (uint32_t i = 0; i < nrep; ++i) s += red.GetValue(i);
    red.SetValue(0, s / static_cast<float>(static_cast<int32_t>(D)) + eps);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::Sqrt(red[8], red[0], 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    float inv_rms = 1.0f / red.GetValue(8);

    AscendC::Muls(v, v, inv_rms, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(v, v, w, D);
    AscendC::PipeBarrier<PIPE_V>();

    // Partial RoPE on first 64 dims:
    // out[0..31]  = v[0..31]*cos[0..31]  - v[32..63]*sin[0..31]
    // out[32..63] = v[32..63]*cos[32..63] + v[0..31]*sin[32..63]
    // tmp[0..31] = -v[32..63], tmp[32..63] = v[0..31] (rotate_half)
    AscendC::Muls(tmp[0], v[32], -1.0f, 32);
    AscendC::Adds(tmp[32], v[0], 0.0f, 32);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(v[0], v[0], cos64[0], 64);
    AscendC::Mul(tmp[0], tmp[0], sin64[0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(v[0], v[0], tmp[0], 64);
    AscendC::PipeBarrier<PIPE_V>();
}

// ============================================================================
// Kernel 5: qsa_indexer_update_rope_fused
// Replaces 22 PyTorch ops in Qwen4ExpQSAIndexer.forward_decode_static_sparse!
// Inputs:
//   qk [B, 640] BF16 (4*128 q + 128 k)
//   raw_keys [B, max_seq, 128] BF16 (in-place updated at pos)
//   block_keys [B, max_blk, 128] BF16 (in-place updated at pos/4)
//   cos_cache [max_seq, 64] BF16, sin_cache [max_seq, 64] BF16
//   q_norm_w [128] BF16, k_norm_w [128] BF16
//   pos_buf_i32 [1] int32
// Output:
//   q_out [B, 4, 128] BF16 (normed + partial RoPE)
// Grid: blockDim = B (8 cores, 1 batch item per core -> ZERO race on raw_keys/block_keys!).
// UB Budget: ~24 KB (<< 192 KB).
// ============================================================================
extern "C" __global__ __aicore__ void qsa_indexer_update_rope_fused_kernel(
    GM_ADDR qk, GM_ADDR raw_keys, GM_ADDR block_keys,
    GM_ADDR cos_cache, GM_ADDR sin_cache,
    GM_ADDR q_norm_w, GM_ADDR k_norm_w, GM_ADDR pos_buf,
    GM_ADDR q_out,
    uint32_t B, uint32_t max_seq, uint32_t max_blk, uint32_t cr, float eps, uint32_t in_stride)
{
    uint32_t b = AscendC::GetBlockIdx();
    if (b >= B) return;

    constexpr uint32_t D = 128;
    AscendC::GlobalTensor<bfloat16_t> qkGm, rkGm, bkGm, cosGm, sinGm, qwGm, kwGm, qoGm;
    AscendC::GlobalTensor<int32_t> posGm;
    qkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qk));
    rkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(raw_keys));
    bkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(block_keys));
    cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cos_cache));
    sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sin_cache));
    qwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_norm_w));
    kwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_norm_w));
    posGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_buf));
    qoGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_out));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);
    uint32_t off = 0;

    auto posUb   = UbAllocQ<int32_t>(ub, 16, off);
    auto qkBf    = UbAllocQ<bfloat16_t>(ub, 5 * D, off);  // 1280 B
    auto rk4Bf   = UbAllocQ<bfloat16_t>(ub, 4 * D, off);  // 1024 B
    auto rk4F32  = UbAllocQ<float>(ub, 4 * D, off);       // 2048 B
    auto qwBf    = UbAllocQ<bfloat16_t>(ub, D, off);
    auto kwBf    = UbAllocQ<bfloat16_t>(ub, D, off);
    auto qwF32   = UbAllocQ<float>(ub, D, off);
    auto kwF32   = UbAllocQ<float>(ub, D, off);
    auto cosBf   = UbAllocQ<bfloat16_t>(ub, 64, off);
    auto sinBf   = UbAllocQ<bfloat16_t>(ub, 64, off);
    auto bcosBf  = UbAllocQ<bfloat16_t>(ub, 64, off);
    auto bsinBf  = UbAllocQ<bfloat16_t>(ub, 64, off);
    auto cosF32  = UbAllocQ<float>(ub, 64, off);
    auto sinF32  = UbAllocQ<float>(ub, 64, off);
    auto bcosF32 = UbAllocQ<float>(ub, 64, off);
    auto bsinF32 = UbAllocQ<float>(ub, 64, off);
    auto vecF32  = UbAllocQ<float>(ub, D, off);
    auto tmpF32  = UbAllocQ<float>(ub, D, off);
    auto redF32  = UbAllocQ<float>(ub, 64, off);
    auto outBf   = UbAllocQ<bfloat16_t>(ub, 4 * D, off);

    AscendC::DataCopyExtParams pCp{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pPad{false, 0, 0, 0};
    AscendC::DataCopyPad(posUb, posGm[0], pCp, pPad);
    AscendC::DataCopy(qkBf, qkGm[static_cast<uint64_t>(b) * in_stride], 5 * D);
    AscendC::DataCopy(qwBf, qwGm[0], D);
    AscendC::DataCopy(kwBf, kwGm[0], D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    uint32_t pos = static_cast<uint32_t>(posUb.GetValue(0));
    uint32_t blk = pos / cr;
    uint32_t blk_start = blk * cr;
    if (pos >= max_seq || blk >= max_blk) return;

    // 1. Write k_raw (qkBf[4*D..5*D]) into raw_keys[b, pos, :]
    uint64_t rk_base = static_cast<uint64_t>(b) * max_seq * D;
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::DataCopy(rkGm[rk_base + static_cast<uint64_t>(pos) * D], qkBf[4 * D], D);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);

    // 2. Load raw_keys[b, blk_start : blk_start + 4, :] + cos/sin for pos and blk_start
    AscendC::DataCopy(rk4Bf, rkGm[rk_base + static_cast<uint64_t>(blk_start) * D], 4 * D);
    AscendC::DataCopy(cosBf, cosGm[static_cast<uint64_t>(pos) * 64], 64);
    AscendC::DataCopy(sinBf, sinGm[static_cast<uint64_t>(pos) * 64], 64);
    AscendC::DataCopy(bcosBf, cosGm[static_cast<uint64_t>(blk_start) * 64], 64);
    AscendC::DataCopy(bsinBf, sinGm[static_cast<uint64_t>(blk_start) * 64], 64);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    AscendC::Cast(rk4F32, rk4Bf, AscendC::RoundMode::CAST_NONE, 4 * D);
    // Guarantee exact coherency with newly written k_raw in slot (pos % cr)
    AscendC::Cast(rk4F32[(pos % cr) * D], qkBf[4 * D], AscendC::RoundMode::CAST_NONE, D);
    AscendC::Cast(qwF32, qwBf, AscendC::RoundMode::CAST_NONE, D);
    AscendC::Cast(kwF32, kwBf, AscendC::RoundMode::CAST_NONE, D);
    AscendC::Cast(cosF32, cosBf, AscendC::RoundMode::CAST_NONE, 64);
    AscendC::Cast(sinF32, sinBf, AscendC::RoundMode::CAST_NONE, 64);
    AscendC::Cast(bcosF32, bcosBf, AscendC::RoundMode::CAST_NONE, 64);
    AscendC::Cast(bsinF32, bsinBf, AscendC::RoundMode::CAST_NONE, 64);
    AscendC::PipeBarrier<PIPE_V>();

    // Pool 4 raw keys -> mean in vecF32
    AscendC::Add(vecF32, rk4F32[0], rk4F32[D], D);
    AscendC::Add(tmpF32, rk4F32[2 * D], rk4F32[3 * D], D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(vecF32, vecF32, tmpF32, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(vecF32, vecF32, 0.25f, D);
    AscendC::PipeBarrier<PIPE_V>();
    // Round to BF16 and back to match PyTorch .mean().to(bf16) -> k_layernorm
    AscendC::Cast(kwBf, vecF32, AscendC::RoundMode::CAST_RINT, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(vecF32, kwBf, AscendC::RoundMode::CAST_NONE, D);
    AscendC::PipeBarrier<PIPE_V>();

    RmsNormAndPartialRope(vecF32, kwF32, bcosF32, bsinF32, tmpF32, redF32, D, eps);
    AscendC::Cast(kwBf, vecF32, AscendC::RoundMode::CAST_RINT, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(bkGm[(static_cast<uint64_t>(b) * max_blk + blk) * D], kwBf, D);

    // 3. Process 4 query heads: q_layernorm + partial RoPE
    for (uint32_t h = 0; h < 4; ++h) {
        AscendC::Cast(vecF32, qkBf[h * D], AscendC::RoundMode::CAST_NONE, D);
        AscendC::PipeBarrier<PIPE_V>();
        RmsNormAndPartialRope(vecF32, qwF32, cosF32, sinF32, tmpF32, redF32, D, eps);
        AscendC::Cast(outBf[h * D], vecF32, AscendC::RoundMode::CAST_RINT, D);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::DataCopy(qoGm[static_cast<uint64_t>(b) * 4 * D], outBf, 4 * D);
}

// ============================================================================
// Kernel 6: qsa_qkv_norm_rope_kvcopy_fused
// Replaces 20 PyTorch ops in Qwen4ExpAttentionTP.forward_decode_static_sparse!
// Inputs:
//   qkv [B, 2048] BF16: [q0(256),g0(256), q1(256),g1(256), q2(256),g2(256), k(256), v(256)]
//   q_norm_w [256] BF16, k_norm_w [256] BF16
//   cos_cache [max_seq, 64] BF16, sin_cache [max_seq, 64] BF16, pos_buf [1] int32
//   k_cache [B, 1, max_seq, 256] BF16, v_cache [B, 1, max_seq, 256] BF16 (in-place updated)
// Outputs:
//   q_out [B, 3, 1, 256] BF16, gate_out [B, 1, 768] BF16
// Grid: blockDim = B (8 cores). UB Budget: ~28 KB (<< 192 KB).
// ============================================================================
extern "C" __global__ __aicore__ void qsa_qkv_norm_rope_kvcopy_fused_kernel(
    GM_ADDR qkv, GM_ADDR q_norm_w, GM_ADDR k_norm_w,
    GM_ADDR cos_cache, GM_ADDR sin_cache, GM_ADDR pos_buf,
    GM_ADDR k_cache, GM_ADDR v_cache,
    GM_ADDR q_out, GM_ADDR gate_out,
    uint32_t B, uint32_t max_seq, float eps, uint32_t in_stride, uint32_t in_off)
{
    uint32_t b = AscendC::GetBlockIdx();
    if (b >= B) return;

    constexpr uint32_t D = 256;
    AscendC::GlobalTensor<bfloat16_t> qkvGm, qwGm, kwGm, cosGm, sinGm, kcGm, vcGm, qoGm, goGm;
    AscendC::GlobalTensor<int32_t> posGm;
    qkvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv));
    qwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_norm_w));
    kwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_norm_w));
    cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cos_cache));
    sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sin_cache));
    posGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_buf));
    kcGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_cache));
    vcGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_cache));
    qoGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_out));
    goGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_out));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);
    uint32_t off = 0;

    auto posUb  = UbAllocQ<int32_t>(ub, 16, off);
    auto qkvBf  = UbAllocQ<bfloat16_t>(ub, 8 * D, off); // 4096 B
    auto qwBf   = UbAllocQ<bfloat16_t>(ub, D, off);
    auto kwBf   = UbAllocQ<bfloat16_t>(ub, D, off);
    auto qwF32  = UbAllocQ<float>(ub, D, off);
    auto kwF32  = UbAllocQ<float>(ub, D, off);
    auto cosBf  = UbAllocQ<bfloat16_t>(ub, 64, off);
    auto sinBf  = UbAllocQ<bfloat16_t>(ub, 64, off);
    auto cosF32 = UbAllocQ<float>(ub, 64, off);
    auto sinF32 = UbAllocQ<float>(ub, 64, off);
    auto vecF32 = UbAllocQ<float>(ub, D, off);
    auto tmpF32 = UbAllocQ<float>(ub, D, off);
    auto redF32 = UbAllocQ<float>(ub, 64, off);
    auto qOutBf = UbAllocQ<bfloat16_t>(ub, 3 * D, off);
    auto gOutBf = UbAllocQ<bfloat16_t>(ub, 3 * D, off);
    auto kOutBf = UbAllocQ<bfloat16_t>(ub, D, off);

    AscendC::DataCopyExtParams pCp{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pPad{false, 0, 0, 0};
    AscendC::DataCopyPad(posUb, posGm[0], pCp, pPad);
    AscendC::DataCopy(qkvBf, qkvGm[static_cast<uint64_t>(b) * in_stride + in_off], 8 * D);
    AscendC::DataCopy(qwBf, qwGm[0], D);
    AscendC::DataCopy(kwBf, kwGm[0], D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    uint32_t pos = static_cast<uint32_t>(posUb.GetValue(0));
    if (pos >= max_seq) return;

    AscendC::DataCopy(cosBf, cosGm[static_cast<uint64_t>(pos) * 64], 64);
    AscendC::DataCopy(sinBf, sinGm[static_cast<uint64_t>(pos) * 64], 64);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    // Store V directly to v_cache[b, 0, pos, :]
    uint64_t kv_off = (static_cast<uint64_t>(b) * max_seq + pos) * D;
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::DataCopy(vcGm[kv_off], qkvBf[7 * D], D);

    AscendC::Cast(qwF32, qwBf, AscendC::RoundMode::CAST_NONE, D);
    AscendC::Cast(kwF32, kwBf, AscendC::RoundMode::CAST_NONE, D);
    AscendC::Cast(cosF32, cosBf, AscendC::RoundMode::CAST_NONE, 64);
    AscendC::Cast(sinF32, sinBf, AscendC::RoundMode::CAST_NONE, 64);
    AscendC::PipeBarrier<PIPE_V>();

    // K: norm + partial RoPE -> store to k_cache[b, 0, pos, :]
    AscendC::Cast(vecF32, qkvBf[6 * D], AscendC::RoundMode::CAST_NONE, D);
    AscendC::PipeBarrier<PIPE_V>();
    RmsNormAndPartialRope(vecF32, kwF32, cosF32, sinF32, tmpF32, redF32, D, eps);
    AscendC::Cast(kOutBf, vecF32, AscendC::RoundMode::CAST_RINT, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(kcGm[kv_off], kOutBf, D);

    // 3 Q heads + 3 Gate heads (interleaved as [q0, g0, q1, g1, q2, g2])
    for (uint32_t h = 0; h < 3; ++h) {
        AscendC::Cast(vecF32, qkvBf[(2 * h) * D], AscendC::RoundMode::CAST_NONE, D);
        AscendC::PipeBarrier<PIPE_V>();
        RmsNormAndPartialRope(vecF32, qwF32, cosF32, sinF32, tmpF32, redF32, D, eps);
        AscendC::Cast(qOutBf[h * D], vecF32, AscendC::RoundMode::CAST_RINT, D);
        // Copy gate_h -> gOutBf[h*D]
        AscendC::Cast(tmpF32, qkvBf[(2 * h + 1) * D], AscendC::RoundMode::CAST_NONE, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(gOutBf[h * D], tmpF32, AscendC::RoundMode::CAST_RINT, D);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::DataCopy(qoGm[static_cast<uint64_t>(b) * 3 * D], qOutBf, 3 * D);
    AscendC::DataCopy(goGm[static_cast<uint64_t>(b) * 3 * D], gOutBf, 3 * D);
}

void qsa_indexer_update_rope_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* qk, uint8_t* raw_keys, uint8_t* block_keys,
    uint8_t* cos_cache, uint8_t* sin_cache,
    uint8_t* q_norm_w, uint8_t* k_norm_w, uint8_t* pos_buf, uint8_t* q_out,
    uint32_t B, uint32_t max_seq, uint32_t max_blk, uint32_t cr, float eps, uint32_t in_stride)
{
    qsa_indexer_update_rope_fused_kernel<<<blockDim, nullptr, stream>>>(
        qk, raw_keys, block_keys, cos_cache, sin_cache, q_norm_w, k_norm_w, pos_buf, q_out,
        B, max_seq, max_blk, cr, eps, in_stride);
}

void qsa_qkv_norm_rope_kvcopy_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* qkv, uint8_t* q_norm_w, uint8_t* k_norm_w,
    uint8_t* cos_cache, uint8_t* sin_cache, uint8_t* pos_buf,
    uint8_t* k_cache, uint8_t* v_cache, uint8_t* q_out, uint8_t* gate_out,
    uint32_t B, uint32_t max_seq, float eps, uint32_t in_stride, uint32_t in_off)
{
    qsa_qkv_norm_rope_kvcopy_fused_kernel<<<blockDim, nullptr, stream>>>(
        qkv, q_norm_w, k_norm_w, cos_cache, sin_cache, pos_buf, k_cache, v_cache, q_out, gate_out,
        B, max_seq, eps, in_stride, in_off);
}


// ============================================================================
// Kernel 8: qsa_gather_sparse_kv
// Pure-DMA sparse KV gather into contiguous [B, 1, 2056, 256] + bool mask [B, 1, 1, 2056]
// so downstream attention runs on 376-TFLOPS AIC Cube npu_fused_infer_attention_score!
// Grid: blockDim = B * 6 (48 cores for B=8).
// Splits per batch: sp=0..4 handle 96 blocks each (384 tok, 32B-aligned mask);
//                   sp=5 handles 32 blocks (480..511, 128 tok) + 8 tail slots (2048..2055).
// UB Budget: ~48 KB (<< 192 KB).
// ============================================================================
extern "C" __global__ __aicore__ void qsa_gather_sparse_kv_kernel(
    GM_ADDR K_gm, GM_ADDR V_gm, GM_ADDR tb_gm, GM_ADDR pos_gm,
    GM_ADDR K_out_gm, GM_ADDR V_out_gm, GM_ADDR mask_out_gm,
    uint32_t B, uint32_t L_kv, uint32_t K_blk, uint32_t cr)
{
    uint32_t cid = AscendC::GetBlockIdx();
    uint32_t total = B * 6;
    if (cid >= total) return;

    uint32_t b = cid / 6;
    uint32_t sp = cid % 6;
    constexpr uint32_t D = 256;
    constexpr uint32_t OUT_LEN = 2056; // 512*4 + 8
    constexpr uint32_t TILE_BLK = 8;   // 8 blocks = 32 tokens = 16 KB K + 16 KB V

    // Balanced 32B-aligned mask splits: 5*88 + 72 = 512 blocks
    uint32_t j_start = sp * 88;
    uint32_t j_cnt = (sp < 5) ? 88 : 72;

    AscendC::GlobalTensor<bfloat16_t> kGm, vGm, koGm, voGm;
    AscendC::GlobalTensor<int32_t> tbGm, posGm;
    AscendC::GlobalTensor<uint8_t> mGm;
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(K_gm));
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(V_gm));
    tbGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tb_gm));
    posGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_gm));
    koGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(K_out_gm));
    voGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(V_out_gm));
    mGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mask_out_gm));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 80 * 1024); // 64KB ping-pong KV + ~2KB metadata << 192KB
    uint32_t off = 0;

    auto posUb  = UbAllocQ<int32_t>(ub, 16, off);
    auto tbUb   = UbAllocQ<int32_t>(ub, 128, off);
    auto kUb0   = UbAllocQ<bfloat16_t>(ub, TILE_BLK * 4 * D, off); // 16 KB
    auto vUb0   = UbAllocQ<bfloat16_t>(ub, TILE_BLK * 4 * D, off); // 16 KB
    auto kUb1   = UbAllocQ<bfloat16_t>(ub, TILE_BLK * 4 * D, off); // 16 KB
    auto vUb1   = UbAllocQ<bfloat16_t>(ub, TILE_BLK * 4 * D, off); // 16 KB
    auto maskUb = UbAllocQ<uint8_t>(ub, 512, off);

    AscendC::DataCopyExtParams pCp{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> iPad{false, 0, 0, 0};
    AscendC::DataCopyPad(posUb, posGm[0], pCp, iPad);
    AscendC::DataCopyExtParams tbCp{1, j_cnt * 4u, 0, 0, 0};
    AscendC::DataCopyPad(tbUb, tbGm[static_cast<uint64_t>(b) * K_blk + j_start], tbCp, iPad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);

    int32_t p = posUb.GetValue(0);
    int32_t cr_i = static_cast<int32_t>(cr);
    uint64_t kv_in_base  = static_cast<uint64_t>(b) * L_kv * D;
    uint64_t kv_out_base = static_cast<uint64_t>(b) * OUT_LEN * D;

    uint32_t n_tiles = j_cnt / TILE_BLK; // 11 for sp<5, 9 for sp==5
    for (uint32_t ti = 0; ti < n_tiles; ++ti) {
        uint32_t t0 = ti * TILE_BLK;
        uint32_t buf = ti & 1u;
        auto& kCur = (buf == 0u) ? kUb0 : kUb1;
        auto& vCur = (buf == 0u) ? vUb0 : vUb1;

        if (ti >= 2u) {
            if (buf == 0u) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            else           AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
        for (uint32_t i = 0; i < TILE_BLK; ++i) {
            int32_t blk = tbUb.GetValue(t0 + i);
            bool valid = (blk >= 0 && (blk + 1) * cr_i - 1 <= p);
            uint8_t mval = valid ? 0 : 1;
            uint32_t m_off = (t0 + i) * 4;
            maskUb.SetValue(m_off + 0, mval);
            maskUb.SetValue(m_off + 1, mval);
            maskUb.SetValue(m_off + 2, mval);
            maskUb.SetValue(m_off + 3, mval);
            uint32_t src_tok = valid ? static_cast<uint32_t>(blk * cr_i) : 0u;
            uint64_t src_off = kv_in_base + static_cast<uint64_t>(src_tok) * D;
            AscendC::DataCopy(kCur[i * 4 * D], kGm[src_off], 4 * D);
            AscendC::DataCopy(vCur[i * 4 * D], vGm[src_off], 4 * D);
        }
        if (buf == 0u) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        else           AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);

        if (ti >= 1u) {
            uint32_t pbuf = (ti - 1u) & 1u;
            uint32_t pt0 = (ti - 1u) * TILE_BLK;
            auto& kPrev = (pbuf == 0u) ? kUb0 : kUb1;
            auto& vPrev = (pbuf == 0u) ? vUb0 : vUb1;
            if (pbuf == 0u) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            else            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
            uint64_t dst_off = kv_out_base + static_cast<uint64_t>((j_start + pt0) * 4) * D;
            AscendC::DataCopy(koGm[dst_off], kPrev, TILE_BLK * 4 * D);
            AscendC::DataCopy(voGm[dst_off], vPrev, TILE_BLK * 4 * D);
            if (pbuf == 0u) AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            else            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }
    // Flush last tile
    {
        uint32_t lbuf = (n_tiles - 1u) & 1u;
        uint32_t lt0 = (n_tiles - 1u) * TILE_BLK;
        auto& kLast = (lbuf == 0u) ? kUb0 : kUb1;
        auto& vLast = (lbuf == 0u) ? vUb0 : vUb1;
        if (lbuf == 0u) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        else            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
        uint64_t dst_off = kv_out_base + static_cast<uint64_t>((j_start + lt0) * 4) * D;
        AscendC::DataCopy(koGm[dst_off], kLast, TILE_BLK * 4 * D);
        AscendC::DataCopy(voGm[dst_off], vLast, TILE_BLK * 4 * D);
        if (lbuf == 0u) AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        else            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
    // Drain both MTE3_MTE2 flags cleanly
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

    if (sp < 5) {
        // Write 352 bytes (88*4, 32B aligned!)
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::DataCopy(mGm[static_cast<uint64_t>(b) * OUT_LEN + j_start * 4], maskUb, 352);
    } else {
        // sp == 5: 72 blocks = 288 tokens + 8 tail slots at 2048..2055
        int32_t tail_start = ((p + 1) / cr_i) * cr_i;
        int32_t tail_len = (p + 1) - tail_start;
        for (int32_t t = 0; t < 8; ++t) {
            maskUb.SetValue(288 + t, (t < tail_len) ? 0 : 1);
        }
        AscendC::DataCopy(kUb0[0], kGm[kv_in_base], 8 * D);
        AscendC::DataCopy(vUb0[0], vGm[kv_in_base], 8 * D);
        if (tail_len > 0) {
            uint64_t src_off = kv_in_base + static_cast<uint64_t>(tail_start) * D;
            AscendC::DataCopy(kUb0[0], kGm[src_off], static_cast<uint32_t>(tail_len) * D);
            AscendC::DataCopy(vUb0[0], vGm[src_off], static_cast<uint32_t>(tail_len) * D);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
        uint64_t dst_off = kv_out_base + static_cast<uint64_t>(2048) * D;
        AscendC::DataCopy(koGm[dst_off], kUb0[0], 8 * D);
        AscendC::DataCopy(voGm[dst_off], vUb0[0], 8 * D);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        // Write 288 + 8 = 296 bytes via DataCopyPad at offset 440*4 = 1760
        AscendC::DataCopyExtParams mCp{1, 296u, 0, 0, 0};
        AscendC::DataCopyPad(mGm[static_cast<uint64_t>(b) * OUT_LEN + 1760], maskUb, mCp);
    }
}

void qsa_gather_sparse_kv_do(
    uint32_t blockDim, void* stream,
    uint8_t* K_gm, uint8_t* V_gm, uint8_t* tb_gm, uint8_t* pos_gm,
    uint8_t* K_out_gm, uint8_t* V_out_gm, uint8_t* mask_out_gm,
    uint32_t B, uint32_t L_kv, uint32_t K_blk, uint32_t cr)
{
    qsa_gather_sparse_kv_kernel<<<blockDim, nullptr, stream>>>(
        K_gm, V_gm, tb_gm, pos_gm, K_out_gm, V_out_gm, mask_out_gm,
        B, L_kv, K_blk, cr);
}
