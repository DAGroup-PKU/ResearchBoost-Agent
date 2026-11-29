#include "kernel_operator.h"

constexpr int32_t HEAD_DIM = 256;
constexpr int32_t MAX_HQ = 4;        // Qwen3.8-Flash-Next TP=8 has Hq=3, Hkv=1
constexpr int32_t MAX_KBLK = 512;    // budget=2048, compress_ratio=4 -> 512 blocks
constexpr int32_t TILE_BLK = 8;      // 8 blocks = 32 tokens per tile (best DMA + vector amortization)
constexpr int32_t TILE_TOK = 32;     // 8 * 4 = 32 tokens

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAlloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

// ============================================================================
// Helper v3: Process a tile of n_tok (<= 32) tokens in kBf16 / vBf16
//   - Interleaves all Hq=3 heads in Mul and Axpy to break RAW pipeline stalls!
//   - Zero PIPE_ALL barriers! Uses exact V_S / S_V / PIPE_V syncs.
//   - Vectorized Exp for all 3 heads + alphas in ONE call.
// ============================================================================
__aicore__ inline void ProcessKVTileV3(
    int32_t n_tok,
    int32_t Hq,
    AscendC::LocalTensor<bfloat16_t>& kBf16,
    AscendC::LocalTensor<bfloat16_t>& vBf16,
    AscendC::LocalTensor<float>& kFp32,
    AscendC::LocalTensor<float>& vFp32,
    AscendC::LocalTensor<float>& qFp32,
    AscendC::LocalTensor<float>& oFp32,
    AscendC::LocalTensor<float>& prodFp32,
    AscendC::LocalTensor<float>& part4Fp32,
    AscendC::LocalTensor<float>& scoresFp32,
    AscendC::LocalTensor<float>& probsFp32,
    float* m_acc,
    float* l_acc)
{
    if (n_tok <= 0) return;
    int32_t n_elems = n_tok * HEAD_DIM;
    AscendC::Cast(kFp32, kBf16, AscendC::RoundMode::CAST_NONE, n_elems);
    AscendC::Cast(vFp32, vBf16, AscendC::RoundMode::CAST_NONE, n_elems);
    AscendC::PipeBarrier<PIPE_V>();

    // Compute dot products for all Hq heads in batches of 8 tokens (prodFp32 = 8 * 256 floats)
    // part4Fp32 layout: [h * 128 + t * 4 .. +3]
    for (int32_t t0 = 0; t0 < n_tok; t0 += 8) {
        int32_t cnt = n_tok - t0;
        if (cnt > 8) cnt = 8;
        for (int32_t h = 0; h < Hq; ++h) {
            auto qh = qFp32[h * HEAD_DIM];
            for (int32_t k = 0; k < cnt; ++k) {
                AscendC::Mul(prodFp32[k * HEAD_DIM], kFp32[(t0 + k) * HEAD_DIM], qh, HEAD_DIM);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(part4Fp32[h * 128 + t0 * 4], prodFp32, 64, cnt * 4, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    // Single V -> S sync for all Hq heads and all n_tok tokens!
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    float m_new_arr[MAX_HQ];
    float m_old_arr[MAX_HQ];
    // Stride 40 floats per head: [0..31] scores, [32] m_old - m_new, [33..39] pad
    for (int32_t h = 0; h < Hq; ++h) {
        int32_t p_base = h * 128;
        int32_t s_base = h * 40;
        float tile_max = -1.0e30f;
        for (int32_t t = 0; t < n_tok; ++t) {
            float s = part4Fp32.GetValue(p_base + t * 4 + 0)
                    + part4Fp32.GetValue(p_base + t * 4 + 1)
                    + part4Fp32.GetValue(p_base + t * 4 + 2)
                    + part4Fp32.GetValue(p_base + t * 4 + 3);
            scoresFp32.SetValue(s_base + t, s);
            if (s > tile_max) tile_max = s;
        }
        float m_old = m_acc[h];
        float m_new = (tile_max > m_old) ? tile_max : m_old;
        m_old_arr[h] = m_old;
        m_new_arr[h] = m_new;
        for (int32_t t = 0; t < n_tok; ++t) {
            scoresFp32.SetValue(s_base + t, scoresFp32.GetValue(s_base + t) - m_new);
        }
        for (int32_t t = n_tok; t < 32; ++t) {
            scoresFp32.SetValue(s_base + t, -80.0f);
        }
        scoresFp32.SetValue(s_base + 32, (m_old > -1.0e29f) ? (m_old - m_new) : -80.0f);
        for (int32_t t = 33; t < 40; ++t) {
            scoresFp32.SetValue(s_base + t, -80.0f);
        }
    }

    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

    AscendC::Exp(probsFp32, scoresFp32, Hq * 40);

    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

    // Rescale existing accumulators
    for (int32_t h = 0; h < Hq; ++h) {
        float alpha = (m_old_arr[h] > -1.0e29f) ? probsFp32.GetValue(h * 40 + 32) : 0.0f;
        if (m_old_arr[h] > -1.0e29f && alpha != 1.0f) {
            AscendC::Muls(oFp32[h * HEAD_DIM], oFp32[h * HEAD_DIM], alpha, HEAD_DIM);
        }
        l_acc[h] = l_acc[h] * alpha;
        m_acc[h] = m_new_arr[h];
    }
    AscendC::PipeBarrier<PIPE_V>();

    // Interleaved 3-head Axpy loop: breaks back-to-back RAW stalls on oh!
    if (Hq == 3) {
        auto o0 = oFp32[0];
        auto o1 = oFp32[HEAD_DIM];
        auto o2 = oFp32[2 * HEAD_DIM];
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
        for (int32_t t = 0; t < n_tok; ++t) {
            float p0 = probsFp32.GetValue(t);
            float p1 = probsFp32.GetValue(40 + t);
            float p2 = probsFp32.GetValue(80 + t);
            l0 += p0; l1 += p1; l2 += p2;
            auto vt = vFp32[t * HEAD_DIM];
            AscendC::Axpy(o0, vt, p0, HEAD_DIM);
            AscendC::Axpy(o1, vt, p1, HEAD_DIM);
            AscendC::Axpy(o2, vt, p2, HEAD_DIM);
        }
        l_acc[0] += l0; l_acc[1] += l1; l_acc[2] += l2;
    } else {
        for (int32_t t = 0; t < n_tok; ++t) {
            auto vt = vFp32[t * HEAD_DIM];
            for (int32_t h = 0; h < Hq; ++h) {
                float p = probsFp32.GetValue(h * 40 + t);
                l_acc[h] += p;
                AscendC::Axpy(oFp32[h * HEAD_DIM], vt, p, HEAD_DIM);
            }
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// ============================================================================
// Kernel 1 (v3): FlashQSA Sparse Attention Forward (TILE_BLK=8, 3-head interleaved)
// ============================================================================
extern "C" __global__ __aicore__ void flash_qsa_sparse_attn_fwd_kernel(
    GM_ADDR Q_gm,
    GM_ADDR K_gm,
    GM_ADDR V_gm,
    GM_ADDR top_blocks_gm,
    GM_ADDR q_pos_gm,
    GM_ADDR O_gm,
    uint32_t B,
    uint32_t Hq,
    uint32_t S,
    uint32_t L_kv,
    uint32_t K_blk,
    uint32_t compress_ratio,
    float scale)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t total_work = B * S;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 144 * 1024);

    uint32_t off = 0;
    auto topBlkUb   = UbAlloc<int32_t>(ubBuf, MAX_KBLK, off);
    auto qBf16      = UbAlloc<bfloat16_t>(ubBuf, MAX_HQ * HEAD_DIM, off);
    auto qFp32      = UbAlloc<float>(ubBuf, MAX_HQ * HEAD_DIM, off);
    auto oFp32      = UbAlloc<float>(ubBuf, MAX_HQ * HEAD_DIM, off);
    auto oBf16      = UbAlloc<bfloat16_t>(ubBuf, MAX_HQ * HEAD_DIM, off);
    auto kBf16      = UbAlloc<bfloat16_t>(ubBuf, TILE_TOK * HEAD_DIM, off);
    auto vBf16      = UbAlloc<bfloat16_t>(ubBuf, TILE_TOK * HEAD_DIM, off);
    auto kFp32      = UbAlloc<float>(ubBuf, TILE_TOK * HEAD_DIM, off);
    auto vFp32      = UbAlloc<float>(ubBuf, TILE_TOK * HEAD_DIM, off);
    auto prodFp32   = UbAlloc<float>(ubBuf, 8 * HEAD_DIM, off);
    auto part4Fp32  = UbAlloc<float>(ubBuf, MAX_HQ * 128, off);
    auto scoresFp32 = UbAlloc<float>(ubBuf, MAX_HQ * 40, off);
    auto probsFp32  = UbAlloc<float>(ubBuf, MAX_HQ * 40, off);

    AscendC::GlobalTensor<bfloat16_t> qGm, kGm, vGm, oGm;
    qGm.SetGlobalBuffer((__gm__ bfloat16_t*)Q_gm);
    kGm.SetGlobalBuffer((__gm__ bfloat16_t*)K_gm);
    vGm.SetGlobalBuffer((__gm__ bfloat16_t*)V_gm);
    oGm.SetGlobalBuffer((__gm__ bfloat16_t*)O_gm);

    AscendC::GlobalTensor<int32_t> tbGm, qpGm;
    tbGm.SetGlobalBuffer((__gm__ int32_t*)top_blocks_gm);
    qpGm.SetGlobalBuffer((__gm__ int32_t*)q_pos_gm);

    uint32_t cr = compress_ratio;
    int32_t cr_i = static_cast<int32_t>(cr);
    int32_t hq_i = static_cast<int32_t>(Hq);

    for (uint32_t work = blockIdx; work < total_work; work += blockNum) {
        uint32_t b = work / S;
        uint32_t s = work % S;
        int32_t p = qpGm.GetValue(s);

        AscendC::DataCopyExtParams tbCp{1, K_blk * 4u, 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> tbPad{false, 0, 0, 0};
        AscendC::DataCopyPad(topBlkUb, tbGm[(b * S + s) * K_blk], tbCp, tbPad);

        for (int32_t h = 0; h < hq_i; ++h) {
            uint64_t q_off = (static_cast<uint64_t>(b) * Hq + h) * S * HEAD_DIM + static_cast<uint64_t>(s) * HEAD_DIM;
            AscendC::DataCopy(qBf16[h * HEAD_DIM], qGm[q_off], HEAD_DIM);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        AscendC::Cast(qFp32, qBf16, AscendC::RoundMode::CAST_NONE, hq_i * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(qFp32, qFp32, scale, hq_i * HEAD_DIM);
        AscendC::Duplicate(oFp32, 0.0f, hq_i * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        float m_acc[MAX_HQ];
        float l_acc[MAX_HQ];
        for (int32_t h = 0; h < hq_i; ++h) {
            m_acc[h] = -1.0e30f;
            l_acc[h] = 0.0f;
        }

        uint64_t kv_batch_base = static_cast<uint64_t>(b) * L_kv * HEAD_DIM;
        int32_t tile_tok = 0;
        for (uint32_t j = 0; j < K_blk; ++j) {
            int32_t blk = topBlkUb.GetValue(j);
            if (blk < 0 || (blk + 1) * cr_i - 1 > p) continue;
            uint64_t tok_off = kv_batch_base + static_cast<uint64_t>(blk * cr_i) * HEAD_DIM;
            AscendC::DataCopy(kBf16[tile_tok * HEAD_DIM], kGm[tok_off], cr * HEAD_DIM);
            AscendC::DataCopy(vBf16[tile_tok * HEAD_DIM], vGm[tok_off], cr * HEAD_DIM);
            tile_tok += cr_i;

            if (tile_tok == TILE_TOK) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                ProcessKVTileV3(tile_tok, hq_i, kBf16, vBf16, kFp32, vFp32, qFp32, oFp32,
                                prodFp32, part4Fp32, scoresFp32, probsFp32, m_acc, l_acc);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                tile_tok = 0;
            }
        }
        int32_t tail_start = ((p + 1) / cr_i) * cr_i;
        int32_t tail_len = (p + 1) - tail_start;
        if (tail_len > 0) {
            if (tile_tok + tail_len > TILE_TOK) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                ProcessKVTileV3(tile_tok, hq_i, kBf16, vBf16, kFp32, vFp32, qFp32, oFp32,
                                prodFp32, part4Fp32, scoresFp32, probsFp32, m_acc, l_acc);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                tile_tok = 0;
            }
            uint64_t tail_off = kv_batch_base + static_cast<uint64_t>(tail_start) * HEAD_DIM;
            AscendC::DataCopy(kBf16[tile_tok * HEAD_DIM], kGm[tail_off], static_cast<uint32_t>(tail_len) * HEAD_DIM);
            AscendC::DataCopy(vBf16[tile_tok * HEAD_DIM], vGm[tail_off], static_cast<uint32_t>(tail_len) * HEAD_DIM);
            tile_tok += tail_len;
        }
        if (tile_tok > 0) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            ProcessKVTileV3(tile_tok, hq_i, kBf16, vBf16, kFp32, vFp32, qFp32, oFp32,
                            prodFp32, part4Fp32, scoresFp32, probsFp32, m_acc, l_acc);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }

        for (int32_t h = 0; h < hq_i; ++h) {
            float inv_l = (l_acc[h] > 0.0f) ? (1.0f / l_acc[h]) : 0.0f;
            AscendC::Muls(oFp32[h * HEAD_DIM], oFp32[h * HEAD_DIM], inv_l, HEAD_DIM);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(oBf16, oFp32, AscendC::RoundMode::CAST_ROUND, hq_i * HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (int32_t h = 0; h < hq_i; ++h) {
            uint64_t o_off = (static_cast<uint64_t>(b) * Hq + h) * S * HEAD_DIM + static_cast<uint64_t>(s) * HEAD_DIM;
            AscendC::DataCopy(oGm[o_off], oBf16[h * HEAD_DIM], HEAD_DIM);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}

// ============================================================================
// Kernel 2A (v3): FlashDecoding Split-K Stage 1 (TILE_BLK=8, 3-head interleaved)
// ============================================================================
extern "C" __global__ __aicore__ void flash_qsa_sparse_attn_splitk_kernel(
    GM_ADDR Q_gm,
    GM_ADDR K_gm,
    GM_ADDR V_gm,
    GM_ADDR top_blocks_gm,
    GM_ADDR q_pos_gm,
    GM_ADDR O_part_gm,
    GM_ADDR m_part_gm,
    GM_ADDR l_part_gm,
    uint32_t B,
    uint32_t Hq,
    uint32_t S,
    uint32_t L_kv,
    uint32_t K_blk,
    uint32_t compress_ratio,
    uint32_t num_splits,
    float scale)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t total_work = B * S * num_splits;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 176 * 1024);

    uint32_t off = 0;
    auto topBlkUb   = UbAlloc<int32_t>(ubBuf, MAX_KBLK, off);
    auto qBf16      = UbAlloc<bfloat16_t>(ubBuf, MAX_HQ * HEAD_DIM, off);
    auto qFp32      = UbAlloc<float>(ubBuf, MAX_HQ * HEAD_DIM, off);
    auto oFp32      = UbAlloc<float>(ubBuf, MAX_HQ * HEAD_DIM, off);
    auto kBf16_0    = UbAlloc<bfloat16_t>(ubBuf, TILE_TOK * HEAD_DIM, off);
    auto vBf16_0    = UbAlloc<bfloat16_t>(ubBuf, TILE_TOK * HEAD_DIM, off);
    auto kBf16_1    = UbAlloc<bfloat16_t>(ubBuf, TILE_TOK * HEAD_DIM, off);
    auto vBf16_1    = UbAlloc<bfloat16_t>(ubBuf, TILE_TOK * HEAD_DIM, off);
    auto kFp32      = UbAlloc<float>(ubBuf, TILE_TOK * HEAD_DIM, off);
    auto vFp32      = UbAlloc<float>(ubBuf, TILE_TOK * HEAD_DIM, off);
    auto prodFp32   = UbAlloc<float>(ubBuf, 8 * HEAD_DIM, off);
    auto part4Fp32  = UbAlloc<float>(ubBuf, MAX_HQ * 128, off);
    auto scoresFp32 = UbAlloc<float>(ubBuf, MAX_HQ * 40, off);
    auto probsFp32  = UbAlloc<float>(ubBuf, MAX_HQ * 40, off);
    auto mlUb       = UbAlloc<float>(ubBuf, 16, off);

    AscendC::GlobalTensor<bfloat16_t> qGm, kGm, vGm;
    qGm.SetGlobalBuffer((__gm__ bfloat16_t*)Q_gm);
    kGm.SetGlobalBuffer((__gm__ bfloat16_t*)K_gm);
    vGm.SetGlobalBuffer((__gm__ bfloat16_t*)V_gm);

    AscendC::GlobalTensor<int32_t> tbGm, qpGm;
    tbGm.SetGlobalBuffer((__gm__ int32_t*)top_blocks_gm);
    qpGm.SetGlobalBuffer((__gm__ int32_t*)q_pos_gm);

    AscendC::GlobalTensor<float> oPartGm, mPartGm, lPartGm;
    oPartGm.SetGlobalBuffer((__gm__ float*)O_part_gm);
    mPartGm.SetGlobalBuffer((__gm__ float*)m_part_gm);
    lPartGm.SetGlobalBuffer((__gm__ float*)l_part_gm);

    uint32_t cr = compress_ratio;
    int32_t cr_i = static_cast<int32_t>(cr);
    int32_t hq_i = static_cast<int32_t>(Hq);
    uint32_t blk_per_split = (K_blk + num_splits - 1) / num_splits;

    for (uint32_t work = blockIdx; work < total_work; work += blockNum) {
        uint32_t sp = work % num_splits;
        uint32_t bs = work / num_splits;
        uint32_t b = bs / S;
        uint32_t s = bs % S;
        int32_t p = qpGm.GetValue(s);

        uint32_t j_start = sp * blk_per_split;
        uint32_t j_end = j_start + blk_per_split;
        if (j_end > K_blk) j_end = K_blk;
        uint32_t j_cnt = (j_end > j_start) ? (j_end - j_start) : 0;

        if (j_cnt > 0) {
            AscendC::DataCopyExtParams tbCp{1, j_cnt * 4u, 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> tbPad{false, 0, 0, 0};
            AscendC::DataCopyPad(topBlkUb, tbGm[(b * S + s) * K_blk + j_start], tbCp, tbPad);
        }
        for (int32_t h = 0; h < hq_i; ++h) {
            uint64_t q_off = (static_cast<uint64_t>(b) * Hq + h) * S * HEAD_DIM + static_cast<uint64_t>(s) * HEAD_DIM;
            AscendC::DataCopy(qBf16[h * HEAD_DIM], qGm[q_off], HEAD_DIM);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        AscendC::Cast(qFp32, qBf16, AscendC::RoundMode::CAST_NONE, hq_i * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(qFp32, qFp32, scale, hq_i * HEAD_DIM);
        AscendC::Duplicate(oFp32, 0.0f, hq_i * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        float m_acc[MAX_HQ];
        float l_acc[MAX_HQ];
        for (int32_t h = 0; h < hq_i; ++h) {
            m_acc[h] = -1.0e30f;
            l_acc[h] = 0.0f;
        }

        uint64_t kv_batch_base = static_cast<uint64_t>(b) * L_kv * HEAD_DIM;
        // Double-buffered ping-pong MTE2 <-> Vector pipeline!
        int32_t cur_buf = 0;
        int32_t tile_tok = 0;
        bool prev_pending = false;
        int32_t prev_buf = 0;
        int32_t prev_tok = 0;
        bool buf_in_use[2] = {false, false};

        #define FLUSH_PREV() do {             if (prev_pending) {                 if (prev_buf == 0) {                     AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);                     ProcessKVTileV3(prev_tok, hq_i, kBf16_0, vBf16_0, kFp32, vFp32, qFp32, oFp32,                                     prodFp32, part4Fp32, scoresFp32, probsFp32, m_acc, l_acc);                     AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);                 } else {                     AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);                     ProcessKVTileV3(prev_tok, hq_i, kBf16_1, vBf16_1, kFp32, vFp32, qFp32, oFp32,                                     prodFp32, part4Fp32, scoresFp32, probsFp32, m_acc, l_acc);                     AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);                 }                 buf_in_use[prev_buf] = true;                 prev_pending = false;             }         } while (0)
#define ENSURE_BUF_FREE(buf_id) do {             if (buf_in_use[buf_id]) {                 if ((buf_id) == 0) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);                 else AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);                 buf_in_use[buf_id] = false;             }         } while (0)

        for (uint32_t j = 0; j < j_cnt; ++j) {
            int32_t blk = topBlkUb.GetValue(j);
            if (blk < 0 || (blk + 1) * cr_i - 1 > p) continue;
            if (tile_tok == 0) ENSURE_BUF_FREE(cur_buf);
            uint64_t tok_off = kv_batch_base + static_cast<uint64_t>(blk * cr_i) * HEAD_DIM;
            if (cur_buf == 0) {
                AscendC::DataCopy(kBf16_0[tile_tok * HEAD_DIM], kGm[tok_off], cr * HEAD_DIM);
                AscendC::DataCopy(vBf16_0[tile_tok * HEAD_DIM], vGm[tok_off], cr * HEAD_DIM);
            } else {
                AscendC::DataCopy(kBf16_1[tile_tok * HEAD_DIM], kGm[tok_off], cr * HEAD_DIM);
                AscendC::DataCopy(vBf16_1[tile_tok * HEAD_DIM], vGm[tok_off], cr * HEAD_DIM);
            }
            tile_tok += cr_i;

            if (tile_tok == TILE_TOK) {
                if (cur_buf == 0) AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                else AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                FLUSH_PREV();
                prev_pending = true;
                prev_buf = cur_buf;
                prev_tok = tile_tok;
                cur_buf = 1 - cur_buf;
                tile_tok = 0;
            }
        }
        if (sp == 0) {
            int32_t tail_start = ((p + 1) / cr_i) * cr_i;
            int32_t tail_len = (p + 1) - tail_start;
            if (tail_len > 0) {
                if (tile_tok + tail_len > TILE_TOK) {
                    if (cur_buf == 0) AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    else AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    FLUSH_PREV();
                    prev_pending = true;
                    prev_buf = cur_buf;
                    prev_tok = tile_tok;
                    cur_buf = 1 - cur_buf;
                    tile_tok = 0;
                }
                if (tile_tok == 0) ENSURE_BUF_FREE(cur_buf);
                uint64_t tail_off = kv_batch_base + static_cast<uint64_t>(tail_start) * HEAD_DIM;
                if (cur_buf == 0) {
                    AscendC::DataCopy(kBf16_0[tile_tok * HEAD_DIM], kGm[tail_off], static_cast<uint32_t>(tail_len) * HEAD_DIM);
                    AscendC::DataCopy(vBf16_0[tile_tok * HEAD_DIM], vGm[tail_off], static_cast<uint32_t>(tail_len) * HEAD_DIM);
                } else {
                    AscendC::DataCopy(kBf16_1[tile_tok * HEAD_DIM], kGm[tail_off], static_cast<uint32_t>(tail_len) * HEAD_DIM);
                    AscendC::DataCopy(vBf16_1[tile_tok * HEAD_DIM], vGm[tail_off], static_cast<uint32_t>(tail_len) * HEAD_DIM);
                }
                tile_tok += tail_len;
            }
        }
        if (tile_tok > 0) {
            if (cur_buf == 0) AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            else AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            FLUSH_PREV();
            prev_pending = true;
            prev_buf = cur_buf;
            prev_tok = tile_tok;
        }
        FLUSH_PREV();
        ENSURE_BUF_FREE(0);
        ENSURE_BUF_FREE(1);

        uint64_t part_base = (static_cast<uint64_t>(bs) * num_splits + sp) * Hq;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(oPartGm[part_base * HEAD_DIM], oFp32, hq_i * HEAD_DIM);
        for (int32_t h = 0; h < hq_i; ++h) {
            mlUb.SetValue(h, m_acc[h]);
            mlUb.SetValue(8 + h, l_acc[h]);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams mlCp{1, static_cast<uint32_t>(hq_i * 4), 0, 0, 0};
        AscendC::DataCopyPad(mPartGm[part_base], mlUb, mlCp);
        AscendC::DataCopyPad(lPartGm[part_base], mlUb[8], mlCp);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// ============================================================================
// Kernel 2B: FlashDecoding Split-K Stage 2 (Reduction across num_splits)
// ============================================================================
extern "C" __global__ __aicore__ void flash_qsa_splitk_reduce_kernel(
    GM_ADDR O_part_gm,
    GM_ADDR m_part_gm,
    GM_ADDR l_part_gm,
    GM_ADDR O_gm,
    uint32_t B,
    uint32_t Hq,
    uint32_t S,
    uint32_t num_splits)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t total_work = B * S * Hq;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 32 * 1024);

    uint32_t off = 0;
    auto oAcc   = UbAlloc<float>(ubBuf, HEAD_DIM, off);
    auto oPart  = UbAlloc<float>(ubBuf, HEAD_DIM, off);
    auto oBf16  = UbAlloc<bfloat16_t>(ubBuf, HEAD_DIM, off);
    auto mDiff  = UbAlloc<float>(ubBuf, 64, off);
    auto wVec   = UbAlloc<float>(ubBuf, 64, off);

    AscendC::GlobalTensor<float> oPartGm, mPartGm, lPartGm;
    oPartGm.SetGlobalBuffer((__gm__ float*)O_part_gm);
    mPartGm.SetGlobalBuffer((__gm__ float*)m_part_gm);
    lPartGm.SetGlobalBuffer((__gm__ float*)l_part_gm);

    AscendC::GlobalTensor<bfloat16_t> oGm;
    oGm.SetGlobalBuffer((__gm__ bfloat16_t*)O_gm);

    for (uint32_t work = blockIdx; work < total_work; work += blockNum) {
        uint32_t h  = work % Hq;
        uint32_t bs = work / Hq;
        uint32_t b  = bs / S;
        uint32_t s  = bs % S;

        float m_global = -1.0e30f;
        for (uint32_t sp = 0; sp < num_splits; ++sp) {
            uint64_t idx = (static_cast<uint64_t>(bs) * num_splits + sp) * Hq + h;
            float m_sp = mPartGm.GetValue(idx);
            if (m_sp > m_global) m_global = m_sp;
        }

        for (uint32_t sp = 0; sp < 64; ++sp) {
            if (sp < num_splits) {
                uint64_t idx = (static_cast<uint64_t>(bs) * num_splits + sp) * Hq + h;
                float m_sp = mPartGm.GetValue(idx);
                mDiff.SetValue(sp, (m_sp > -1.0e29f) ? (m_sp - m_global) : -80.0f);
            } else {
                mDiff.SetValue(sp, -80.0f);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Exp(wVec, mDiff, 64);
        AscendC::Duplicate(oAcc, 0.0f, HEAD_DIM);
        AscendC::PipeBarrier<PIPE_ALL>();
        float l_global = 0.0f;

        for (uint32_t sp = 0; sp < num_splits; ++sp) {
            uint64_t idx = (static_cast<uint64_t>(bs) * num_splits + sp) * Hq + h;
            float l_sp = lPartGm.GetValue(idx);
            if (l_sp <= 0.0f) continue;
            float w = wVec.GetValue(sp);
            l_global += l_sp * w;
            AscendC::DataCopy(oPart, oPartGm[idx * HEAD_DIM], HEAD_DIM);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Axpy(oAcc, oPart, w, HEAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
        }

        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        AscendC::Muls(oAcc, oAcc, inv_l, HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(oBf16, oAcc, AscendC::RoundMode::CAST_ROUND, HEAD_DIM);
        AscendC::PipeBarrier<PIPE_ALL>();
        uint64_t o_off = (static_cast<uint64_t>(b) * Hq + h) * S * HEAD_DIM + static_cast<uint64_t>(s) * HEAD_DIM;
        AscendC::DataCopy(oGm[o_off], oBf16, HEAD_DIM);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// ============================================================================
// Kernel 3 (fixed V_MTE2 sync): Fused Indexer ReLU + 4-Head Sum + Scale + Mask
// ============================================================================
constexpr int32_t IDX_TILE = 1024;

extern "C" __global__ __aicore__ void flash_qsa_indexer_relu_sum_mask_kernel(
    GM_ADDR raw_scores_gm,
    GM_ADDR q_pos_gm,
    GM_ADDR out_scores_gm,
    uint32_t B,
    uint32_t S,
    uint32_t N_blk,
    uint32_t compress_ratio,
    float scale)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t total_rows = B * S;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 64 * 1024);

    uint32_t off = 0;
    auto inBf16  = UbAlloc<bfloat16_t>(ubBuf, 4 * IDX_TILE, off);
    auto inFp32  = UbAlloc<float>(ubBuf, 4 * IDX_TILE, off);
    auto sumFp32 = UbAlloc<float>(ubBuf, IDX_TILE, off);
    auto negInf  = UbAlloc<float>(ubBuf, IDX_TILE, off);
    AscendC::Duplicate(negInf, -1.0e30f, IDX_TILE);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<bfloat16_t> inGm;
    inGm.SetGlobalBuffer((__gm__ bfloat16_t*)raw_scores_gm);
    AscendC::GlobalTensor<int32_t> qpGm;
    qpGm.SetGlobalBuffer((__gm__ int32_t*)q_pos_gm);
    AscendC::GlobalTensor<float> outGm;
    outGm.SetGlobalBuffer((__gm__ float*)out_scores_gm);

    int32_t cr_i = static_cast<int32_t>(compress_ratio);
    int32_t nblk_i = static_cast<int32_t>(N_blk);

    for (uint32_t row = blockIdx; row < total_rows; row += blockNum) {
        uint32_t s = row % S;
        int32_t p = qpGm.GetValue(s);
        int32_t valid_end = (p + 1) / cr_i;
        if (valid_end > nblk_i) valid_end = nblk_i;
        if (valid_end < 0) valid_end = 0;

        uint64_t row_in_base = static_cast<uint64_t>(row) * 4 * N_blk;
        uint64_t row_out_base = static_cast<uint64_t>(row) * N_blk;

        for (int32_t t0 = 0; t0 < nblk_i; t0 += IDX_TILE) {
            int32_t cnt = nblk_i - t0;
            if (cnt > IDX_TILE) cnt = IDX_TILE;
            int32_t cnt_pad16 = ((cnt + 15) / 16) * 16;

            if (t0 >= valid_end) {
                AscendC::DataCopyExtParams outCp{1, static_cast<uint32_t>(cnt * 4), 0, 0, 0};
                AscendC::DataCopyPad(outGm[row_out_base + t0], negInf, outCp);
                continue;
            }

            AscendC::DataCopyExtParams inCp{1, static_cast<uint32_t>(cnt * 2), 0, 0, 0};
            AscendC::DataCopyPadExtParams<bfloat16_t> inPad{false, 0, 0, 0};
            for (int32_t h = 0; h < 4; ++h) {
                AscendC::DataCopyPad(inBf16[h * IDX_TILE], inGm[row_in_base + static_cast<uint64_t>(h) * N_blk + t0], inCp, inPad);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            for (int32_t h = 0; h < 4; ++h) {
                AscendC::Cast(inFp32[h * IDX_TILE], inBf16[h * IDX_TILE], AscendC::RoundMode::CAST_NONE, cnt_pad16);
            }
            // Free inBf16 for next iteration DMA!
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            AscendC::PipeBarrier<PIPE_V>();
            for (int32_t h = 0; h < 4; ++h) {
                AscendC::Maxs(inFp32[h * IDX_TILE], inFp32[h * IDX_TILE], 0.0f, cnt_pad16);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(sumFp32, inFp32[0], inFp32[IDX_TILE], cnt_pad16);
            AscendC::Add(inFp32[2 * IDX_TILE], inFp32[2 * IDX_TILE], inFp32[3 * IDX_TILE], cnt_pad16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(sumFp32, sumFp32, inFp32[2 * IDX_TILE], cnt_pad16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(sumFp32, sumFp32, scale, cnt_pad16);

            if (valid_end < t0 + cnt) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                for (int32_t k = valid_end - t0; k < cnt; ++k) {
                    sumFp32.SetValue(k, -1.0e30f);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            }

            AscendC::DataCopyExtParams outCp{1, static_cast<uint32_t>(cnt * 4), 0, 0, 0};
            AscendC::DataCopyPad(outGm[row_out_base + t0], sumFp32, outCp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
}

void flash_qsa_sparse_attn_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* Q, uint8_t* K, uint8_t* V, uint8_t* top_blocks, uint8_t* q_pos, uint8_t* O,
    uint32_t B, uint32_t Hq, uint32_t S, uint32_t L_kv, uint32_t K_blk, uint32_t compress_ratio, float scale)
{
    flash_qsa_sparse_attn_fwd_kernel<<<blockDim, nullptr, stream>>>(
        Q, K, V, top_blocks, q_pos, O, B, Hq, S, L_kv, K_blk, compress_ratio, scale);
}

void flash_qsa_sparse_attn_splitk_do(
    uint32_t blockDim, void* stream,
    uint8_t* Q, uint8_t* K, uint8_t* V, uint8_t* top_blocks, uint8_t* q_pos,
    uint8_t* O_part, uint8_t* m_part, uint8_t* l_part,
    uint32_t B, uint32_t Hq, uint32_t S, uint32_t L_kv, uint32_t K_blk, uint32_t compress_ratio, uint32_t num_splits, float scale)
{
    flash_qsa_sparse_attn_splitk_kernel<<<blockDim, nullptr, stream>>>(
        Q, K, V, top_blocks, q_pos, O_part, m_part, l_part, B, Hq, S, L_kv, K_blk, compress_ratio, num_splits, scale);
}

void flash_qsa_splitk_reduce_do(
    uint32_t blockDim, void* stream,
    uint8_t* O_part, uint8_t* m_part, uint8_t* l_part, uint8_t* O,
    uint32_t B, uint32_t Hq, uint32_t S, uint32_t num_splits)
{
    flash_qsa_splitk_reduce_kernel<<<blockDim, nullptr, stream>>>(
        O_part, m_part, l_part, O, B, Hq, S, num_splits);
}

void flash_qsa_indexer_relu_sum_mask_do(
    uint32_t blockDim, void* stream,
    uint8_t* raw_scores, uint8_t* q_pos, uint8_t* out_scores,
    uint32_t B, uint32_t S, uint32_t N_blk, uint32_t compress_ratio, float scale)
{
    flash_qsa_indexer_relu_sum_mask_kernel<<<blockDim, nullptr, stream>>>(
        raw_scores, q_pos, out_scores, B, S, N_blk, compress_ratio, scale);
}

// ============================================================================
// Kernel 4: In-UB Fused Sparse Block-to-Bool Mask Expander (for Cube FIA Prefill)
// ============================================================================
constexpr uint32_t MAX_MASK_ROW = 66560;

extern "C" __global__ __aicore__ void flash_qsa_expand_bool_mask_kernel(
    GM_ADDR top_blocks_gm,
    GM_ADDR q_pos_gm,
    GM_ADDR inv_mask_gm,
    uint32_t B,
    uint32_t S,
    uint32_t L_kv,
    uint32_t K_blk,
    uint32_t compress_ratio)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();
    uint32_t total_rows = B * S;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 72 * 1024);

    uint32_t off = 0;
    auto topBlkUb = UbAlloc<int32_t>(ubBuf, MAX_KBLK, off);
    auto rowUb    = UbAlloc<uint8_t>(ubBuf, MAX_MASK_ROW, off);

    AscendC::GlobalTensor<int32_t> tbGm, qpGm;
    tbGm.SetGlobalBuffer((__gm__ int32_t*)top_blocks_gm);
    qpGm.SetGlobalBuffer((__gm__ int32_t*)q_pos_gm);
    AscendC::GlobalTensor<uint8_t> outGm;
    outGm.SetGlobalBuffer((__gm__ uint8_t*)inv_mask_gm);

    int32_t cr_i = static_cast<int32_t>(compress_ratio);
    int32_t l_i = static_cast<int32_t>(L_kv);
    uint32_t l_pad32 = ((L_kv + 31u) / 32u) * 32u;
    uint32_t l_u16 = l_pad32 / 2u;

    for (uint32_t row = blockIdx; row < total_rows; row += blockNum) {
        uint32_t s = row % S;
        int32_t p = qpGm.GetValue(s);

        AscendC::DataCopyExtParams tbCp{1, K_blk * 4u, 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> tbPad{false, 0, 0, 0};
        AscendC::DataCopyPad(topBlkUb, tbGm[static_cast<uint64_t>(row) * K_blk], tbCp, tbPad);

        auto rowU16 = rowUb.ReinterpretCast<uint16_t>();
        AscendC::Duplicate(rowU16, static_cast<uint16_t>(0x0101u), l_u16);
        AscendC::PipeBarrier<PIPE_ALL>();

        auto rowU32 = rowUb.ReinterpretCast<uint32_t>();
        if (cr_i == 4) {
            for (uint32_t j = 0; j < K_blk; ++j) {
                int32_t blk = topBlkUb.GetValue(j);
                if (blk >= 0 && (blk + 1) * 4 - 1 <= p && (blk + 1) * 4 <= l_i) {
                    rowU32.SetValue(blk, 0u);
                }
            }
        } else {
            for (uint32_t j = 0; j < K_blk; ++j) {
                int32_t blk = topBlkUb.GetValue(j);
                if (blk >= 0 && (blk + 1) * cr_i - 1 <= p) {
                    int32_t base = blk * cr_i;
                    for (int32_t k = 0; k < cr_i && base + k < l_i; ++k) {
                        rowUb.SetValue(base + k, 0);
                    }
                }
            }
        }

        int32_t tail_start = ((p + 1) / cr_i) * cr_i;
        for (int32_t t = tail_start; t <= p && t < l_i; ++t) {
            rowUb.SetValue(t, 0);
        }

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams outCp{1, L_kv, 0, 0, 0};
        AscendC::DataCopyPad(outGm[static_cast<uint64_t>(row) * L_kv], rowUb, outCp);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

void flash_qsa_expand_bool_mask_do(
    uint32_t blockDim, void* stream,
    uint8_t* top_blocks, uint8_t* q_pos, uint8_t* inv_mask,
    uint32_t B, uint32_t S, uint32_t L_kv, uint32_t K_blk, uint32_t compress_ratio)
{
    flash_qsa_expand_bool_mask_kernel<<<blockDim, nullptr, stream>>>(
        top_blocks, q_pos, inv_mask, B, S, L_kv, K_blk, compress_ratio);
}
