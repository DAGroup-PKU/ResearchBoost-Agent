#include "kernel_operator.h"

constexpr uint32_t ADAM_TILE = 4096;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAllocAdam(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

__aicore__ inline void AdamUpdateOneTensor(
    GM_ADDR p_addr, GM_ADDR g_addr, GM_ADDR m_addr, GM_ADDR v_addr,
    uint32_t N, float lr,
    float beta1, float one_minus_b1,
    float beta2, float one_minus_b2,
    float eps, float bc1_inv, float bc2_sqrt_inv,
    uint32_t blockIdx, uint32_t blockNum,
    AscendC::LocalTensor<float>& pLoc,
    AscendC::LocalTensor<float>& gLoc,
    AscendC::LocalTensor<float>& mLoc,
    AscendC::LocalTensor<float>& vLoc,
    AscendC::LocalTensor<float>& tmp1,
    AscendC::LocalTensor<float>& tmp2)
{
    if (N == 0 || lr == 0.0f) return;

    AscendC::GlobalTensor<float> pGm, gGm, mGm, vGm;
    pGm.SetGlobalBuffer((__gm__ float*)p_addr);
    gGm.SetGlobalBuffer((__gm__ float*)g_addr);
    mGm.SetGlobalBuffer((__gm__ float*)m_addr);
    vGm.SetGlobalBuffer((__gm__ float*)v_addr);

    uint32_t chunk_per_core = (N + blockNum - 1) / blockNum;
    chunk_per_core = ((chunk_per_core + 7u) / 8u) * 8u;
    uint32_t start = blockIdx * chunk_per_core;
    if (start >= N) return;
    uint32_t end = start + chunk_per_core;
    if (end > N) end = N;

    float step_size = -lr * bc1_inv;
    AscendC::DataCopyPadExtParams<float> padCp{false, 0, 0, 0.0f};

    for (uint32_t pos = start; pos < end; pos += ADAM_TILE) {
        uint32_t cnt = (pos + ADAM_TILE <= end) ? ADAM_TILE : (end - pos);
        uint32_t cnt_al = ((cnt + 7u) / 8u) * 8u;
        AscendC::DataCopyExtParams cp{1, cnt * 4u, 0, 0, 0};

        AscendC::DataCopyPad(pLoc, pGm[pos], cp, padCp);
        AscendC::DataCopyPad(gLoc, gGm[pos], cp, padCp);
        AscendC::DataCopyPad(mLoc, mGm[pos], cp, padCp);
        AscendC::DataCopyPad(vLoc, vGm[pos], cp, padCp);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

        AscendC::Muls(mLoc, mLoc, beta1, cnt_al);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(mLoc, gLoc, one_minus_b1, cnt_al);

        AscendC::Mul(tmp1, gLoc, gLoc, cnt_al);
        AscendC::Muls(vLoc, vLoc, beta2, cnt_al);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(vLoc, tmp1, one_minus_b2, cnt_al);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Sqrt(tmp1, vLoc, cnt_al);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(tmp1, tmp1, bc2_sqrt_inv, cnt_al);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(tmp1, tmp1, eps, cnt_al);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Div(tmp2, mLoc, tmp1, cnt_al);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Axpy(pLoc, tmp2, step_size, cnt_al);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);

        AscendC::DataCopyPad(pGm[pos], pLoc, cp);
        AscendC::DataCopyPad(mGm[pos], mLoc, cp);
        AscendC::DataCopyPad(vGm[pos], vLoc, cp);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    }
}

extern "C" __global__ __aicore__ void gs3d_adam_step6_kernel(
    GM_ADDR p0, GM_ADDR g0, GM_ADDR m0, GM_ADDR v0, uint32_t n0, float lr0,
    GM_ADDR p1, GM_ADDR g1, GM_ADDR m1, GM_ADDR v1, uint32_t n1, float lr1,
    GM_ADDR p2, GM_ADDR g2, GM_ADDR m2, GM_ADDR v2, uint32_t n2, float lr2,
    GM_ADDR p3, GM_ADDR g3, GM_ADDR m3, GM_ADDR v3, uint32_t n3, float lr3,
    GM_ADDR p4, GM_ADDR g4, GM_ADDR m4, GM_ADDR v4, uint32_t n4, float lr4,
    GM_ADDR p5, GM_ADDR g5, GM_ADDR m5, GM_ADDR v5, uint32_t n5, float lr5,
    float beta1, float beta2, float eps,
    float bc1_inv, float bc2_sqrt_inv)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 112 * 1024);

    uint32_t off = 0;
    auto pLoc = UbAllocAdam<float>(ubBuf, ADAM_TILE, off);
    auto gLoc = UbAllocAdam<float>(ubBuf, ADAM_TILE, off);
    auto mLoc = UbAllocAdam<float>(ubBuf, ADAM_TILE, off);
    auto vLoc = UbAllocAdam<float>(ubBuf, ADAM_TILE, off);
    auto tmp1 = UbAllocAdam<float>(ubBuf, ADAM_TILE, off);
    auto tmp2 = UbAllocAdam<float>(ubBuf, ADAM_TILE, off);

    float one_minus_b1 = 1.0f - beta1;
    float one_minus_b2 = 1.0f - beta2;

    AdamUpdateOneTensor(p0, g0, m0, v0, n0, lr0, beta1, one_minus_b1, beta2, one_minus_b2, eps, bc1_inv, bc2_sqrt_inv, blockIdx, blockNum, pLoc, gLoc, mLoc, vLoc, tmp1, tmp2);
    AdamUpdateOneTensor(p1, g1, m1, v1, n1, lr1, beta1, one_minus_b1, beta2, one_minus_b2, eps, bc1_inv, bc2_sqrt_inv, blockIdx, blockNum, pLoc, gLoc, mLoc, vLoc, tmp1, tmp2);
    AdamUpdateOneTensor(p2, g2, m2, v2, n2, lr2, beta1, one_minus_b1, beta2, one_minus_b2, eps, bc1_inv, bc2_sqrt_inv, blockIdx, blockNum, pLoc, gLoc, mLoc, vLoc, tmp1, tmp2);
    AdamUpdateOneTensor(p3, g3, m3, v3, n3, lr3, beta1, one_minus_b1, beta2, one_minus_b2, eps, bc1_inv, bc2_sqrt_inv, blockIdx, blockNum, pLoc, gLoc, mLoc, vLoc, tmp1, tmp2);
    AdamUpdateOneTensor(p4, g4, m4, v4, n4, lr4, beta1, one_minus_b1, beta2, one_minus_b2, eps, bc1_inv, bc2_sqrt_inv, blockIdx, blockNum, pLoc, gLoc, mLoc, vLoc, tmp1, tmp2);
    AdamUpdateOneTensor(p5, g5, m5, v5, n5, lr5, beta1, one_minus_b1, beta2, one_minus_b2, eps, bc1_inv, bc2_sqrt_inv, blockIdx, blockNum, pLoc, gLoc, mLoc, vLoc, tmp1, tmp2);
}

void gs3d_adam_step6_do(
    uint32_t blockDim, void* stream,
    uint8_t* p0, uint8_t* g0, uint8_t* m0, uint8_t* v0, uint32_t n0, float lr0,
    uint8_t* p1, uint8_t* g1, uint8_t* m1, uint8_t* v1, uint32_t n1, float lr1,
    uint8_t* p2, uint8_t* g2, uint8_t* m2, uint8_t* v2, uint32_t n2, float lr2,
    uint8_t* p3, uint8_t* g3, uint8_t* m3, uint8_t* v3, uint32_t n3, float lr3,
    uint8_t* p4, uint8_t* g4, uint8_t* m4, uint8_t* v4, uint32_t n4, float lr4,
    uint8_t* p5, uint8_t* g5, uint8_t* m5, uint8_t* v5, uint32_t n5, float lr5,
    float beta1, float beta2, float eps,
    float bc1_inv, float bc2_sqrt_inv)
{
    gs3d_adam_step6_kernel<<<blockDim, nullptr, stream>>>(
        p0, g0, m0, v0, n0, lr0,
        p1, g1, m1, v1, n1, lr1,
        p2, g2, m2, v2, n2, lr2,
        p3, g3, m3, v3, n3, lr3,
        p4, g4, m4, v4, n4, lr4,
        p5, g5, m5, v5, n5, lr5,
        beta1, beta2, eps, bc1_inv, bc2_sqrt_inv);
}
