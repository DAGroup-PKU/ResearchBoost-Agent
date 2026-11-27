#include <cstdint>
#include "acl/acl.h"
#include <torch/extension.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern void flash_qsa_sparse_attn_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* Q, uint8_t* K, uint8_t* V, uint8_t* top_blocks, uint8_t* q_pos, uint8_t* O,
    uint32_t B, uint32_t Hq, uint32_t S, uint32_t L_kv, uint32_t K_blk, uint32_t compress_ratio, float scale);

extern void flash_qsa_sparse_attn_splitk_do(
    uint32_t blockDim, void* stream,
    uint8_t* Q, uint8_t* K, uint8_t* V, uint8_t* top_blocks, uint8_t* q_pos,
    uint8_t* O_part, uint8_t* m_part, uint8_t* l_part,
    uint32_t B, uint32_t Hq, uint32_t S, uint32_t L_kv, uint32_t K_blk, uint32_t compress_ratio, uint32_t num_splits, float scale);

extern void flash_qsa_splitk_reduce_do(
    uint32_t blockDim, void* stream,
    uint8_t* O_part, uint8_t* m_part, uint8_t* l_part, uint8_t* O,
    uint32_t B, uint32_t Hq, uint32_t S, uint32_t num_splits);

extern void flash_qsa_indexer_relu_sum_mask_do(
    uint32_t blockDim, void* stream,
    uint8_t* raw_scores, uint8_t* q_pos, uint8_t* out_scores,
    uint32_t B, uint32_t S, uint32_t N_blk, uint32_t compress_ratio, float scale);

extern void flash_qsa_expand_bool_mask_do(
    uint32_t blockDim, void* stream,
    uint8_t* top_blocks, uint8_t* q_pos, uint8_t* inv_mask,
    uint32_t B, uint32_t S, uint32_t L_kv, uint32_t K_blk, uint32_t compress_ratio);

at::Tensor flash_qsa_sparse_attn_fwd_torch(
    const at::Tensor& Q,
    const at::Tensor& K,
    const at::Tensor& V,
    const at::Tensor& top_blocks,
    const at::Tensor& q_pos,
    int64_t compress_ratio,
    double scale)
{
    auto q = Q.contiguous();
    auto k = K.contiguous();
    auto v = V.contiguous();
    auto tb = top_blocks.to(at::kInt).contiguous();
    auto qp = q_pos.to(at::kInt).contiguous();

    int64_t B = q.size(0);
    int64_t Hq = q.size(1);
    int64_t S = q.size(2);
    int64_t D = q.size(3);
    int64_t L_kv = k.size(2);
    int64_t K_blk = tb.size(2);

    TORCH_CHECK(D == 256, "FlashQSA currently supports head_dim == 256");
    TORCH_CHECK(k.size(1) == 1 && v.size(1) == 1, "FlashQSA currently supports Hkv == 1");
    TORCH_CHECK(Hq <= 4, "FlashQSA currently supports Hq <= 4");
    TORCH_CHECK(K_blk <= 512, "FlashQSA currently supports K_blk <= 512");

    at::Tensor out = at::empty({B, Hq, S, D}, q.options());
    if (B == 0 || S == 0) return out;

    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    int64_t bs = B * S;

    if (bs < 24 && K_blk >= 32) {
        uint32_t num_splits = static_cast<uint32_t>(48 / bs);
        if (num_splits > 32) num_splits = 32;
        if (num_splits > static_cast<uint32_t>(K_blk / 8)) num_splits = static_cast<uint32_t>(K_blk / 8);
        if (num_splits < 2) num_splits = 2;

        auto opts_f = q.options().dtype(at::kFloat);
        at::Tensor o_part = at::empty({bs, static_cast<int64_t>(num_splits), Hq, D}, opts_f);
        at::Tensor m_part = at::empty({bs, static_cast<int64_t>(num_splits), Hq}, opts_f);
        at::Tensor l_part = at::empty({bs, static_cast<int64_t>(num_splits), Hq}, opts_f);

        uint32_t bd1 = static_cast<uint32_t>(bs * num_splits);
        if (bd1 > 48) bd1 = 48;
        flash_qsa_sparse_attn_splitk_do(
            bd1, aclStream,
            reinterpret_cast<uint8_t*>(q.data_ptr()),
            reinterpret_cast<uint8_t*>(k.data_ptr()),
            reinterpret_cast<uint8_t*>(v.data_ptr()),
            reinterpret_cast<uint8_t*>(tb.data_ptr()),
            reinterpret_cast<uint8_t*>(qp.data_ptr()),
            reinterpret_cast<uint8_t*>(o_part.data_ptr()),
            reinterpret_cast<uint8_t*>(m_part.data_ptr()),
            reinterpret_cast<uint8_t*>(l_part.data_ptr()),
            static_cast<uint32_t>(B), static_cast<uint32_t>(Hq), static_cast<uint32_t>(S),
            static_cast<uint32_t>(L_kv), static_cast<uint32_t>(K_blk),
            static_cast<uint32_t>(compress_ratio), num_splits, static_cast<float>(scale));

        uint32_t bd2 = static_cast<uint32_t>(bs * Hq);
        if (bd2 > 48) bd2 = 48;
        flash_qsa_splitk_reduce_do(
            bd2, aclStream,
            reinterpret_cast<uint8_t*>(o_part.data_ptr()),
            reinterpret_cast<uint8_t*>(m_part.data_ptr()),
            reinterpret_cast<uint8_t*>(l_part.data_ptr()),
            reinterpret_cast<uint8_t*>(out.data_ptr()),
            static_cast<uint32_t>(B), static_cast<uint32_t>(Hq), static_cast<uint32_t>(S),
            num_splits);
    } else {
        uint32_t bd = static_cast<uint32_t>(bs > 48 ? 48 : bs);
        flash_qsa_sparse_attn_fwd_do(
            bd, aclStream,
            reinterpret_cast<uint8_t*>(q.data_ptr()),
            reinterpret_cast<uint8_t*>(k.data_ptr()),
            reinterpret_cast<uint8_t*>(v.data_ptr()),
            reinterpret_cast<uint8_t*>(tb.data_ptr()),
            reinterpret_cast<uint8_t*>(qp.data_ptr()),
            reinterpret_cast<uint8_t*>(out.data_ptr()),
            static_cast<uint32_t>(B), static_cast<uint32_t>(Hq), static_cast<uint32_t>(S),
            static_cast<uint32_t>(L_kv), static_cast<uint32_t>(K_blk),
            static_cast<uint32_t>(compress_ratio), static_cast<float>(scale));
    }
    return out;
}

at::Tensor flash_qsa_indexer_relu_sum_mask_torch(
    const at::Tensor& raw_scores,
    const at::Tensor& q_pos,
    int64_t compress_ratio,
    double scale)
{
    auto rs = raw_scores.contiguous();
    auto qp = q_pos.to(at::kInt).contiguous();
    int64_t B = rs.size(0);
    int64_t S = rs.size(1);
    int64_t N_blk = rs.size(3);
    TORCH_CHECK(rs.size(2) == 4, "indexer_relu_sum_mask expects 4 indexer heads");

    at::Tensor out = at::empty({B, S, N_blk}, rs.options().dtype(at::kFloat));
    if (B == 0 || S == 0 || N_blk == 0) return out;

    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    int64_t rows = B * S;
    uint32_t bd = static_cast<uint32_t>(rows > 48 ? 48 : rows);
    flash_qsa_indexer_relu_sum_mask_do(
        bd, aclStream,
        reinterpret_cast<uint8_t*>(rs.data_ptr()),
        reinterpret_cast<uint8_t*>(qp.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()),
        static_cast<uint32_t>(B), static_cast<uint32_t>(S),
        static_cast<uint32_t>(N_blk), static_cast<uint32_t>(compress_ratio),
        static_cast<float>(scale));
    return out;
}

at::Tensor flash_qsa_expand_bool_mask_torch(
    const at::Tensor& top_blocks,
    const at::Tensor& q_pos,
    int64_t L_kv,
    int64_t compress_ratio)
{
    auto tb = top_blocks.to(at::kInt).contiguous();
    auto qp = q_pos.to(at::kInt).contiguous();
    int64_t B = tb.size(0);
    int64_t S = tb.size(1);
    int64_t K_blk = tb.size(2);
    TORCH_CHECK(L_kv <= 66560, "expand_bool_mask supports L_kv <= 66560");

    at::Tensor out = at::empty({B, 1, S, L_kv}, tb.options().dtype(at::kBool));
    if (B == 0 || S == 0 || L_kv == 0) return out;

    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    int64_t rows = B * S;
    uint32_t bd = static_cast<uint32_t>(rows > 48 ? 48 : rows);
    flash_qsa_expand_bool_mask_do(
        bd, aclStream,
        reinterpret_cast<uint8_t*>(tb.data_ptr()),
        reinterpret_cast<uint8_t*>(qp.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()),
        static_cast<uint32_t>(B), static_cast<uint32_t>(S),
        static_cast<uint32_t>(L_kv), static_cast<uint32_t>(K_blk),
        static_cast<uint32_t>(compress_ratio));
    return out;
}

TORCH_LIBRARY(flashqsa_cann, m) {
    m.def("sparse_attn_fwd(Tensor Q, Tensor K, Tensor V, Tensor top_blocks, Tensor q_pos, int compress_ratio, float scale) -> Tensor");
    m.def("indexer_relu_sum_mask(Tensor raw_scores, Tensor q_pos, int compress_ratio, float scale) -> Tensor");
    m.def("expand_bool_mask(Tensor top_blocks, Tensor q_pos, int L_kv, int compress_ratio) -> Tensor");
}

TORCH_LIBRARY_IMPL(flashqsa_cann, PrivateUse1, m) {
    m.impl("sparse_attn_fwd", TORCH_FN(flash_qsa_sparse_attn_fwd_torch));
    m.impl("indexer_relu_sum_mask", TORCH_FN(flash_qsa_indexer_relu_sum_mask_torch));
    m.impl("expand_bool_mask", TORCH_FN(flash_qsa_expand_bool_mask_torch));
}
