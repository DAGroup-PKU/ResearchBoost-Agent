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


extern void gdn_conv1d_silu_decode_do(
    uint32_t blockDim, void* stream,
    uint8_t* proj, uint8_t* conv_state, uint8_t* conv_w, uint8_t* qkv_out,
    uint32_t B, uint32_t conv_dim, uint32_t proj_dim);

extern void gdn_recurrent_norm_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* qkv_in, uint8_t* proj, uint8_t* A_log, uint8_t* dt_bias,
    uint8_t* norm_w, uint8_t* rec_state, uint8_t* out_gm,
    uint32_t B, uint32_t Hk, uint32_t Hv, uint32_t D, float eps);

extern void moe_unpermute_add_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* ye, uint8_t* row_idx, uint8_t* probs, uint8_t* shared_out, uint8_t* out_gm,
    uint32_t B, uint32_t K, uint32_t H, uint32_t M);

extern void hc_pre_mix_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* normed, uint8_t* up_out, uint8_t* inj_logits, uint8_t* mixed_out, uint8_t* inj_out,
    uint32_t B, uint32_t H, uint32_t do_inj);

extern void hc_post_add_norm_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* hyper_in, uint8_t* x_out, uint8_t* inj, uint8_t* norm_w,
    uint8_t* hyper_out, uint8_t* normed_out,
    uint32_t B, uint32_t H, float eps);

at::Tensor gdn_decode_fused_torch(
    const at::Tensor& proj,
    at::Tensor conv_state,
    const at::Tensor& conv_w,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& norm_w,
    at::Tensor rec_state,
    int64_t Hk, int64_t Hv, double eps)
{
    auto p = proj.contiguous();
    auto cw = conv_w.contiguous();
    auto al = A_log.contiguous();
    auto dtb = dt_bias.contiguous();
    auto nw = norm_w.contiguous();
    TORCH_CHECK(p.scalar_type() == at::kBFloat16, "proj must be bf16");
    TORCH_CHECK(conv_state.is_contiguous() && conv_state.scalar_type() == at::kBFloat16, "conv_state must be contiguous bf16");
    TORCH_CHECK(rec_state.is_contiguous() && rec_state.scalar_type() == at::kFloat, "rec_state must be contiguous fp32");
    int64_t B = p.size(0);
    int64_t proj_dim = p.size(-1);
    int64_t conv_dim = conv_state.size(1);
    int64_t D = 128;
    TORCH_CHECK(conv_dim % 128 == 0 && conv_state.size(2) == 4, "conv_state shape mismatch");
    TORCH_CHECK(rec_state.size(0) == B && rec_state.size(1) == Hv && rec_state.size(2) == D && rec_state.size(3) == D, "rec_state shape mismatch");

    at::Tensor qkv_out = at::empty({B, conv_dim}, p.options());
    at::Tensor out = at::empty({B, 1, Hv * D}, p.options());
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);

    uint32_t t1 = static_cast<uint32_t>(B * (conv_dim / 128));
    uint32_t bd1 = t1 > 48 ? 48 : t1;
    gdn_conv1d_silu_decode_do(
        bd1, aclStream,
        reinterpret_cast<uint8_t*>(p.data_ptr()),
        reinterpret_cast<uint8_t*>(conv_state.data_ptr()),
        reinterpret_cast<uint8_t*>(cw.data_ptr()),
        reinterpret_cast<uint8_t*>(qkv_out.data_ptr()),
        static_cast<uint32_t>(B), static_cast<uint32_t>(conv_dim), static_cast<uint32_t>(proj_dim));

    uint32_t t2 = static_cast<uint32_t>(B * Hv);
    uint32_t bd2 = t2 > 48 ? 48 : t2;
    gdn_recurrent_norm_fused_do(
        bd2, aclStream,
        reinterpret_cast<uint8_t*>(qkv_out.data_ptr()),
        reinterpret_cast<uint8_t*>(p.data_ptr()),
        reinterpret_cast<uint8_t*>(al.data_ptr()),
        reinterpret_cast<uint8_t*>(dtb.data_ptr()),
        reinterpret_cast<uint8_t*>(nw.data_ptr()),
        reinterpret_cast<uint8_t*>(rec_state.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()),
        static_cast<uint32_t>(B), static_cast<uint32_t>(Hk), static_cast<uint32_t>(Hv),
        static_cast<uint32_t>(D), static_cast<float>(eps));
    return out;
}

at::Tensor moe_unpermute_add_fused_torch(
    const at::Tensor& ye,
    const at::Tensor& row_idx,
    const at::Tensor& probs,
    const at::Tensor& shared_out)
{
    auto ye_c = ye.contiguous();
    auto idx_c = row_idx.to(at::kInt).contiguous();
    auto pr_c = probs.to(at::kFloat).contiguous();
    auto sh_c = shared_out.contiguous();
    int64_t M = ye_c.size(0);
    int64_t H = ye_c.size(1);
    int64_t B = sh_c.size(0);
    int64_t K = pr_c.size(1);
    TORCH_CHECK(H == 2560 && K <= 32, "moe_unpermute_add_fused expects H=2560, K<=32");
    TORCH_CHECK(ye_c.scalar_type() == at::kBFloat16 && sh_c.scalar_type() == at::kBFloat16, "bf16 required");

    at::Tensor out = at::empty({B, H}, sh_c.options());
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    uint32_t tasks = static_cast<uint32_t>(B * (H / 640));
    uint32_t bd = tasks > 48 ? 48 : tasks;
    moe_unpermute_add_fused_do(
        bd, aclStream,
        reinterpret_cast<uint8_t*>(ye_c.data_ptr()),
        reinterpret_cast<uint8_t*>(idx_c.data_ptr()),
        reinterpret_cast<uint8_t*>(pr_c.data_ptr()),
        reinterpret_cast<uint8_t*>(sh_c.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()),
        static_cast<uint32_t>(B), static_cast<uint32_t>(K),
        static_cast<uint32_t>(H), static_cast<uint32_t>(M));
    return out;
}

std::tuple<at::Tensor, at::Tensor> hc_pre_mix_fused_torch(
    const at::Tensor& normed,
    const at::Tensor& up_out,
    const at::Tensor& inj_logits)
{
    auto n_c = normed.contiguous();
    auto u_c = up_out.contiguous();
    auto i_c = inj_logits.contiguous();
    int64_t B = n_c.size(0);
    int64_t H = 2560;
    TORCH_CHECK(n_c.numel() == B * 4 * H && u_c.numel() == B * 4 * H, "hc_pre_mix_fused shape mismatch");
    at::Tensor mixed = at::empty({B, 1, H}, n_c.options());
    at::Tensor inj = at::empty({B, 1, 4}, n_c.options());
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    uint32_t tasks = static_cast<uint32_t>(B * (H / 640));
    uint32_t bd = tasks > 48 ? 48 : tasks;
    hc_pre_mix_fused_do(
        bd, aclStream,
        reinterpret_cast<uint8_t*>(n_c.data_ptr()),
        reinterpret_cast<uint8_t*>(u_c.data_ptr()),
        reinterpret_cast<uint8_t*>(i_c.data_ptr()),
        reinterpret_cast<uint8_t*>(mixed.data_ptr()),
        reinterpret_cast<uint8_t*>(inj.data_ptr()),
        static_cast<uint32_t>(B), static_cast<uint32_t>(H), 1u);
    return std::make_tuple(mixed, inj);
}

std::tuple<at::Tensor, at::Tensor> hc_post_add_norm_fused_torch(
    const at::Tensor& hyper_in,
    const at::Tensor& x_out,
    const at::Tensor& inj,
    const at::Tensor& norm_w,
    double eps)
{
    auto hi_c = hyper_in.contiguous();
    auto x_c = x_out.contiguous();
    auto i_c = inj.contiguous();
    auto nw_c = norm_w.contiguous();
    int64_t B = hi_c.size(0);
    int64_t H = 2560;
    TORCH_CHECK(hi_c.numel() == B * 4 * H && x_c.numel() == B * H && nw_c.numel() == 4 * H, "hc_post_add_norm_fused shape mismatch");
    at::Tensor h_out = at::empty_like(hi_c);
    at::Tensor n_out = at::empty_like(hi_c);
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    uint32_t tasks = static_cast<uint32_t>(B * 4);
    uint32_t bd = tasks > 48 ? 48 : tasks;
    hc_post_add_norm_fused_do(
        bd, aclStream,
        reinterpret_cast<uint8_t*>(hi_c.data_ptr()),
        reinterpret_cast<uint8_t*>(x_c.data_ptr()),
        reinterpret_cast<uint8_t*>(i_c.data_ptr()),
        reinterpret_cast<uint8_t*>(nw_c.data_ptr()),
        reinterpret_cast<uint8_t*>(h_out.data_ptr()),
        reinterpret_cast<uint8_t*>(n_out.data_ptr()),
        static_cast<uint32_t>(B), static_cast<uint32_t>(H), static_cast<float>(eps));
    return std::make_tuple(h_out, n_out);
}


extern void qsa_indexer_update_rope_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* qk, uint8_t* raw_keys, uint8_t* block_keys,
    uint8_t* cos_cache, uint8_t* sin_cache,
    uint8_t* q_norm_w, uint8_t* k_norm_w, uint8_t* pos_buf, uint8_t* q_out,
    uint32_t B, uint32_t max_seq, uint32_t max_blk, uint32_t cr, float eps, uint32_t in_stride);

extern void qsa_qkv_norm_rope_kvcopy_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* qkv, uint8_t* q_norm_w, uint8_t* k_norm_w,
    uint8_t* cos_cache, uint8_t* sin_cache, uint8_t* pos_buf,
    uint8_t* k_cache, uint8_t* v_cache, uint8_t* q_out, uint8_t* gate_out,
    uint32_t B, uint32_t max_seq, float eps, uint32_t in_stride, uint32_t in_off);

at::Tensor qsa_indexer_update_rope_fused_torch(
    const at::Tensor& qk,
    at::Tensor raw_keys,
    at::Tensor block_keys,
    const at::Tensor& cos_cache,
    const at::Tensor& sin_cache,
    const at::Tensor& q_norm_w,
    const at::Tensor& k_norm_w,
    const at::Tensor& pos_buf,
    int64_t cr, double eps)
{
    auto qk_c = qk.contiguous();
    auto cos_c = cos_cache.contiguous();
    auto sin_c = sin_cache.contiguous();
    auto qw_c = q_norm_w.contiguous();
    auto kw_c = k_norm_w.contiguous();
    auto pos_c = pos_buf.to(at::kInt).contiguous();
    int64_t B = qk_c.size(0);
    int64_t max_seq = raw_keys.size(1);
    int64_t max_blk = block_keys.size(1);
    int64_t in_stride = qk_c.size(-1); TORCH_CHECK((in_stride == 640 || in_stride == 2688) && raw_keys.is_contiguous() && block_keys.is_contiguous(), "qsa_indexer_update_rope shape mismatch");
    at::Tensor q_out = at::empty({B, 4, 128}, qk_c.options());
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    qsa_indexer_update_rope_fused_do(
        static_cast<uint32_t>(B), aclStream,
        reinterpret_cast<uint8_t*>(qk_c.data_ptr()),
        reinterpret_cast<uint8_t*>(raw_keys.data_ptr()),
        reinterpret_cast<uint8_t*>(block_keys.data_ptr()),
        reinterpret_cast<uint8_t*>(cos_c.data_ptr()),
        reinterpret_cast<uint8_t*>(sin_c.data_ptr()),
        reinterpret_cast<uint8_t*>(qw_c.data_ptr()),
        reinterpret_cast<uint8_t*>(kw_c.data_ptr()),
        reinterpret_cast<uint8_t*>(pos_c.data_ptr()),
        reinterpret_cast<uint8_t*>(q_out.data_ptr()),
        static_cast<uint32_t>(B), static_cast<uint32_t>(max_seq),
        static_cast<uint32_t>(max_blk), static_cast<uint32_t>(cr), static_cast<float>(eps), static_cast<uint32_t>(in_stride));
    return q_out;
}

std::tuple<at::Tensor, at::Tensor> qsa_qkv_norm_rope_kvcopy_fused_torch(
    const at::Tensor& qkv,
    const at::Tensor& q_norm_w,
    const at::Tensor& k_norm_w,
    const at::Tensor& cos_cache,
    const at::Tensor& sin_cache,
    const at::Tensor& pos_buf,
    at::Tensor k_cache,
    at::Tensor v_cache,
    double eps)
{
    auto qkv_c = qkv.contiguous();
    auto qw_c = q_norm_w.contiguous();
    auto kw_c = k_norm_w.contiguous();
    auto cos_c = cos_cache.contiguous();
    auto sin_c = sin_cache.contiguous();
    auto pos_c = pos_buf.to(at::kInt).contiguous();
    int64_t B = qkv_c.size(0);
    int64_t max_seq = k_cache.size(2);
    int64_t in_stride = qkv_c.size(-1); int64_t in_off = (in_stride == 2688) ? 640 : 0; TORCH_CHECK((in_stride == 2048 || in_stride == 2688) && k_cache.is_contiguous() && v_cache.is_contiguous(), "qsa_qkv_norm_rope_kvcopy shape mismatch");
    at::Tensor q_out = at::empty({B, 3, 1, 256}, qkv_c.options());
    at::Tensor gate_out = at::empty({B, 1, 768}, qkv_c.options());
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    qsa_qkv_norm_rope_kvcopy_fused_do(
        static_cast<uint32_t>(B), aclStream,
        reinterpret_cast<uint8_t*>(qkv_c.data_ptr()),
        reinterpret_cast<uint8_t*>(qw_c.data_ptr()),
        reinterpret_cast<uint8_t*>(kw_c.data_ptr()),
        reinterpret_cast<uint8_t*>(cos_c.data_ptr()),
        reinterpret_cast<uint8_t*>(sin_c.data_ptr()),
        reinterpret_cast<uint8_t*>(pos_c.data_ptr()),
        reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
        reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
        reinterpret_cast<uint8_t*>(q_out.data_ptr()),
        reinterpret_cast<uint8_t*>(gate_out.data_ptr()),
        static_cast<uint32_t>(B), static_cast<uint32_t>(max_seq), static_cast<float>(eps), static_cast<uint32_t>(in_stride), static_cast<uint32_t>(in_off));
    return std::make_tuple(q_out, gate_out);
}


extern void moe_route_local_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* router_logits, uint8_t* x_in, uint8_t* exp_x_out,
    uint8_t* row_idx_out, uint8_t* topk_w_out, uint8_t* group_list_out,
    uint8_t* topk_ids_pad,
    uint32_t B, uint32_t E_tot, uint32_t K, uint32_t H, uint32_t e0, uint32_t e1, uint32_t rl_stride);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> moe_route_local_fused_torch(
    const at::Tensor& router_logits,
    const at::Tensor& x,
    int64_t K, int64_t e0, int64_t e1)
{
    at::Tensor rl_c = (router_logits.dim() == 2 && router_logits.stride(1) == 1) ? router_logits : router_logits.contiguous();
    auto x_c = x.contiguous();
    int64_t B = x_c.size(0);
    int64_t H = x_c.size(1);
    int64_t E_tot = rl_c.size(1);
    int64_t rl_stride = rl_c.stride(0);
    int64_t E_loc = e1 - e0;
    TORCH_CHECK(B <= 16 && E_tot == 512 && H == 2560 && E_loc == 64 && K <= 16 && rl_stride >= E_tot, "moe_route_local_fused shape mismatch");
    at::Tensor exp_x = at::empty({B * K, H}, x_c.options());
    at::Tensor row_idx = at::empty({B, K}, x_c.options().dtype(at::kInt));
    at::Tensor topk_w = at::empty({B, K}, x_c.options().dtype(at::kFloat));
    at::Tensor group_list = at::empty({E_loc}, x_c.options().dtype(at::kLong));
    at::Tensor topk_ids_pad = at::empty({B, 16}, x_c.options().dtype(at::kInt));
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    moe_route_local_fused_do(
        static_cast<uint32_t>(B), aclStream,
        reinterpret_cast<uint8_t*>(rl_c.data_ptr()),
        reinterpret_cast<uint8_t*>(x_c.data_ptr()),
        reinterpret_cast<uint8_t*>(exp_x.data_ptr()),
        reinterpret_cast<uint8_t*>(row_idx.data_ptr()),
        reinterpret_cast<uint8_t*>(topk_w.data_ptr()),
        reinterpret_cast<uint8_t*>(group_list.data_ptr()),
        reinterpret_cast<uint8_t*>(topk_ids_pad.data_ptr()),
        static_cast<uint32_t>(B), static_cast<uint32_t>(E_tot),
        static_cast<uint32_t>(K), static_cast<uint32_t>(H),
        static_cast<uint32_t>(e0), static_cast<uint32_t>(e1),
        static_cast<uint32_t>(rl_stride));
    return std::make_tuple(exp_x, row_idx, topk_w, group_list);
}


extern void qsa_gather_sparse_kv_do(
    uint32_t blockDim, void* stream,
    uint8_t* K_gm, uint8_t* V_gm, uint8_t* tb_gm, uint8_t* pos_gm,
    uint8_t* K_out_gm, uint8_t* V_out_gm, uint8_t* mask_out_gm,
    uint32_t B, uint32_t L_kv, uint32_t K_blk, uint32_t cr);

std::tuple<at::Tensor, at::Tensor, at::Tensor> qsa_gather_sparse_kv_torch(
    const at::Tensor& K,
    const at::Tensor& V,
    const at::Tensor& top_blocks,
    const at::Tensor& pos_buf,
    int64_t cr)
{
    auto k_c = K.contiguous();
    auto v_c = V.contiguous();
    auto tb_c = top_blocks.to(at::kInt).contiguous();
    auto pos_c = pos_buf.to(at::kInt).contiguous();
    int64_t B = k_c.size(0);
    int64_t L_kv = k_c.size(2);
    int64_t K_blk = tb_c.size(2);
    TORCH_CHECK(B <= 8 && k_c.size(1) == 1 && k_c.size(3) == 256 && K_blk == 512 && cr == 4, "qsa_gather_sparse_kv shape mismatch");
    at::Tensor k_out = at::empty({B, 1, 2056, 256}, k_c.options());
    at::Tensor v_out = at::empty({B, 1, 2056, 256}, v_c.options());
    at::Tensor mask_out = at::empty({B, 1, 1, 2056}, k_c.options().dtype(at::kBool));
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    qsa_gather_sparse_kv_do(
        static_cast<uint32_t>(B * 6), aclStream,
        reinterpret_cast<uint8_t*>(k_c.data_ptr()),
        reinterpret_cast<uint8_t*>(v_c.data_ptr()),
        reinterpret_cast<uint8_t*>(tb_c.data_ptr()),
        reinterpret_cast<uint8_t*>(pos_c.data_ptr()),
        reinterpret_cast<uint8_t*>(k_out.data_ptr()),
        reinterpret_cast<uint8_t*>(v_out.data_ptr()),
        reinterpret_cast<uint8_t*>(mask_out.data_ptr()),
        static_cast<uint32_t>(B), static_cast<uint32_t>(L_kv),
        static_cast<uint32_t>(K_blk), static_cast<uint32_t>(cr));
    return std::make_tuple(k_out, v_out, mask_out);
}


extern void hc_silu_slice_fused_do(uint32_t blockDim, void* stream, uint8_t* proj, uint8_t* out_gm, uint32_t B);
extern void hc_pre_mix_from_proj_fused_do(uint32_t blockDim, void* stream, uint8_t* normed, uint8_t* up_out, uint8_t* proj, uint8_t* mixed_out, uint8_t* inj_out, uint32_t B, uint32_t H);
extern void qsa_out_gate_fused_do(uint32_t blockDim, void* stream, uint8_t* attn_out, uint8_t* gate, uint8_t* out_gm, uint32_t B);
extern void gdn_decode_single_do(uint32_t blockDim, void* stream, uint8_t* proj, uint8_t* conv_state, uint8_t* conv_w, uint8_t* A_log, uint8_t* dt_bias, uint8_t* norm_w, uint8_t* rec_state, uint8_t* out_gm, uint32_t B, uint32_t Hk, uint32_t Hv, float eps);

at::Tensor hc_silu_slice_fused_torch(const at::Tensor& proj) {
    auto p = proj.contiguous();
    int64_t B = p.size(0);
    TORCH_CHECK(p.numel() == B * 324, "hc_silu_slice expects [B, 1, 324]");
    at::Tensor out = at::empty({B, 1, 320}, p.options());
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    hc_silu_slice_fused_do(static_cast<uint32_t>(B), aclStream,
        reinterpret_cast<uint8_t*>(p.data_ptr()), reinterpret_cast<uint8_t*>(out.data_ptr()), static_cast<uint32_t>(B));
    return out;
}

std::tuple<at::Tensor, at::Tensor> hc_pre_mix_from_proj_fused_torch(
    const at::Tensor& normed, const at::Tensor& up_out, const at::Tensor& proj)
{
    auto n_c = normed.contiguous();
    auto u_c = up_out.contiguous();
    auto p_c = proj.contiguous();
    int64_t B = n_c.size(0);
    int64_t H = 2560;
    TORCH_CHECK(n_c.numel() == B * 4 * H && u_c.numel() == B * 4 * H && p_c.numel() == B * 324, "hc_pre_mix_from_proj shape mismatch");
    at::Tensor mixed = at::empty({B, 1, H}, n_c.options());
    at::Tensor inj = at::empty({B, 1, 4}, n_c.options());
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    uint32_t bd = static_cast<uint32_t>(B * 4 > 48 ? 48 : B * 4);
    hc_pre_mix_from_proj_fused_do(bd, aclStream,
        reinterpret_cast<uint8_t*>(n_c.data_ptr()), reinterpret_cast<uint8_t*>(u_c.data_ptr()),
        reinterpret_cast<uint8_t*>(p_c.data_ptr()), reinterpret_cast<uint8_t*>(mixed.data_ptr()),
        reinterpret_cast<uint8_t*>(inj.data_ptr()), static_cast<uint32_t>(B), static_cast<uint32_t>(H));
    return std::make_tuple(mixed, inj);
}

at::Tensor qsa_out_gate_fused_torch(const at::Tensor& attn_out, const at::Tensor& gate) {
    auto a_c = attn_out.contiguous();
    auto g_c = gate.contiguous();
    int64_t B = a_c.size(0);
    TORCH_CHECK(a_c.numel() == B * 768 && g_c.numel() == B * 768, "qsa_out_gate shape mismatch");
    at::Tensor out = at::empty({B, 1, 768}, a_c.options());
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    qsa_out_gate_fused_do(static_cast<uint32_t>(B), aclStream,
        reinterpret_cast<uint8_t*>(a_c.data_ptr()), reinterpret_cast<uint8_t*>(g_c.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()), static_cast<uint32_t>(B));
    return out;
}

at::Tensor gdn_decode_single_torch(
    const at::Tensor& proj, at::Tensor conv_state_tm, const at::Tensor& conv_w_tm,
    const at::Tensor& A_log, const at::Tensor& dt_bias, const at::Tensor& norm_w,
    at::Tensor rec_state, int64_t Hk, int64_t Hv, double eps)
{
    auto p = proj.contiguous();
    auto cw = conv_w_tm.contiguous();
    auto al = A_log.contiguous();
    auto dtb = dt_bias.contiguous();
    auto nw = norm_w.contiguous();
    int64_t B = p.size(0);
    TORCH_CHECK(conv_state_tm.is_contiguous() && rec_state.is_contiguous(), "states must be contiguous");
    TORCH_CHECK(conv_state_tm.numel() == B * Hv * 3 * 4 * 128 && cw.numel() == Hv * 3 * 4 * 128, "conv_state_tm shape mismatch");
    at::Tensor out = at::empty({B, 1, Hv * 128}, p.options());
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    gdn_decode_single_do(static_cast<uint32_t>(B * Hv), aclStream,
        reinterpret_cast<uint8_t*>(p.data_ptr()), reinterpret_cast<uint8_t*>(conv_state_tm.data_ptr()),
        reinterpret_cast<uint8_t*>(cw.data_ptr()), reinterpret_cast<uint8_t*>(al.data_ptr()),
        reinterpret_cast<uint8_t*>(dtb.data_ptr()), reinterpret_cast<uint8_t*>(nw.data_ptr()),
        reinterpret_cast<uint8_t*>(rec_state.data_ptr()), reinterpret_cast<uint8_t*>(out.data_ptr()),
        static_cast<uint32_t>(B), static_cast<uint32_t>(Hk), static_cast<uint32_t>(Hv), static_cast<float>(eps));
    return out;
}

extern void moe_unpermute_add_gated_fused_do(
    uint32_t blockDim, void* stream,
    uint8_t* ye, uint8_t* row_idx, uint8_t* probs, uint8_t* shared_out, uint8_t* gate_src, uint8_t* out_gm,
    uint32_t B, uint32_t K, uint32_t H, uint32_t M, uint32_t gate_stride, uint32_t gate_col);

at::Tensor moe_unpermute_add_gated_fused_torch(
    const at::Tensor& ye,
    const at::Tensor& row_idx,
    const at::Tensor& probs,
    const at::Tensor& shared_out,
    const at::Tensor& gate_src,
    int64_t gate_col)
{
    auto ye_c = ye.contiguous();
    auto idx_c = row_idx.to(at::kInt).contiguous();
    auto pr_c = probs.to(at::kFloat).contiguous();
    auto sh_c = shared_out.contiguous();
    at::Tensor g_c = (gate_src.dim() == 2 && gate_src.stride(1) == 1) ? gate_src : gate_src.contiguous();
    int64_t M = ye_c.size(0);
    int64_t H = ye_c.size(1);
    int64_t B = sh_c.size(0);
    int64_t K = pr_c.size(1);
    int64_t g_stride = g_c.stride(0);
    TORCH_CHECK(H == 2560 && K <= 32 && gate_col >= 0 && gate_col < g_c.size(1), "moe_unpermute_add_gated_fused shape mismatch");
    TORCH_CHECK(ye_c.scalar_type() == at::kBFloat16 && sh_c.scalar_type() == at::kBFloat16 && g_c.scalar_type() == at::kBFloat16, "bf16 required");
    at::Tensor out = at::empty({B, H}, sh_c.options());
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    uint32_t tasks = static_cast<uint32_t>(B * (H / 640));
    uint32_t bd = tasks > 48 ? 48 : tasks;
    moe_unpermute_add_gated_fused_do(
        bd, aclStream,
        reinterpret_cast<uint8_t*>(ye_c.data_ptr()),
        reinterpret_cast<uint8_t*>(idx_c.data_ptr()),
        reinterpret_cast<uint8_t*>(pr_c.data_ptr()),
        reinterpret_cast<uint8_t*>(sh_c.data_ptr()),
        reinterpret_cast<uint8_t*>(g_c.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()),
        static_cast<uint32_t>(B), static_cast<uint32_t>(K),
        static_cast<uint32_t>(H), static_cast<uint32_t>(M),
        static_cast<uint32_t>(g_stride), static_cast<uint32_t>(gate_col));
    return out;
}

TORCH_LIBRARY(flashqsa_cann, m) {
    m.def("sparse_attn_fwd(Tensor Q, Tensor K, Tensor V, Tensor top_blocks, Tensor q_pos, int compress_ratio, float scale) -> Tensor");
    m.def("indexer_relu_sum_mask(Tensor raw_scores, Tensor q_pos, int compress_ratio, float scale) -> Tensor");
    m.def("expand_bool_mask(Tensor top_blocks, Tensor q_pos, int L_kv, int compress_ratio) -> Tensor");
    m.def("gdn_decode_fused(Tensor proj, Tensor conv_state, Tensor conv_w, Tensor A_log, Tensor dt_bias, Tensor norm_w, Tensor rec_state, int Hk, int Hv, float eps) -> Tensor");
    m.def("moe_unpermute_add_fused(Tensor ye, Tensor row_idx, Tensor probs, Tensor shared_out) -> Tensor");
    m.def("hc_pre_mix_fused(Tensor normed, Tensor up_out, Tensor inj_logits) -> (Tensor, Tensor)");
    m.def("qsa_indexer_update_rope_fused(Tensor qk, Tensor raw_keys, Tensor block_keys, Tensor cos_cache, Tensor sin_cache, Tensor q_norm_w, Tensor k_norm_w, Tensor pos_buf, int cr, float eps) -> Tensor");
    m.def("qsa_qkv_norm_rope_kvcopy_fused(Tensor qkv, Tensor q_norm_w, Tensor k_norm_w, Tensor cos_cache, Tensor sin_cache, Tensor pos_buf, Tensor k_cache, Tensor v_cache, float eps) -> (Tensor, Tensor)");
    m.def("moe_route_local_fused(Tensor router_logits, Tensor x, int K, int e0, int e1) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("qsa_gather_sparse_kv(Tensor K, Tensor V, Tensor top_blocks, Tensor pos_buf, int cr) -> (Tensor, Tensor, Tensor)");
    m.def("hc_silu_slice_fused(Tensor proj) -> Tensor");
    m.def("hc_pre_mix_from_proj_fused(Tensor normed, Tensor up_out, Tensor proj) -> (Tensor, Tensor)");
    m.def("qsa_out_gate_fused(Tensor attn_out, Tensor gate) -> Tensor");
    m.def("gdn_decode_single(Tensor proj, Tensor conv_state_tm, Tensor conv_w_tm, Tensor A_log, Tensor dt_bias, Tensor norm_w, Tensor rec_state, int Hk, int Hv, float eps) -> Tensor");
    m.def("hc_post_add_norm_fused(Tensor hyper_in, Tensor x_out, Tensor inj, Tensor norm_w, float eps) -> (Tensor, Tensor)");
    m.def("moe_unpermute_add_gated_fused(Tensor ye, Tensor row_idx, Tensor probs, Tensor shared_out, Tensor gate_src, int gate_col) -> Tensor");
}

TORCH_LIBRARY_IMPL(flashqsa_cann, PrivateUse1, m) {
    m.impl("sparse_attn_fwd", TORCH_FN(flash_qsa_sparse_attn_fwd_torch));
    m.impl("indexer_relu_sum_mask", TORCH_FN(flash_qsa_indexer_relu_sum_mask_torch));
    m.impl("expand_bool_mask", TORCH_FN(flash_qsa_expand_bool_mask_torch));
    m.impl("gdn_decode_fused", TORCH_FN(gdn_decode_fused_torch));
    m.impl("moe_unpermute_add_fused", TORCH_FN(moe_unpermute_add_fused_torch));
    m.impl("hc_pre_mix_fused", TORCH_FN(hc_pre_mix_fused_torch));
    m.impl("qsa_indexer_update_rope_fused", TORCH_FN(qsa_indexer_update_rope_fused_torch));
    m.impl("qsa_qkv_norm_rope_kvcopy_fused", TORCH_FN(qsa_qkv_norm_rope_kvcopy_fused_torch));
    m.impl("moe_route_local_fused", TORCH_FN(moe_route_local_fused_torch));
    m.impl("qsa_gather_sparse_kv", TORCH_FN(qsa_gather_sparse_kv_torch));
    m.impl("hc_silu_slice_fused", TORCH_FN(hc_silu_slice_fused_torch));
    m.impl("hc_pre_mix_from_proj_fused", TORCH_FN(hc_pre_mix_from_proj_fused_torch));
    m.impl("qsa_out_gate_fused", TORCH_FN(qsa_out_gate_fused_torch));
    m.impl("gdn_decode_single", TORCH_FN(gdn_decode_single_torch));
    m.impl("hc_post_add_norm_fused", TORCH_FN(hc_post_add_norm_fused_torch));
    m.impl("moe_unpermute_add_gated_fused", TORCH_FN(moe_unpermute_add_gated_fused_torch));
}
