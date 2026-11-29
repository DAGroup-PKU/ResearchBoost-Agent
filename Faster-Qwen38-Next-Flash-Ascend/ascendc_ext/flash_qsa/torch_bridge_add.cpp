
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
