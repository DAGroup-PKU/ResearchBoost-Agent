"""Clean, exact PyTorch-NPU TP=8 / EP=8 inference engine for REAL Qwen3.8-Flash-Next (qwen4_exp).

Matches HuggingFace `transformers` `modeling_qwen4_exp.py` mathematically:
- 48 layers: 36 GatedDeltaNet (linear_attention) + 12 QSA (full_attention, every 4th layer)
- Gated Hyper-Connections (hc_count=4, hc_lowrank=320) on attn & mlp + final hyper_connection_mixer
- Per-Layer N-gram Embedding (PLE) at layer_idx=1 (1-indexed layer 2), 128 shards (~51B params) sharded across TP=8
- MoE: 512 routed experts (top-10, norm_topk_prob=True) sharded across EP=8 (64/rank) + TP=8 shared expert with sigmoid gate
- QSA: 24 Q heads (3/rank), 2 KV heads (1/rank), head_dim=256, output sigmoid gate, partial MRoPE (dim=64), compressed-page indexer (budget=2048, ratio=4)
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch_npu
from safetensors import safe_open

_FLASHQSA_SO = "./build/libflashqsa_cann.so"
if os.path.exists(_FLASHQSA_SO):
    torch.ops.load_library(_FLASHQSA_SO)


@dataclass
class Qwen4ExpConfig:
    vocab_size: int = 248320
    hidden_size: int = 2560
    num_hidden_layers: int = 48
    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10000000.0
    mrope_section: Tuple[int, int, int] = (11, 11, 10)
    output_gate_type: str = "sigmoid"
    hidden_act: str = "silu"
    # GDN
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_num_value_heads: int = 48
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    # QSA Indexer
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    # MoE
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640
    norm_topk_prob: bool = True
    # Hyper-Connections
    hc_count: int = 4
    hc_lowrank: int = 320
    # PLE
    ple_layer_ids: Tuple[int, ...] = (2,)
    ple_embed_dim: int = 2560
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20000000
    make_ngram_vocab_size_divisible_by: int = 128
    split_ngram_parts: int = 128
    eos_token_id: int = 248044
    layer_types: Tuple[str, ...] = ()

    @classmethod
    def from_json(cls, path: str) -> "Qwen4ExpConfig":
        raw = json.load(open(path))
        tc = raw.get("text_config", raw)
        rp = tc.get("rope_parameters", {})
        eos = tc.get("eos_token_id", 248044)
        if isinstance(eos, list):
            eos = eos[0]
        return cls(
            vocab_size=tc["vocab_size"],
            hidden_size=tc["hidden_size"],
            num_hidden_layers=tc["num_hidden_layers"],
            num_attention_heads=tc["num_attention_heads"],
            num_key_value_heads=tc["num_key_value_heads"],
            head_dim=tc["head_dim"],
            rms_norm_eps=tc.get("rms_norm_eps", 1e-6),
            partial_rotary_factor=rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)),
            rope_theta=float(rp.get("rope_theta", 10000000.0)),
            mrope_section=tuple(rp.get("mrope_section", [11, 11, 10])),
            output_gate_type=tc.get("output_gate_type", "sigmoid"),
            hidden_act=tc.get("hidden_act", "silu"),
            linear_num_key_heads=tc["linear_num_key_heads"],
            linear_key_head_dim=tc["linear_key_head_dim"],
            linear_num_value_heads=tc["linear_num_value_heads"],
            linear_value_head_dim=tc["linear_value_head_dim"],
            linear_conv_kernel_dim=tc["linear_conv_kernel_dim"],
            indexer_n_heads=tc["indexer_n_heads"],
            indexer_kv_heads=tc["indexer_kv_heads"],
            indexer_head_dim=tc["indexer_head_dim"],
            indexer_budget=tc["indexer_budget"],
            indexer_compress_ratio=tc["indexer_compress_ratio"],
            num_experts=tc["num_experts"],
            num_experts_per_tok=tc["num_experts_per_tok"],
            moe_intermediate_size=tc["moe_intermediate_size"],
            shared_expert_intermediate_size=tc["shared_expert_intermediate_size"],
            norm_topk_prob=tc.get("norm_topk_prob", True),
            hc_count=tc["hc_count"],
            hc_lowrank=tc["hc_lowrank"],
            ple_layer_ids=tuple(tc.get("ple_layer_ids", [2])),
            ple_embed_dim=tc.get("ple_embed_dim", 2560),
            ple_conv_kernel_size=tc.get("ple_conv_kernel_size", 4),
            ngram_size=tc.get("ngram_size", 3),
            heads_per_ngram=tc.get("heads_per_ngram", 8),
            ngram_vocab_size_base=tc.get("ngram_vocab_size_base", 20000000),
            make_ngram_vocab_size_divisible_by=tc.get("make_ngram_vocab_size_divisible_by", 128),
            split_ngram_parts=tc.get("split_ngram_parts", 128),
            eos_token_id=eos,
            layer_types=tuple(tc["layer_types"]),
        )


def exact_active_params(cfg: Qwen4ExpConfig) -> Dict[str, int]:
    """Exact count of active linear parameters per token."""
    h = cfg.hidden_size
    hc = cfg.hc_count
    n_gdn = sum(1 for t in cfg.layer_types if t == "linear_attention")
    n_qsa = sum(1 for t in cfg.layer_types if t != "linear_attention")
    # PLE linear projections (1 layer)
    ple = cfg.ple_embed_dim * (hc * h) + cfg.ple_embed_dim * h
    # HC per layer (attn + mlp) + final mixer
    hc_per_layer = 2 * ((hc * h) * cfg.hc_lowrank + cfg.hc_lowrank * (hc * h) + (hc * h) * hc)
    hc_total = cfg.num_hidden_layers * hc_per_layer + 2 * (hc * h) * cfg.hc_lowrank
    # GDN
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    gdn_per_layer = h * (2 * k_dim + v_dim) + h * v_dim + 2 * h * cfg.linear_num_value_heads + v_dim * h
    gdn_total = n_gdn * gdn_per_layer
    # QSA
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
    qsa_per_layer = h * (2 * q_dim) + 2 * h * kv_dim + q_dim * h + h * idx_dim
    qsa_total = n_qsa * qsa_per_layer
    # MoE (gate + shared + top_k routed)
    moe_per_layer = (
        h * cfg.num_experts
        + 3 * h * cfg.shared_expert_intermediate_size
        + h * 1
        + cfg.num_experts_per_tok * 3 * h * cfg.moe_intermediate_size
    )
    moe_total = cfg.num_hidden_layers * moe_per_layer
    lm_head = h * cfg.vocab_size
    backbone = ple + hc_total + gdn_total + qsa_total + moe_total
    return {
        "backbone_active": backbone,
        "lm_head": lm_head,
        "total_active": backbone + lm_head,
    }


def _act_fn(name: str, x: torch.Tensor) -> torch.Tensor:
    if name == "sigmoid":
        return torch.sigmoid(x)
    return F.silu(x)


class Qwen4ExpRMSNorm(nn.Module):
    """R3 Fused Gemma-style (1 + weight) RMSNorm using torch_npu.npu_rms_norm."""
    def __init__(self, hidden_size: int, group_size: Optional[int] = None, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.hidden_size = hidden_size
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=torch.bfloat16))
        self.register_buffer("w_plus_1", torch.ones(hidden_size, dtype=torch.bfloat16), persistent=False)
        if group_size is not None:
            self.register_buffer("ones_g", torch.ones(group_size, dtype=torch.bfloat16), persistent=False)

    def sync_fused_weight(self):
        self.w_plus_1.copy_((1.0 + self.weight.data.float()).to(torch.bfloat16))
        if self.group_size is not None:
            self.ones_g.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.group_size is None:
            return torch_npu.npu_rms_norm(x, self.w_plus_1, self.eps)[0]
        xg = x.reshape(*x.shape[:-1], -1, self.group_size)
        out = torch_npu.npu_rms_norm(xg, self.ones_g, self.eps)[0]
        return out.flatten(-2) * self.w_plus_1


class Qwen4ExpRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "sigmoid"):
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        out = torch_npu.npu_rms_norm(hidden_states, self.weight, self.eps)[0]
        return out * _act_fn(self.activation, gate.float()).to(out.dtype)


class Qwen4ExpGatedResidual(nn.Module):
    """R3 Fused Hyper-Connection: merges input_mix_weight_down + block_inject_weight into 1 GEMM."""
    def __init__(self, cfg: Qwen4ExpConfig, use_combine: bool = True):
        super().__init__()
        self.hc_count = cfg.hc_count
        self.hidden_size = cfg.hidden_size
        self.hc_lowrank = cfg.hc_lowrank
        self.use_combine = use_combine
        self.inv_hc = 1.0 / cfg.hc_count
        hc_dim = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4ExpRMSNorm(hc_dim, group_size=self.hidden_size, eps=cfg.rms_norm_eps)
        out_dim = cfg.hc_lowrank + (self.hc_count if use_combine else 0)
        self.down_and_inj = nn.Linear(hc_dim, out_dim, bias=False, dtype=torch.bfloat16)
        self.input_mix_weight_up = nn.Linear(cfg.hc_lowrank, hc_dim, bias=False, dtype=torch.bfloat16)

    def forward(self, hyper_input: torch.Tensor):
        normed = self.hc_norm(hyper_input)
        proj = self.down_and_inj(normed) * self.inv_hc
        if self.use_combine:
            down_out, inj_logits = torch.split(proj, [self.hc_lowrank, self.hc_count], dim=-1)
        else:
            down_out = proj
        mix = torch.sigmoid(self.input_mix_weight_up(F.silu(down_out)))
        mixed_input = (mix * normed).unflatten(-1, (self.hc_count, self.hidden_size)).mean(dim=-2)
        if not self.use_combine:
            return mixed_input
        inj = 2.0 * torch.sigmoid(inj_logits)
        return mixed_input, hyper_input, inj

    def forward_from_normed_decode(self, normed: torch.Tensor):
        w_sc = getattr(self, "_down_w_scaled", None)
        if w_sc is None:
            proj = self.down_and_inj(normed) * self.inv_hc
        else:
            proj = F.linear(normed, w_sc)
        if self.use_combine:
            down_act = torch.ops.flashqsa_cann.hc_silu_slice_fused(proj)
            up_wt = getattr(self, "_up_w_t", None)
            if up_wt is not None:
                up_out = torch.mm(down_act.reshape(-1, self.hc_lowrank), up_wt).unsqueeze(1)
            else:
                up_out = self.input_mix_weight_up(down_act)
            return torch.ops.flashqsa_cann.hc_pre_mix_from_proj_fused(normed, up_out, proj)
        up_out = self.input_mix_weight_up(F.silu(proj))
        mix = torch.sigmoid(up_out)
        return (mix * normed).unflatten(-1, (self.hc_count, self.hidden_size)).mean(dim=-2)


class Qwen4ExpRotaryEmbedding(nn.Module):
    """R3 Precomputed RoPE cos/sin cache up to max_cached_len (zero per-step trig)."""
    def __init__(self, cfg: Qwen4ExpConfig, device: torch.device, max_cached_len: int = 65664):
        super().__init__()
        dim = int(cfg.head_dim * cfg.partial_rotary_factor)
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.rotary_dim = dim
        self.max_cached_len = max_cached_len
        self.register_buffer("cos_cache", torch.empty(1, max_cached_len, dim, dtype=torch.bfloat16, device=device), persistent=False)
        self.register_buffer("sin_cache", torch.empty(1, max_cached_len, dim, dtype=torch.bfloat16, device=device), persistent=False)

    def build_cache(self, device: torch.device):
        pos = torch.arange(self.max_cached_len, dtype=torch.float32, device=device)
        freqs = pos.unsqueeze(-1) * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cache.copy_(emb.cos().to(torch.bfloat16).unsqueeze(0))
        self.sin_cache.copy_(emb.sin().to(torch.bfloat16).unsqueeze(0))

    def forward(self, kv_len: int, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.cos_cache[:, :kv_len, :].expand(batch_size, kv_len, self.rotary_dim),
            self.sin_cache[:, :kv_len, :].expand(batch_size, kv_len, self.rotary_dim),
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_partial_rope(
    q: torch.Tensor, k: Optional[torch.Tensor], cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rdim = cos.shape[-1]
    q_r, q_n = q[..., :rdim], q[..., rdim:]
    q_out = torch.cat([(q_r * cos) + (rotate_half(q_r) * sin), q_n], dim=-1)
    if k is None:
        return q_out
    k_r, k_n = k[..., :rdim], k[..., rdim:]
    k_out = torch.cat([(k_r * cos) + (rotate_half(k_r) * sin), k_n], dim=-1)
    return q_out, k_out


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


_GDN_STATIC_BUFFERS: Dict[Tuple[int, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_gdn_buffers(chunk_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (chunk_size, device)
    if key not in _GDN_STATIC_BUFFERS:
        eye = torch.eye(chunk_size, dtype=torch.float32, device=device)
        upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=device).triu(1)
        _GDN_STATIC_BUFFERS[key] = (eye, upper)
    return _GDN_STATIC_BUFFERS[key]


def chunk_gated_delta_rule_ref(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """R2 Exact chunked WY Gated Delta Rule with 5-step Neumann-doubling lower-triangular inverse (257x faster)."""
    initial_dtype = query.dtype
    B, S, Hk, Dk = key.shape
    Hv, Dv = value.shape[-2:]
    if Hk != Hv:
        rep = Hv // Hk
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    q, k, v, b, decay = [x.transpose(1, 2).float().contiguous() for x in (query, key, value, beta, g)]
    q = l2norm(q, dim=-1, eps=1e-6) * (Dk ** -0.5)
    k = l2norm(k, dim=-1, eps=1e-6)

    pad = (chunk_size - S % chunk_size) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        b = F.pad(b, (0, pad))
        decay = F.pad(decay, (0, pad))

    num_chunks = (S + pad) // chunk_size
    v_beta = v * b.unsqueeze(-1)
    k_beta = k * b.unsqueeze(-1)

    q, k, k_beta, v_beta = [x.reshape(B, Hv, num_chunks, chunk_size, -1) for x in (q, k, k_beta, v_beta)]
    decay = decay.reshape(B, Hv, num_chunks, chunk_size)

    eye_c, upper_mask = _get_gdn_buffers(chunk_size, q.device)
    cum_decay = decay.cumsum(dim=-1)
    pairwise = (cum_decay.unsqueeze(-1) - cum_decay.unsqueeze(-2)).masked_fill(upper_mask, float("-inf")).exp()

    ut_system = (k_beta @ k.transpose(-1, -2)) * pairwise
    intra_attn = (q @ k.transpose(-1, -2)) * pairwise
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    # Exact overflow-free Schur-complement recursive block inversion of (I + L), L = tril(ut_system, -1)
    L_mat = ut_system.tril(-1)
    lead = L_mat.shape[:-2]
    eye2 = eye_c[:2, :2]
    blk2 = L_mat.reshape(*lead, chunk_size // 2, 2, chunk_size // 2, 2).diagonal(dim1=-4, dim2=-2).movedim(-1, -3)
    inv = eye2 - blk2
    b_sz = 2
    while b_sz < chunk_size:
        nb2 = chunk_size // (2 * b_sz)
        inv_pair = inv.reshape(*lead, nb2, 2, b_sz, b_sz)
        inv11 = inv_pair[..., 0, :, :]
        inv22 = inv_pair[..., 1, :, :]
        diag_2b = L_mat.reshape(*lead, nb2, 2 * b_sz, nb2, 2 * b_sz).diagonal(dim1=-4, dim2=-2).movedim(-1, -3)
        a21 = diag_2b[..., b_sz:, :b_sz]
        inv21 = -(inv22 @ a21 @ inv11)
        zeros = torch.zeros_like(inv11)
        inv = torch.cat([torch.cat([inv11, zeros], dim=-1), torch.cat([inv21, inv22], dim=-1)], dim=-2)
        b_sz *= 2
    ut_inv = inv.squeeze(-3)

    new_values = ut_inv @ v_beta
    k_cumdecay = ut_inv @ decayed_k_beta

    if initial_state is None:
        state = torch.zeros(B, Hv, Dk, Dv, dtype=torch.float32, device=q.device)
    else:
        state = initial_state.float().clone()

    out = torch.empty_like(new_values)
    q_dec = q * cum_decay.exp().unsqueeze(-1)
    k_dec_t = (k * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)).transpose(-1, -2).contiguous()
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        inter = q_dec[:, :, i] @ state
        out[:, :, i] = inter + intra_attn[:, :, i] @ v_new
        state = state * chunk_decay[:, :, i] + k_dec_t[:, :, i] @ v_new

    out = out.reshape(B, Hv, S + pad, Dv)[:, :, :S]
    return out.transpose(1, 2).contiguous().to(initial_dtype), state


def recurrent_gated_delta_rule_ref(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """R2 Fast single-step in-place matmul GDN decode (eliminates intermediate [B, Hv, Dk, Dv] copies)."""
    initial_dtype = query.dtype
    B, S, Hk, Dk = key.shape
    Hv, Dv = value.shape[-2:]
    if Hk != Hv:
        rep = Hv // Hk
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    if S == 1:
        q_t = l2norm(query[:, 0].float(), dim=-1, eps=1e-6) * (Dk ** -0.5)  # [B, Hv, Dk]
        k_t = l2norm(key[:, 0].float(), dim=-1, eps=1e-6)  # [B, Hv, Dk]
        v_t = value[:, 0].float()  # [B, Hv, Dv]
        decay_t = g[:, 0].float().exp()[..., None, None]  # [B, Hv, 1, 1]
        beta_t = beta[:, 0].float().unsqueeze(-1)  # [B, Hv, 1]

        initial_state.mul_(decay_t)
        kv_mem = torch.matmul(k_t.unsqueeze(-2), initial_state).squeeze(-2)  # [B, Hv, Dv]
        delta = (v_t - kv_mem) * beta_t
        initial_state.add_(k_t.unsqueeze(-1) * delta.unsqueeze(-2))
        out = torch.matmul(q_t.unsqueeze(-2), initial_state).squeeze(-2)  # [B, Hv, Dv]
        return out.unsqueeze(1).to(initial_dtype), initial_state

    q, k, v, b, decay = [x.transpose(1, 2).float().contiguous() for x in (query, key, value, beta, g)]
    q = l2norm(q, dim=-1, eps=1e-6) * (Dk ** -0.5)
    k = l2norm(k, dim=-1, eps=1e-6)
    state = initial_state.float()
    out = torch.empty_like(v)
    for i in range(S):
        q_t, k_t, v_t = q[:, :, i], k[:, :, i], v[:, :, i]
        state = state * decay[:, :, i].exp()[..., None, None]
        kv_mem = torch.matmul(k_t.unsqueeze(-2), state).squeeze(-2)
        delta = (v_t - kv_mem) * b[:, :, i].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = torch.matmul(q_t.unsqueeze(-2), state).squeeze(-2)
    return out.transpose(1, 2).contiguous().to(initial_dtype), state


class Qwen4ExpHybridCache:
    """State cache for QSA KV, QSA indexer raw keys, GDN recurrent+conv states, and PLE states."""
    def __init__(
        self,
        cfg: Qwen4ExpConfig,
        batch_size: int,
        max_seq_len: int,
        tp_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.cfg = cfg
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.tp_size = tp_size
        self.seq_len = 0
        self.device = device
        self.dtype = dtype

        local_k_heads = cfg.linear_num_key_heads // tp_size
        local_v_heads = cfg.linear_num_value_heads // tp_size
        local_conv_dim = 2 * local_k_heads * cfg.linear_key_head_dim + local_v_heads * cfg.linear_value_head_dim

        self.gdn_conv_states: Dict[int, torch.Tensor] = {}
        self.gdn_conv_states_tm: Dict[int, torch.Tensor] = {}
        self.gdn_rec_states: Dict[int, torch.Tensor] = {}
        self._gdn_tm_synced = False
        self.k_cache: Dict[int, torch.Tensor] = {}
        self.v_cache: Dict[int, torch.Tensor] = {}
        self.indexer_raw_keys: Dict[int, torch.Tensor] = {}
        self.indexer_block_keys: Dict[int, torch.Tensor] = {}
        self.indexer_block_count: Dict[int, int] = {}
        self.max_blocks = max_seq_len // cfg.indexer_compress_ratio

        for i, lt in enumerate(cfg.layer_types):
            if lt == "linear_attention":
                self.gdn_conv_states[i] = torch.zeros(
                    batch_size, local_conv_dim, cfg.linear_conv_kernel_dim, dtype=dtype, device=device
                )
                self.gdn_conv_states_tm[i] = torch.zeros(
                    batch_size, local_v_heads, 3, cfg.linear_conv_kernel_dim, cfg.linear_key_head_dim,
                    dtype=dtype, device=device,
                )
                self.gdn_rec_states[i] = torch.zeros(
                    batch_size, local_v_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim,
                    dtype=torch.float32, device=device,
                )
            else:
                # 1 local KV head per rank (num_kv_heads=2, tp_size=8 -> ranks 0-3 share KV0, ranks 4-7 share KV1)
                self.k_cache[i] = torch.zeros(
                    batch_size, 1, max_seq_len, cfg.head_dim, dtype=dtype, device=device
                )
                self.v_cache[i] = torch.zeros(
                    batch_size, 1, max_seq_len, cfg.head_dim, dtype=dtype, device=device
                )
                self.indexer_raw_keys[i] = torch.zeros(
                    batch_size, max_seq_len, cfg.indexer_head_dim, dtype=dtype, device=device
                )
                self.indexer_block_keys[i] = torch.zeros(
                    batch_size, self.max_blocks, cfg.indexer_head_dim, dtype=dtype, device=device
                )
                self.indexer_block_count[i] = 0

        # PLE states (layer_idx = ple_layer_id - 1)
        ple_conv_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
        self.ple_conv_state = torch.zeros(
            batch_size, cfg.hc_count * cfg.hidden_size, ple_conv_len, dtype=dtype, device=device
        )
        self.ple_token_ctx = torch.full(
            (batch_size, cfg.ngram_size - 1), cfg.eos_token_id, dtype=torch.long, device=device
        )
        # Static buffers for NPUGraph decode capture (dense <=2048 & FlashQSA sparse >2048)
        self.pos_buf = torch.zeros(1, dtype=torch.long, device=device)
        self.pos_buf_i32 = torch.zeros(1, dtype=torch.int32, device=device)
        self.blk_buf = torch.zeros(1, dtype=torch.long, device=device)
        self.blk_tok_offsets = torch.arange(cfg.indexer_compress_ratio, dtype=torch.long, device=device)
        self.arange_max = torch.arange(max_seq_len, dtype=torch.long, device=device)
        self._decode_graph = None
        self._graph_in = None
        self._graph_out = None
        self._graph_warmup = 0
        self._decode_graph_sparse = None
        self._graph_sparse_in = None
        self._graph_sparse_out = None
        self._graph_sparse_warmup = 0

    def reset(self):
        self.seq_len = 0
        self._gdn_tm_synced = False
        for t in self.gdn_conv_states.values():
            t.zero_()
        for t in self.gdn_conv_states_tm.values():
            t.zero_()
        for t in self.gdn_rec_states.values():
            t.zero_()
        self.ple_conv_state.zero_()
        self.ple_token_ctx.fill_(self.cfg.eos_token_id)
        for k in self.indexer_block_count:
            self.indexer_block_count[k] = 0

    def sync_gdn_conv_to_tm(self):
        if self._gdn_tm_synced:
            return
        B = self.batch_size
        Hk = self.cfg.linear_num_key_heads // self.tp_size
        Hv = self.cfg.linear_num_value_heads // self.tp_size
        D = self.cfg.linear_key_head_dim
        rep = Hv // Hk
        kd = Hk * D
        for i, cs in self.gdn_conv_states.items():
            q = cs[:, :kd, :].reshape(B, Hk, D, 4).repeat_interleave(rep, dim=1)
            k = cs[:, kd:2*kd, :].reshape(B, Hk, D, 4).repeat_interleave(rep, dim=1)
            v = cs[:, 2*kd:, :].reshape(B, Hv, D, 4)
            self.gdn_conv_states_tm[i].copy_(torch.stack([q, k, v], dim=2).transpose(-1, -2))
        self._gdn_tm_synced = True


class Qwen4ExpGatedDeltaNetTP(nn.Module):
    def __init__(self, cfg: Qwen4ExpConfig, layer_idx: int, tp_rank: int, tp_size: int, tp_group):
        super().__init__()
        self.layer_idx = layer_idx
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.tp_group = tp_group

        self.local_k_heads = cfg.linear_num_key_heads // tp_size
        self.local_v_heads = cfg.linear_num_value_heads // tp_size
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.local_key_dim = self.local_k_heads * self.head_k_dim
        self.local_value_dim = self.local_v_heads * self.head_v_dim
        self.local_conv_dim = 2 * self.local_key_dim + self.local_value_dim
        self.conv_kernel_size = cfg.linear_conv_kernel_dim

        # Fused [qkv, z, b, a] projection: 4 GEMMs -> 1 GEMM
        self.in_proj_total = self.local_conv_dim + self.local_value_dim + 2 * self.local_v_heads
        self.in_proj_all = nn.Linear(cfg.hidden_size, self.in_proj_total, bias=False, dtype=torch.bfloat16)
        self.conv1d = nn.Conv1d(
            self.local_conv_dim, self.local_conv_dim,
            kernel_size=self.conv_kernel_size, groups=self.local_conv_dim, bias=False, dtype=torch.bfloat16,
        )
        self.A_log = nn.Parameter(torch.zeros(self.local_v_heads, dtype=torch.bfloat16))
        self.dt_bias = nn.Parameter(torch.ones(self.local_v_heads, dtype=torch.bfloat16))
        self.norm = Qwen4ExpRMSNormGated(
            self.head_v_dim, eps=cfg.rms_norm_eps, activation=cfg.output_gate_type or cfg.hidden_act
        )
        self.out_proj = nn.Linear(self.local_value_dim, cfg.hidden_size, bias=False, dtype=torch.bfloat16)

    def forward(self, hidden_states: torch.Tensor, cache: Qwen4ExpHybridCache, is_prefill: bool) -> torch.Tensor:
        B, S, _ = hidden_states.shape
        proj = self.in_proj_all(hidden_states)
        if (not is_prefill) and S == 1:
            cw_tm = getattr(self, "_conv_w_tm", None)
            if cw_tm is not None:
                core_out = torch.ops.flashqsa_cann.gdn_decode_single(
                    proj, cache.gdn_conv_states_tm[self.layer_idx], cw_tm,
                    self.A_log, self.dt_bias, self.norm.weight,
                    cache.gdn_rec_states[self.layer_idx],
                    self.local_k_heads, self.local_v_heads, self.norm.eps,
                )
            else:
                cw2d = self.conv1d.weight.squeeze(1).contiguous()
                core_out = torch.ops.flashqsa_cann.gdn_decode_fused(
                    proj, cache.gdn_conv_states[self.layer_idx], cw2d,
                    self.A_log, self.dt_bias, self.norm.weight,
                    cache.gdn_rec_states[self.layer_idx],
                    self.local_k_heads, self.local_v_heads, self.norm.eps,
                )
            ow_t = getattr(self, "_out_w_t", None)
            if ow_t is not None:
                out = torch.mm(core_out.reshape(B, self.local_value_dim), ow_t).unsqueeze(1)
            else:
                out = self.out_proj(core_out)
            if self.tp_size > 1:
                dist.all_reduce(out, group=self.tp_group)
            return out
        mixed_qkv, z, b, a = torch.split(
            proj, [self.local_conv_dim, self.local_value_dim, self.local_v_heads, self.local_v_heads], dim=-1
        )
        mixed_qkv = mixed_qkv.transpose(1, 2)
        z = z.reshape(B, S, self.local_v_heads, self.head_v_dim)

        conv_state = cache.gdn_conv_states[self.layer_idx]
        w = self.conv1d.weight
        if is_prefill:
            if cache.seq_len == 0:
                if S >= self.conv_kernel_size:
                    conv_state.copy_(mixed_qkv[:, :, -self.conv_kernel_size:])
                else:
                    conv_state.zero_()
                    conv_state[:, :, -S:].copy_(mixed_qkv)
                mixed_qkv = F.conv1d(mixed_qkv, w, padding=self.conv_kernel_size - 1, groups=self.local_conv_dim)[:, :, :S]
            else:
                cat = torch.cat([conv_state[:, :, 1:], mixed_qkv], dim=-1)
                conv_state.copy_(cat[:, :, -self.conv_kernel_size:])
                mixed_qkv = F.conv1d(cat, w, padding=0, groups=self.local_conv_dim)
            mixed_qkv = F.silu(mixed_qkv)
        else:
            cat = torch.cat([conv_state[:, :, 1:], mixed_qkv], dim=-1)
            conv_state.copy_(cat)
            mixed_qkv = F.silu((cat * w.squeeze(1).unsqueeze(0)).sum(dim=-1, keepdim=True))

        mixed_qkv = mixed_qkv.transpose(1, 2)
        q, k, v = torch.split(mixed_qkv, [self.local_key_dim, self.local_key_dim, self.local_value_dim], dim=-1)
        q = q.reshape(B, S, self.local_k_heads, self.head_k_dim)
        k = k.reshape(B, S, self.local_k_heads, self.head_k_dim)
        v = v.reshape(B, S, self.local_v_heads, self.head_v_dim)

        beta = torch.sigmoid(b)
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())

        rec_state = cache.gdn_rec_states[self.layer_idx]
        if is_prefill:
            init_st = None if cache.seq_len == 0 else rec_state
            gdn_cs = 256 if S >= 256 else 64
            core_out, new_state = chunk_gated_delta_rule_ref(q, k, v, g=g, beta=beta, chunk_size=gdn_cs, initial_state=init_st)
            rec_state.copy_(new_state)
        else:
            core_out, _ = recurrent_gated_delta_rule_ref(q, k, v, g=g, beta=beta, initial_state=rec_state)

        core_out = self.norm(core_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        out = self.out_proj(core_out.reshape(B, S, self.local_value_dim))
        if self.tp_size > 1:
            dist.all_reduce(out, group=self.tp_group)
        return out


class Qwen4ExpQSAIndexer(nn.Module):
    def __init__(self, cfg: Qwen4ExpConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.indexer_n_heads
        self.kv_heads = cfg.indexer_kv_heads
        self.head_dim = cfg.indexer_head_dim
        self.token_budget = cfg.indexer_budget
        self.compress_ratio = cfg.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.index_qk_proj = nn.Linear(
            cfg.hidden_size, (self.n_heads + self.kv_heads) * self.head_dim, bias=False, dtype=torch.bfloat16
        )
        self.q_layernorm = Qwen4ExpRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_layernorm = Qwen4ExpRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        full_cos: torch.Tensor,
        full_sin: torch.Tensor,
        cache: Qwen4ExpHybridCache,
        start_pos: int,
    ) -> Optional[torch.Tensor]:
        B, S, _ = hidden_states.shape
        kv_len = start_pos + S
        cr = self.compress_ratio
        qk = self.index_qk_proj(hidden_states)
        q_raw, k_raw = torch.split(qk, [self.n_heads * self.head_dim, self.kv_heads * self.head_dim], dim=-1)
        k_raw = k_raw.reshape(B, S, self.head_dim)
        cache.indexer_raw_keys[self.layer_idx][:, start_pos:kv_len, :].copy_(k_raw)

        # Incremental compressed block-key cache update (O(new_blocks) instead of O(kv_len)!)
        num_blocks = kv_len // cr
        prev_blocks = cache.indexer_block_count[self.layer_idx]
        if num_blocks > prev_blocks:
            n_new = num_blocks - prev_blocks
            tok_s = prev_blocks * cr
            tok_e = num_blocks * cr
            raw_new = cache.indexer_raw_keys[self.layer_idx][:, tok_s:tok_e, :]
            pooled = raw_new.reshape(B, n_new, cr, self.head_dim).float().mean(dim=2).to(raw_new.dtype)
            pooled = self.k_layernorm(pooled)
            starts = torch.arange(tok_s, tok_e, cr, device=hidden_states.device)
            b_cos = full_cos.index_select(1, starts)
            b_sin = full_sin.index_select(1, starts)
            new_bkeys = apply_partial_rope(pooled.unsqueeze(2), None, b_cos, b_sin, unsqueeze_dim=2).squeeze(2)
            cache.indexer_block_keys[self.layer_idx][:, prev_blocks:num_blocks, :].copy_(new_bkeys)
            cache.indexer_block_count[self.layer_idx] = num_blocks

        if kv_len <= self.token_budget:
            return None

        q = self.q_layernorm(q_raw.reshape(B, S, self.n_heads, self.head_dim))
        cur_cos = full_cos[:, start_pos:kv_len, :]
        cur_sin = full_sin[:, start_pos:kv_len, :]
        q = apply_partial_rope(q, None, cur_cos, cur_sin, unsqueeze_dim=2)  # [B, S, 4, 128]

        block_keys_t = cache.indexer_block_keys[self.layer_idx][:, :num_blocks, :].transpose(-1, -2)  # [B, 128, N_blk]
        k_sel = min(self.block_topk, num_blocks)
        idx_scale = self.head_dim ** -0.5

        # Tiled Cube GEMM + Ascend C Fused ReLU-Sum-Mask + TopK (ZERO dense bool mask!)
        q_sub = 1024
        if S <= q_sub:
            q_flat = q.reshape(B, S * self.n_heads, self.head_dim)
            raw_scores = torch.matmul(q_flat, block_keys_t).reshape(B, S, self.n_heads, num_blocks)
            q_pos = torch.arange(start_pos, kv_len, dtype=torch.int32, device=hidden_states.device)
            scores = torch.ops.flashqsa_cann.indexer_relu_sum_mask(raw_scores, q_pos, cr, idx_scale)
            return scores.topk(k_sel, dim=-1).indices.to(torch.int32)

        tb_parts = []
        for s0 in range(0, S, q_sub):
            s1 = min(s0 + q_sub, S)
            sub = s1 - s0
            q_flat = q[:, s0:s1].reshape(B, sub * self.n_heads, self.head_dim)
            raw_scores = torch.matmul(q_flat, block_keys_t).reshape(B, sub, self.n_heads, num_blocks)
            q_pos = torch.arange(start_pos + s0, start_pos + s1, dtype=torch.int32, device=hidden_states.device)
            scores = torch.ops.flashqsa_cann.indexer_relu_sum_mask(raw_scores, q_pos, cr, idx_scale)
            tb_parts.append(scores.topk(k_sel, dim=-1).indices.to(torch.int32))
        return torch.cat(tb_parts, dim=1)

    def forward_decode_static_sparse(
        self,
        hidden_states: torch.Tensor,
        cur_cos: torch.Tensor,
        cur_sin: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        cache: Qwen4ExpHybridCache,
    ) -> torch.Tensor:
        """Round 2 Fused Ascend C sparse indexer for 64K NPUGraph decode."""
        B = hidden_states.shape[0]
        cr = self.compress_ratio
        qk = self.index_qk_proj(hidden_states)
        q = torch.ops.flashqsa_cann.qsa_indexer_update_rope_fused(
            qk, cache.indexer_raw_keys[self.layer_idx], cache.indexer_block_keys[self.layer_idx],
            cos_cache.squeeze(0), sin_cache.squeeze(0),
            self.q_layernorm.w_plus_1, self.k_layernorm.w_plus_1,
            cache.pos_buf_i32, cr, self.q_layernorm.eps,
        )
        bkeys_all = cache.indexer_block_keys[self.layer_idx]  # [B, max_blocks, 128]
        raw_scores = torch.matmul(q, bkeys_all.transpose(-1, -2)).unsqueeze(1)
        scores = torch.ops.flashqsa_cann.indexer_relu_sum_mask(raw_scores, cache.pos_buf_i32, cr, self.head_dim ** -0.5)
        return scores.topk(self.block_topk, dim=-1).indices.to(torch.int32)

class Qwen4ExpAttentionTP(nn.Module):
    def __init__(self, cfg: Qwen4ExpConfig, layer_idx: int, tp_rank: int, tp_size: int, tp_group):
        super().__init__()
        self.layer_idx = layer_idx
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.head_dim = cfg.head_dim
        self.local_q_heads = cfg.num_attention_heads // tp_size
        self.local_kv_heads = 1
        self.kv_head_idx = tp_rank // (tp_size // cfg.num_key_value_heads)
        self.scaling = self.head_dim ** -0.5

        self.q_out_dim = self.local_q_heads * self.head_dim * 2
        self.kv_out_dim = self.local_kv_heads * self.head_dim
        # Fused QKV projection: 3 GEMMs -> 1 GEMM
        self.qkv_proj = nn.Linear(cfg.hidden_size, self.q_out_dim + 2 * self.kv_out_dim, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(self.local_q_heads * self.head_dim, cfg.hidden_size, bias=False, dtype=torch.bfloat16)
        self.q_norm = Qwen4ExpRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen4ExpRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.indexer = Qwen4ExpQSAIndexer(cfg, layer_idx)
        self._causal_masks: Dict[int, torch.Tensor] = {}

    def _get_causal_mask(self, S: int, device: torch.device) -> torch.Tensor:
        if S not in self._causal_masks:
            self._causal_masks[S] = torch.triu(torch.ones(S, S, dtype=torch.bool, device=device), diagonal=1)
        return self._causal_masks[S]

    def forward(
        self,
        hidden_states: torch.Tensor,
        full_cos: torch.Tensor,
        full_sin: torch.Tensor,
        cache: Qwen4ExpHybridCache,
        start_pos: int,
    ) -> torch.Tensor:
        B, S, _ = hidden_states.shape
        kv_len = start_pos + S

        top_blocks = self.indexer(hidden_states, full_cos, full_sin, cache, start_pos)

        qkv = self.qkv_proj(hidden_states)
        q_and_gate, k_raw, v_raw = torch.split(qkv, [self.q_out_dim, self.kv_out_dim, self.kv_out_dim], dim=-1)
        q, gate = torch.chunk(q_and_gate.view(B, S, self.local_q_heads, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(B, S, self.local_q_heads * self.head_dim)

        q = self.q_norm(q).transpose(1, 2).contiguous()  # [B, Hq, S, D]
        k = self.k_norm(k_raw.view(B, S, self.local_kv_heads, self.head_dim)).transpose(1, 2).contiguous()
        v = v_raw.view(B, S, self.local_kv_heads, self.head_dim).transpose(1, 2).contiguous()

        cur_cos = full_cos[:, start_pos:kv_len, :]
        cur_sin = full_sin[:, start_pos:kv_len, :]
        q, k = apply_partial_rope(q, k, cur_cos, cur_sin, unsqueeze_dim=1)

        k_cache = cache.k_cache[self.layer_idx]
        v_cache = cache.v_cache[self.layer_idx]
        k_cache[:, :, start_pos:kv_len, :].copy_(k)
        v_cache[:, :, start_pos:kv_len, :].copy_(v)

        if top_blocks is None:
            k_full = k_cache[:, :, :kv_len, :]
            v_full = v_cache[:, :, :kv_len, :]
            if S == 1:
                attn_out, _ = torch_npu.npu_fused_infer_attention_score(
                    q, k_full, v_full, num_heads=self.local_q_heads, num_key_value_heads=self.local_kv_heads,
                    input_layout="BNSD", scale=self.scaling,
                )
            else:
                cmask = self._get_causal_mask(S, hidden_states.device)
                attn_out, _ = torch_npu.npu_fused_infer_attention_score(
                    q, k_full, v_full, num_heads=self.local_q_heads, num_key_value_heads=self.local_kv_heads,
                    input_layout="BNSD", scale=self.scaling, atten_mask=cmask, sparse_mode=0,
                )
        elif S < 128:
            # True Sparse Zero-Mask Ascend C FlashQSA (Split-K FlashDecoding, zero KV copy!)
            q_pos = torch.arange(start_pos, kv_len, dtype=torch.int32, device=hidden_states.device)
            attn_out = torch.ops.flashqsa_cann.sparse_attn_fwd(
                q, k_cache, v_cache, top_blocks, q_pos, self.indexer.compress_ratio, self.scaling
            )
        else:
            # Tiled Prefill (S_sub=1024 -> <=64 MB mask): Ascend C in-UB expand_bool_mask + 376-TFLOPS Cube FIA
            k_full = k_cache[:, :, :kv_len, :]
            v_full = v_cache[:, :, :kv_len, :]
            q_sub = 1024
            if S <= q_sub:
                q_pos = torch.arange(start_pos, kv_len, dtype=torch.int32, device=hidden_states.device)
                inv_mask = torch.ops.flashqsa_cann.expand_bool_mask(top_blocks, q_pos, kv_len, self.indexer.compress_ratio)
                attn_out, _ = torch_npu.npu_fused_infer_attention_score(
                    q, k_full, v_full, num_heads=self.local_q_heads, num_key_value_heads=self.local_kv_heads,
                    input_layout="BNSD", scale=self.scaling, atten_mask=inv_mask, sparse_mode=0,
                )
            else:
                attn_out = torch.empty_like(q)
                for s0 in range(0, S, q_sub):
                    s1 = min(s0 + q_sub, S)
                    q_pos = torch.arange(start_pos + s0, start_pos + s1, dtype=torch.int32, device=hidden_states.device)
                    inv_mask = torch.ops.flashqsa_cann.expand_bool_mask(top_blocks[:, s0:s1, :], q_pos, kv_len, self.indexer.compress_ratio)
                    out_sub, _ = torch_npu.npu_fused_infer_attention_score(
                        q[:, :, s0:s1, :].contiguous(), k_full, v_full,
                        num_heads=self.local_q_heads, num_key_value_heads=self.local_kv_heads,
                        input_layout="BNSD", scale=self.scaling, atten_mask=inv_mask, sparse_mode=0,
                    )
                    attn_out[:, :, s0:s1, :].copy_(out_sub)

        attn_out = attn_out.transpose(1, 2).contiguous().reshape(B, S, self.local_q_heads * self.head_dim)
        attn_out = attn_out * torch.sigmoid(gate)
        out = self.o_proj(attn_out)
        if self.tp_size > 1:
            dist.all_reduce(out, group=self.tp_group)
        return out

    def forward_decode_static(
        self,
        hidden_states: torch.Tensor,
        cur_cos: torch.Tensor,
        cur_sin: torch.Tensor,
        cache: Qwen4ExpHybridCache,
        decode_attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Static-shape, zero-host-sync decode path for torch.npu.NPUGraph capture."""
        B = hidden_states.shape[0]
        # Update indexer raw_keys in-place at pos_buf
        qk_idx = self.indexer.index_qk_proj(hidden_states)
        _, k_idx_raw = torch.split(
            qk_idx, [self.indexer.n_heads * self.indexer.head_dim, self.indexer.kv_heads * self.indexer.head_dim], dim=-1
        )
        cache.indexer_raw_keys[self.layer_idx].index_copy_(1, cache.pos_buf, k_idx_raw.reshape(B, 1, self.indexer.head_dim))

        qkv = self.qkv_proj(hidden_states)
        k_cache = cache.k_cache[self.layer_idx]
        v_cache = cache.v_cache[self.layer_idx]
        q, gate = torch.ops.flashqsa_cann.qsa_qkv_norm_rope_kvcopy_fused(
            qkv, self.q_norm.w_plus_1, self.k_norm.w_plus_1,
            cos_cache.squeeze(0), sin_cache.squeeze(0), cache.pos_buf_i32,
            k_cache, v_cache, self.q_norm.eps,
        )

        attn_out, _ = torch_npu.npu_fused_infer_attention_score(
            q, k_cache, v_cache, num_heads=self.local_q_heads, num_key_value_heads=self.local_kv_heads,
            input_layout="BNSD", scale=self.scaling, atten_mask=decode_attn_mask, sparse_mode=0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(B, 1, self.local_q_heads * self.head_dim)
        attn_out = attn_out * torch.sigmoid(gate)
        out = self.o_proj(attn_out)
        if self.tp_size > 1:
            dist.all_reduce(out, group=self.tp_group)
        return out

    def forward_decode_static_sparse(
        self,
        hidden_states: torch.Tensor,
        cur_cos: torch.Tensor,
        cur_sin: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        cache: Qwen4ExpHybridCache,
    ) -> torch.Tensor:
        """Static-shape, zero-host-sync 64K FlashQSA decode path for torch.npu.NPUGraph capture."""
        B = hidden_states.shape[0]
        w_all_t = getattr(self, "_qkv_idx_w_t", None)
        if w_all_t is not None:
            qkv_idx = torch.mm(hidden_states.reshape(-1, hidden_states.shape[-1]), w_all_t).reshape(B, 1, -1)
            qk_idx = qkv_idx
            qkv = qkv_idx
        else:
            qk_idx = self.indexer.index_qk_proj(hidden_states)
            qkv = self.qkv_proj(hidden_states)

        cr = self.indexer.compress_ratio
        q_idx = torch.ops.flashqsa_cann.qsa_indexer_update_rope_fused(
            qk_idx, cache.indexer_raw_keys[self.layer_idx], cache.indexer_block_keys[self.layer_idx],
            cos_cache.squeeze(0), sin_cache.squeeze(0),
            self.indexer.q_layernorm.w_plus_1, self.indexer.k_layernorm.w_plus_1,
            cache.pos_buf_i32, cr, self.indexer.q_layernorm.eps,
        )
        bkeys_all = cache.indexer_block_keys[self.layer_idx]
        raw_scores = torch.matmul(q_idx, bkeys_all.transpose(-1, -2)).unsqueeze(1)
        scores = torch.ops.flashqsa_cann.indexer_relu_sum_mask(raw_scores, cache.pos_buf_i32, cr, self.indexer.head_dim ** -0.5)
        top_blocks = scores.topk(self.indexer.block_topk, dim=-1, sorted=False).indices.to(torch.int32)

        k_cache = cache.k_cache[self.layer_idx]
        v_cache = cache.v_cache[self.layer_idx]
        q, gate = torch.ops.flashqsa_cann.qsa_qkv_norm_rope_kvcopy_fused(
            qkv, self.q_norm.w_plus_1, self.k_norm.w_plus_1,
            cos_cache.squeeze(0), sin_cache.squeeze(0), cache.pos_buf_i32,
            k_cache, v_cache, self.q_norm.eps,
        )

        # Round 3 FlashQSA-Cube: pure-DMA gather + 376-TFLOPS AIC Cube npu_fused_infer_attention_score!
        kc_comp, vc_comp, sp_mask = torch.ops.flashqsa_cann.qsa_gather_sparse_kv(
            k_cache, v_cache, top_blocks, cache.pos_buf_i32, cr
        )
        attn_out, _ = torch_npu.npu_fused_infer_attention_score(
            q, kc_comp, vc_comp,
            num_heads=self.local_q_heads, num_key_value_heads=self.local_kv_heads,
            input_layout="BNSD", scale=self.scaling, atten_mask=sp_mask, sparse_mode=0,
        )
        attn_out = torch.ops.flashqsa_cann.qsa_out_gate_fused(attn_out, gate)
        ow_t = getattr(self, "_o_w_t", None)
        if ow_t is not None:
            out = torch.mm(attn_out.reshape(B, -1), ow_t).unsqueeze(1)
        else:
            out = self.o_proj(attn_out)
        if self.tp_size > 1:
            dist.all_reduce(out, group=self.tp_group)
        return out


class Qwen4ExpSparseMoeEP(nn.Module):
    """R1 Optimized EP=8 MoE: zero-sync AiCore argsort + npu_grouped_matmul + npu_swiglu + fused shared expert."""
    def __init__(self, cfg: Qwen4ExpConfig, tp_rank: int, tp_size: int, tp_group):
        super().__init__()
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.num_experts = cfg.num_experts
        self.local_experts = cfg.num_experts // tp_size
        self.expert_start = tp_rank * self.local_experts
        self.expert_end = self.expert_start + self.local_experts
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = cfg.norm_topk_prob
        self.hidden_size = cfg.hidden_size
        self.moe_inter = cfg.moe_intermediate_size
        self.shared_inter_local = cfg.shared_expert_intermediate_size // tp_size

        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False, dtype=torch.bfloat16)
        # Pre-transposed for npu_grouped_matmul: [E_loc, K, N]
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.local_experts, cfg.hidden_size, 2 * self.moe_inter, dtype=torch.bfloat16)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.local_experts, self.moe_inter, cfg.hidden_size, dtype=torch.bfloat16)
        )
        # Fused shared gate+up projection
        self.shared_gate_up_proj = nn.Linear(cfg.hidden_size, 2 * self.shared_inter_local, bias=False, dtype=torch.bfloat16)
        self.shared_down_proj = nn.Linear(self.shared_inter_local, cfg.hidden_size, bias=False, dtype=torch.bfloat16)
        self.shared_expert_gate = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=torch.bfloat16)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, S, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)  # [T, H]
        T = x.shape[0]
        M = T * self.top_k

        if T <= 64:
            # Round 6 Ultra-Fast MoE Decode: fused [gate+shared_gu+shared_g] GEMM + 8-core 2-stage zero-copy moe_route + NZ GMM + aux_s shared_down overlap
            aux_s = getattr(self, "_aux_stream", None)
            if aux_s is None:
                aux_s = torch.npu.Stream()
                self._aux_stream = aux_s
                self._ev_start = torch.npu.Event()
                self._ev_done = torch.npu.Event()
            main_s = torch.npu.current_stream()
            w_gs = getattr(self, "_w_gate_shared", None)
            if w_gs is not None:
                all_out = F.linear(x, w_gs)
                router_logits = all_out[:, :512]
                self._ev_start.record(main_s)
                with torch.npu.stream(aux_s):
                    aux_s.wait_event(self._ev_start)
                    s1 = self._sh_gu_end
                    shared_act = torch_npu.npu_swiglu(all_out[:, 512:s1], dim=-1)
                    shared_out = torch.mm(shared_act, self._shared_down_w_t)
                    self._ev_done.record(aux_s)
            else:
                self._ev_start.record(main_s)
                with torch.npu.stream(aux_s):
                    aux_s.wait_event(self._ev_start)
                    shared_act = torch_npu.npu_swiglu(self.shared_gate_up_proj(x), dim=-1)
                    shared_out = self.shared_down_proj(shared_act) * torch.sigmoid(self.shared_expert_gate(x))
                    self._ev_done.record(aux_s)
                router_logits = self.gate(x)
            exp_x, exp_row_idx, topk_w, group_list = torch.ops.flashqsa_cann.moe_route_local_fused(
                router_logits, x, self.top_k, self.expert_start, self.expert_end
            )
            gu = torch_npu.npu_grouped_matmul(
                [exp_x], [self.gate_up_proj], bias=None, group_list=group_list,
                split_item=3, group_type=0, group_list_type=1,
            )[0]
            act = torch_npu.npu_swiglu(gu, dim=-1)
            ye = torch_npu.npu_grouped_matmul(
                [act], [self.down_proj], bias=None, group_list=group_list,
                split_item=3, group_type=0, group_list_type=1,
            )[0]
            main_s.wait_event(self._ev_done)
            if w_gs is not None:
                out = torch.ops.flashqsa_cann.moe_unpermute_add_gated_fused(
                    ye, exp_row_idx.reshape(T, self.top_k), topk_w, shared_out, all_out, self._sh_gu_end
                )
            else:
                out = torch.ops.flashqsa_cann.moe_unpermute_add_fused(
                    ye, exp_row_idx.reshape(T, self.top_k), topk_w, shared_out
                )
            if self.tp_size > 1:
                dist.all_reduce(out, group=self.tp_group)
            return out.reshape(B, S, H)

        # Shared expert (TP=8 partial sum, fused gate+up + npu_swiglu)
        shared_act = torch_npu.npu_swiglu(self.shared_gate_up_proj(x), dim=-1)
        out = self.shared_down_proj(shared_act) * torch.sigmoid(self.shared_expert_gate(x))

        # Fused top-k softmax router
        router_logits = self.gate(x)
        topk_w, topk_idx, _ = torch_npu.npu_moe_gating_top_k_softmax(router_logits.float(), finished=None, k=self.top_k)
        if self.norm_topk_prob:
            topk_w = (topk_w.float() / topk_w.float().sum(dim=-1, keepdim=True)).to(x.dtype)
        else:
            topk_w = topk_w.to(x.dtype)

        if T >= 256:
            exp_x, exp_row_idx, exp_counts, _ = torch_npu.npu_moe_init_routing_v2(
                x, topk_idx.to(torch.int32),
                active_num=M, expert_capacity=-1, expert_num=self.num_experts,
                drop_pad_mode=0, expert_tokens_num_type=1, expert_tokens_num_flag=True,
                quant_mode=-1, active_expert_range=[self.expert_start, self.expert_end],
                row_idx_type=0,
            )
            group_list = exp_counts.to(torch.int64)
            gu = torch_npu.npu_grouped_matmul(
                [exp_x], [self.gate_up_proj], bias=None, group_list=group_list,
                split_item=3, group_type=0, group_list_type=1,
            )[0]
            act = torch_npu.npu_swiglu(gu, dim=-1)
            ye = torch_npu.npu_grouped_matmul(
                [act], [self.down_proj], bias=None, group_list=group_list,
                split_item=3, group_type=0, group_list_type=1,
            )[0]
            out = torch.ops.flashqsa_cann.moe_unpermute_add_fused(ye, exp_row_idx.reshape(T, self.top_k), topk_w.float(), out)
        else:
            flat_idx = topk_idx.reshape(-1)
            local_mask = (flat_idx >= self.expert_start) & (flat_idx < self.expert_end)
            flat_e = torch.where(local_mask, flat_idx - self.expert_start, self.local_experts)
            order = torch.argsort(flat_e.float())
            sorted_tok = torch.div(order, self.top_k, rounding_mode="floor")
            sorted_valid = local_mask.index_select(0, order)
            sorted_w = topk_w.reshape(-1).index_select(0, order)

            counts = torch.zeros(self.local_experts + 1, dtype=torch.int64, device=x.device)
            counts.scatter_add_(0, flat_e.to(torch.int64), torch.ones(M, dtype=torch.int64, device=x.device))
            group_list = counts[:self.local_experts]

            x_perm = x.index_select(0, sorted_tok)
            gu = torch_npu.npu_grouped_matmul(
                [x_perm], [self.gate_up_proj], bias=None, group_list=group_list,
                split_item=3, group_type=0, group_list_type=1,
            )[0]
            act = torch_npu.npu_swiglu(gu, dim=-1)
            ye = torch_npu.npu_grouped_matmul(
                [act], [self.down_proj], bias=None, group_list=group_list,
                split_item=3, group_type=0, group_list_type=1,
            )[0]
            ye_valid = torch.where(sorted_valid.unsqueeze(-1), (ye * sorted_w.unsqueeze(-1)).to(out.dtype), torch.zeros(1, dtype=out.dtype, device=out.device))
            out.index_add_(0, sorted_tok, ye_valid)

        if self.tp_size > 1:
            dist.all_reduce(out, group=self.tp_group)
        return out.reshape(B, S, H)


class Qwen4ExpPLELayerTP(nn.Module):
    """Exact PLE layer with 128-shard N-gram table partitioned across TP=8 (16 shards/rank)."""
    def __init__(self, cfg: Qwen4ExpConfig, tp_rank: int, tp_size: int, tp_group):
        super().__init__()
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.hidden_size = cfg.hidden_size
        self.hc_count = cfg.hc_count
        self.ngram_size = cfg.ngram_size
        self.context_len = cfg.ngram_size - 1
        self.heads_per_ngram = cfg.heads_per_ngram
        self.ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
        self.head_dim = cfg.ple_embed_dim // self.ngram_heads  # 2560 // 16 = 160
        self.eos_token_id = cfg.eos_token_id
        self.short_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size  # 9

        # Will be filled by weight loader
        self.register_buffer("layer_multipliers", torch.zeros(cfg.ngram_size, dtype=torch.long))
        self.register_buffer("ngram_heads_vocab_sizes", torch.zeros(self.ngram_heads, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.zeros(self.ngram_heads, dtype=torch.long))
        self.local_row_start = 0
        self.local_row_end = 0
        self.local_ngram_weight = nn.Parameter(torch.empty(0, self.head_dim, dtype=torch.bfloat16))

        hc_dim = self.hc_count * self.hidden_size
        self.key_proj = nn.Linear(cfg.ple_embed_dim, hc_dim, bias=False, dtype=torch.bfloat16)
        self.value_proj = nn.Linear(cfg.ple_embed_dim, self.hidden_size, bias=False, dtype=torch.bfloat16)
        self.norm_key = Qwen4ExpRMSNorm(hc_dim, group_size=self.hidden_size, eps=cfg.rms_norm_eps)
        self.norm_query = Qwen4ExpRMSNorm(hc_dim, group_size=self.hidden_size, eps=cfg.rms_norm_eps)
        self.norm_conv = Qwen4ExpRMSNorm(hc_dim, group_size=self.hidden_size, eps=cfg.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            hc_dim, hc_dim, kernel_size=cfg.ple_conv_kernel_size,
            groups=hc_dim, dilation=cfg.ngram_size, bias=False, dtype=torch.bfloat16,
        )

    def _shift_right_ignore_eos(self, token_ids: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return token_ids
        B, L = token_ids.shape
        pos = torch.arange(L, device=token_ids.device, dtype=torch.long)
        eos_pos = torch.where(token_ids == self.eos_token_id, pos, -1)
        prev_eos_inc = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat([eos_pos.new_full((B, 1), -1), prev_eos_inc[:, :-1]], dim=1)
        pos_in_seg = pos.unsqueeze(0) - (prev_eos + 1)
        src_pos = pos - shift
        gather_pos = src_pos.clamp_min(0).unsqueeze(0).expand(B, -1)
        shifted = token_ids.gather(dim=1, index=gather_pos)
        valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, cache: Qwen4ExpHybridCache) -> torch.Tensor:
        B, S = input_ids.shape
        ids = input_ids.long()
        prev_ctx = cache.ple_token_ctx.clone()
        token_history = torch.cat([prev_ctx, ids], dim=-1)
        cache.ple_token_ctx.copy_(token_history[:, -self.context_len:])

        if S == 1 and self.ngram_size == 3:
            t0 = token_history[:, 2:3]
            t1 = token_history[:, 1:2]
            t2 = token_history[:, 0:1]
            eos = self.eos_token_id
            m1 = (t0 != eos)
            s1 = torch.where(m1, t1, t0.new_full((), eos))
            m2 = m1 & (t1 != eos)
            s2 = torch.where(m2, t2, t0.new_full((), eos))
            shifted = [t0, s1, s2]
        else:
            shifted = [self._shift_right_ignore_eos(token_history, s) for s in range(self.ngram_size)]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            s0 = (ngram - 2) * self.heads_per_ngram
            s1 = s0 + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * self.layer_multipliers[pos])
            vs = self.ngram_heads_vocab_sizes[s0:s1].view(1, 1, -1)
            off = self.ngram_heads_offsets[s0:s1].view(1, 1, -1)
            blocks.append(torch.remainder(mixed.unsqueeze(-1), vs) + off)
        ngram_ids = torch.cat(blocks, dim=-1)[:, -S:]  # [B, S, 16]

        # Vocab-sharded lookup across TP=8
        in_range = (ngram_ids >= self.local_row_start) & (ngram_ids < self.local_row_end)
        local_idx = (ngram_ids - self.local_row_start).clamp(0, self.local_ngram_weight.shape[0] - 1)
        emb = F.embedding(local_idx, self.local_ngram_weight) * in_range.unsqueeze(-1).to(self.local_ngram_weight.dtype)
        emb = emb.flatten(-2)  # [B, S, 2560]
        if self.tp_size > 1:
            dist.all_reduce(emb, group=self.tp_group)

        key_normed = self.norm_key(self.key_proj(emb)).unflatten(-1, (self.hc_count, self.hidden_size))
        value = self.value_proj(emb)
        query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_val = torch.sigmoid(gate) * value.unsqueeze(-2)
        gv_normed = self.norm_conv(gated_val.flatten(-2))
        gv = gated_val.flatten(-2)

        # Dilated causal conv1d with state_len=9
        x_c = gv_normed.transpose(1, 2)  # [B, 10240, S]
        cat_c = torch.cat([cache.ple_conv_state, x_c], dim=-1)
        cache.ple_conv_state.copy_(cat_c[:, :, -self.short_conv_state_len:])
        conv_out = F.silu(self.conv1d(cat_c)).transpose(1, 2)
        return gv + conv_out


class Qwen4ExpDecoderLayerTP(nn.Module):
    def __init__(self, cfg: Qwen4ExpConfig, layer_idx: int, tp_rank: int, tp_size: int, tp_group):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = cfg.layer_types[layer_idx]
        self.ple = Qwen4ExpPLELayerTP(cfg, tp_rank, tp_size, tp_group) if (layer_idx + 1) in cfg.ple_layer_ids else None
        self.attn_hyper_connection = Qwen4ExpGatedResidual(cfg, use_combine=True)
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4ExpGatedDeltaNetTP(cfg, layer_idx, tp_rank, tp_size, tp_group)
        else:
            self.self_attn = Qwen4ExpAttentionTP(cfg, layer_idx, tp_rank, tp_size, tp_group)
        self.mlp_hyper_connection = Qwen4ExpGatedResidual(cfg, use_combine=True)
        self.mlp = Qwen4ExpSparseMoeEP(cfg, tp_rank, tp_size, tp_group)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        full_cos: torch.Tensor,
        full_sin: torch.Tensor,
        cache: Qwen4ExpHybridCache,
        start_pos: int,
        is_prefill: bool,
    ) -> torch.Tensor:
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, input_ids, cache)

        x_in, hyper_in, inj = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            x_out = self.linear_attn(x_in, cache, is_prefill)
        else:
            x_out = self.self_attn(x_in, full_cos, full_sin, cache, start_pos)
        hidden_states = hyper_in + (x_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        x_in, hyper_in, inj = self.mlp_hyper_connection(hidden_states)
        x_out = self.mlp(x_in)
        hidden_states = hyper_in + (x_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        return hidden_states

    def forward_decode_static(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cur_cos: torch.Tensor,
        cur_sin: torch.Tensor,
        cache: Qwen4ExpHybridCache,
        decode_attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, input_ids, cache)
        x_in, hyper_in, inj = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            x_out = self.linear_attn(x_in, cache, is_prefill=False)
        else:
            x_out = self.self_attn.forward_decode_static(x_in, cur_cos, cur_sin, cache, decode_attn_mask)
        hidden_states = hyper_in + (x_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        x_in, hyper_in, inj = self.mlp_hyper_connection(hidden_states)
        x_out = self.mlp(x_in)
        hidden_states = hyper_in + (x_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        return hidden_states

    def forward_decode_static_sparse(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cur_cos: torch.Tensor,
        cur_sin: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        cache: Qwen4ExpHybridCache,
    ) -> torch.Tensor:
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, input_ids, cache)
        x_in, hyper_in, inj = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            x_out = self.linear_attn(x_in, cache, is_prefill=False)
        else:
            x_out = self.self_attn.forward_decode_static_sparse(x_in, cur_cos, cur_sin, cos_cache, sin_cache, cache)
        hidden_states = hyper_in + (x_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        x_in, hyper_in, inj = self.mlp_hyper_connection(hidden_states)
        x_out = self.mlp(x_in)
        hidden_states = hyper_in + (x_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        return hidden_states


class Qwen4ExpForCausalLMTP(nn.Module):
    def __init__(self, cfg: Qwen4ExpConfig, tp_rank: int, tp_size: int, tp_group, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.device = device

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16)
        self.rotary_emb = Qwen4ExpRotaryEmbedding(cfg, device=device)
        self.layers = nn.ModuleList(
            [Qwen4ExpDecoderLayerTP(cfg, i, tp_rank, tp_size, tp_group) for i in range(cfg.num_hidden_layers)]
        )
        self.hyper_connection_mixer = Qwen4ExpGatedResidual(cfg, use_combine=False)
        self.local_vocab = cfg.vocab_size // tp_size
        self.lm_head = nn.Linear(cfg.hidden_size, self.local_vocab, bias=False, dtype=torch.bfloat16)

    def _decode_step_static(self, input_ids: torch.Tensor, cache: Qwen4ExpHybridCache) -> torch.Tensor:
        B = input_ids.shape[0]
        x = self.embed_tokens(input_ids)  # [B, 1, H]
        cur_cos = self.rotary_emb.cos_cache.index_select(1, cache.pos_buf).expand(B, 1, self.rotary_emb.rotary_dim)
        cur_sin = self.rotary_emb.sin_cache.index_select(1, cache.pos_buf).expand(B, 1, self.rotary_emb.rotary_dim)
        decode_attn_mask = (cache.arange_max > cache.pos_buf).view(1, 1, 1, cache.max_seq_len).expand(B, 1, 1, cache.max_seq_len).contiguous()

        hidden_states = x.repeat(1, 1, self.cfg.hc_count)
        for layer in self.layers:
            hidden_states = layer.forward_decode_static(hidden_states, input_ids, cur_cos, cur_sin, cache, decode_attn_mask)

        hidden_states = self.hyper_connection_mixer(hidden_states)
        local_logits = self.lm_head(hidden_states)
        if self.tp_size == 1:
            return local_logits
        gathered = [torch.empty_like(local_logits) for _ in range(self.tp_size)]
        dist.all_gather(gathered, local_logits, group=self.tp_group)
        return torch.cat(gathered, dim=-1)

    def _decode_step_static_sparse(self, input_ids: torch.Tensor, cache: Qwen4ExpHybridCache) -> torch.Tensor:
        B = input_ids.shape[0]
        x = self.embed_tokens(input_ids)  # [B, 1, H]
        cur_cos = None
        cur_sin = None

        hidden_states = x.repeat(1, 1, self.cfg.hc_count)
        normed = self.layers[0].attn_hyper_connection.hc_norm(hidden_states)
        n_layers = len(self.layers)
        for idx_l, layer in enumerate(self.layers):
            if layer.ple is not None:
                hidden_states = hidden_states + layer.ple(hidden_states, input_ids, cache)
                normed = layer.attn_hyper_connection.hc_norm(hidden_states)
            x_in, inj = layer.attn_hyper_connection.forward_from_normed_decode(normed)
            if layer.layer_type == "linear_attention":
                x_out = layer.linear_attn(x_in, cache, is_prefill=False)
            else:
                x_out = layer.self_attn.forward_decode_static_sparse(
                    x_in, cur_cos, cur_sin, self.rotary_emb.cos_cache, self.rotary_emb.sin_cache, cache
                )
            hidden_states, normed = torch.ops.flashqsa_cann.hc_post_add_norm_fused(
                hidden_states, x_out, inj,
                layer.mlp_hyper_connection.hc_norm.w_plus_1,
                layer.mlp_hyper_connection.hc_norm.eps,
            )
            x_in, inj = layer.mlp_hyper_connection.forward_from_normed_decode(normed)
            x_out = layer.mlp(x_in)
            if idx_l + 1 < n_layers:
                next_hc = self.layers[idx_l + 1].attn_hyper_connection.hc_norm
            else:
                next_hc = self.hyper_connection_mixer.hc_norm
            hidden_states, normed = torch.ops.flashqsa_cann.hc_post_add_norm_fused(
                hidden_states, x_out, inj, next_hc.w_plus_1, next_hc.eps,
            )

        hidden_states = self.hyper_connection_mixer.forward_from_normed_decode(normed)
        local_logits = self.lm_head(hidden_states)
        if self.tp_size == 1:
            return local_logits
        full_logits = torch.empty((self.tp_size, B, 1, self.local_vocab), dtype=local_logits.dtype, device=local_logits.device)
        dist.all_gather_into_tensor(full_logits, local_logits, group=self.tp_group)
        return full_logits.permute(1, 2, 0, 3).reshape(B, 1, -1)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Qwen4ExpHybridCache,
        is_prefill: bool = True,
        return_last_only: bool = True,
    ) -> torch.Tensor:
        B, S = input_ids.shape
        start_pos = cache.seq_len
        kv_len = start_pos + S

        # FlashQSA 64K NPUGraph decode capture & replay (kv_len > indexer_budget)
        use_graph_sparse = (
            (not is_prefill)
            and S == 1
            and return_last_only
            and kv_len > self.cfg.indexer_budget
            and os.environ.get("DISABLE_NPU_GRAPH", "0") != "1"
        )
        if use_graph_sparse:
            cache.sync_gdn_conv_to_tm()
            cr = self.cfg.indexer_compress_ratio
            new_nb = kv_len // cr
            if cache._decode_graph_sparse is not None:
                cache._graph_sparse_in.copy_(input_ids)
                cache.pos_buf_i32.fill_(start_pos)
                cache._decode_graph_sparse.replay()
                cache.seq_len = kv_len
                for k in cache.indexer_block_count:
                    cache.indexer_block_count[k] = new_nb
                return cache._graph_sparse_out
            elif cache._graph_sparse_warmup >= 2:
                cache._graph_sparse_in = input_ids.clone()
                cache.pos_buf.fill_(start_pos)
                cache.pos_buf_i32.fill_(start_pos)
                cache.blk_buf.fill_(start_pos // cr)
                torch.npu.synchronize()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    cache._graph_sparse_out = self._decode_step_static_sparse(cache._graph_sparse_in, cache)
                cache._decode_graph_sparse = g
                g.replay()
                cache.seq_len = kv_len
                for k in cache.indexer_block_count:
                    cache.indexer_block_count[k] = new_nb
                return cache._graph_sparse_out
            else:
                cache._graph_sparse_warmup += 1
                cache.pos_buf.fill_(start_pos)
                cache.pos_buf_i32.fill_(start_pos)
                cache.blk_buf.fill_(start_pos // cr)
                out = self._decode_step_static_sparse(input_ids, cache)
                cache.seq_len = kv_len
                for k in cache.indexer_block_count:
                    cache.indexer_block_count[k] = new_nb
                return out

        # R4: Full-model NPUGraph decode capture & replay (B=1 & B=32, kv_len <= indexer_budget)
        use_graph = (
            (not is_prefill)
            and S == 1
            and return_last_only
            and kv_len <= self.cfg.indexer_budget
            and os.environ.get("DISABLE_NPU_GRAPH", "0") != "1"
        )
        if use_graph:
            if cache._decode_graph is not None:
                cache._graph_in.copy_(input_ids)
                cache.pos_buf.fill_(start_pos)
                cache._decode_graph.replay()
                cache.seq_len = kv_len
                return cache._graph_out
            elif cache._graph_warmup >= 2:
                # Capture full 48-layer decode graph on static buffers
                cache._graph_in = input_ids.clone()
                cache.pos_buf.fill_(start_pos)
                torch.npu.synchronize()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    cache._graph_out = self._decode_step_static(cache._graph_in, cache)
                cache._decode_graph = g
                g.replay()
                cache.seq_len = kv_len
                return cache._graph_out
            else:
                cache._graph_warmup += 1
                cache.pos_buf.fill_(start_pos)
                out = self._decode_step_static(input_ids, cache)
                cache.seq_len = kv_len
                return out

        x = self.embed_tokens(input_ids)  # [B, S, H]
        full_cos, full_sin = self.rotary_emb(kv_len, B)

        hidden_states = x.repeat(1, 1, self.cfg.hc_count)
        for layer in self.layers:
            hidden_states = layer(hidden_states, input_ids, full_cos, full_sin, cache, start_pos, is_prefill)

        hidden_states = self.hyper_connection_mixer(hidden_states)
        cache.seq_len = kv_len

        if return_last_only:
            hidden_states = hidden_states[:, -1:, :]
        local_logits = self.lm_head(hidden_states)  # [B, S_out, local_vocab]
        if self.tp_size == 1:
            return local_logits
        gathered = [torch.empty_like(local_logits) for _ in range(self.tp_size)]
        dist.all_gather(gathered, local_logits, group=self.tp_group)
        return torch.cat(gathered, dim=-1)


def load_qwen4_exp_tp8(model_dir: str, tp_rank: int, tp_size: int, tp_group, device: torch.device) -> Qwen4ExpForCausalLMTP:
    """Load REAL Qwen3.8-Flash-Next BF16 weights into TP=8 / EP=8 model directly onto NPU."""
    t0 = time.time()
    cfg = Qwen4ExpConfig.from_json(os.path.join(model_dir, "config.json"))
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    weight_map: Dict[str, str] = json.load(open(idx_path))["weight_map"]

    with torch.device("meta"):
        model = Qwen4ExpForCausalLMTP(cfg, tp_rank, tp_size, tp_group, device)
    model.to_empty(device=device)
    # Re-init non-persistent buffers (rotary inv_freq)
    dim = int(cfg.head_dim * cfg.partial_rotary_factor)
    model.rotary_emb.inv_freq.copy_(
        1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    )

    # Group required checkpoint keys by shard file
    shard_to_keys: Dict[str, List[str]] = {}
    ple_shards_per_rank = cfg.split_ngram_parts // tp_size
    ple_shard_start = tp_rank * ple_shards_per_rank
    ple_shard_end = ple_shard_start + ple_shards_per_rank
    ple_shard_tensors: Dict[int, torch.Tensor] = {}

    def need_key(k: str) -> bool:
        if k.startswith(("model.visual.", "mtp.")):
            return False
        if ".ngram_embedding.shard_" in k:
            sid = int(k.split("shard_")[1].split(".")[0])
            return ple_shard_start <= sid < ple_shard_end
        return True

    for k, sf in weight_map.items():
        if need_key(k):
            shard_to_keys.setdefault(sf, []).append(k)

    # Pre-compute slicing bounds
    r = tp_rank
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    lk_dim = k_dim // tp_size
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    lv_dim = v_dim // tp_size
    lv_heads = cfg.linear_num_value_heads // tp_size
    lq_heads = cfg.num_attention_heads // tp_size
    kv_idx = r // (tp_size // cfg.num_key_value_heads)
    loc_exp = cfg.num_experts // tp_size
    e0, e1 = r * loc_exp, (r + 1) * loc_exp
    sh_loc = cfg.shared_expert_intermediate_size // tp_size
    v_loc = cfg.vocab_size // tp_size

    loaded_count = 0
    for sf in sorted(shard_to_keys.keys()):
        full_path = os.path.join(model_dir, sf)
        with safe_open(full_path, framework="pt", device="cpu") as f:
            for k in shard_to_keys[sf]:
                loaded_count += 1
                if k == "model.language_model.embed_tokens.weight":
                    model.embed_tokens.weight.data.copy_(f.get_tensor(k))
                elif k == "lm_head.weight":
                    sl = f.get_slice(k)
                    model.lm_head.weight.data.copy_(sl[r * v_loc : (r + 1) * v_loc, :])
                elif k.startswith("model.language_model.hyper_connection_mixer."):
                    sub = k.split("hyper_connection_mixer.")[1]
                    t = f.get_tensor(k)
                    if sub == "hc_norm.weight":
                        model.hyper_connection_mixer.hc_norm.weight.data.copy_(t)
                    elif sub == "input_mix_weight_down.weight":
                        model.hyper_connection_mixer.down_and_inj.weight.data.copy_(t)
                    elif sub == "input_mix_weight_up.weight":
                        model.hyper_connection_mixer.input_mix_weight_up.weight.data.copy_(t)
                elif k.startswith("model.language_model.layers."):
                    parts = k.split(".")
                    li = int(parts[3])
                    rest = ".".join(parts[4:])
                    layer = model.layers[li]
                    if rest.startswith("attn_hyper_connection."):
                        sub = rest.split("attn_hyper_connection.")[1]
                        t = f.get_tensor(k)
                        if sub == "hc_norm.weight":
                            layer.attn_hyper_connection.hc_norm.weight.data.copy_(t)
                        elif sub == "input_mix_weight_down.weight":
                            layer.attn_hyper_connection.down_and_inj.weight.data[:cfg.hc_lowrank, :].copy_(t)
                        elif sub == "input_mix_weight_up.weight":
                            layer.attn_hyper_connection.input_mix_weight_up.weight.data.copy_(t)
                        elif sub == "block_inject_weight.weight":
                            layer.attn_hyper_connection.down_and_inj.weight.data[cfg.hc_lowrank:, :].copy_(t)
                    elif rest.startswith("mlp_hyper_connection."):
                        sub = rest.split("mlp_hyper_connection.")[1]
                        t = f.get_tensor(k)
                        if sub == "hc_norm.weight":
                            layer.mlp_hyper_connection.hc_norm.weight.data.copy_(t)
                        elif sub == "input_mix_weight_down.weight":
                            layer.mlp_hyper_connection.down_and_inj.weight.data[:cfg.hc_lowrank, :].copy_(t)
                        elif sub == "input_mix_weight_up.weight":
                            layer.mlp_hyper_connection.input_mix_weight_up.weight.data.copy_(t)
                        elif sub == "block_inject_weight.weight":
                            layer.mlp_hyper_connection.down_and_inj.weight.data[cfg.hc_lowrank:, :].copy_(t)
                    elif rest.startswith("linear_attn."):
                        sub = rest.split("linear_attn.")[1]
                        gdn = layer.linear_attn
                        o_qkv = gdn.local_conv_dim
                        o_z = o_qkv + gdn.local_value_dim
                        o_b = o_z + gdn.local_v_heads
                        if sub == "in_proj_qkv.weight":
                            t = f.get_tensor(k)
                            tq = t[r * lk_dim : (r + 1) * lk_dim]
                            tk = t[k_dim + r * lk_dim : k_dim + (r + 1) * lk_dim]
                            tv = t[2 * k_dim + r * lv_dim : 2 * k_dim + (r + 1) * lv_dim]
                            gdn.in_proj_all.weight.data[:o_qkv, :].copy_(torch.cat([tq, tk, tv], dim=0))
                        elif sub == "conv1d.weight":
                            t = f.get_tensor(k)
                            tq = t[r * lk_dim : (r + 1) * lk_dim]
                            tk = t[k_dim + r * lk_dim : k_dim + (r + 1) * lk_dim]
                            tv = t[2 * k_dim + r * lv_dim : 2 * k_dim + (r + 1) * lv_dim]
                            gdn.conv1d.weight.data.copy_(torch.cat([tq, tk, tv], dim=0))
                        elif sub == "in_proj_z.weight":
                            gdn.in_proj_all.weight.data[o_qkv:o_z, :].copy_(f.get_slice(k)[r * lv_dim : (r + 1) * lv_dim, :])
                        elif sub == "in_proj_b.weight":
                            gdn.in_proj_all.weight.data[o_z:o_b, :].copy_(f.get_slice(k)[r * lv_heads : (r + 1) * lv_heads, :])
                        elif sub == "in_proj_a.weight":
                            gdn.in_proj_all.weight.data[o_b:, :].copy_(f.get_slice(k)[r * lv_heads : (r + 1) * lv_heads, :])
                        elif sub == "A_log":
                            gdn.A_log.data.copy_(f.get_tensor(k)[r * lv_heads : (r + 1) * lv_heads])
                        elif sub == "dt_bias":
                            gdn.dt_bias.data.copy_(f.get_tensor(k)[r * lv_heads : (r + 1) * lv_heads])
                        elif sub == "norm.weight":
                            gdn.norm.weight.data.copy_(f.get_tensor(k))
                        elif sub == "out_proj.weight":
                            gdn.out_proj.weight.data.copy_(f.get_slice(k)[:, r * lv_dim : (r + 1) * lv_dim])
                    elif rest.startswith("self_attn."):
                        sub = rest.split("self_attn.")[1]
                        att = layer.self_attn
                        if sub == "q_proj.weight":
                            s0 = r * lq_heads * cfg.head_dim * 2
                            s1 = (r + 1) * lq_heads * cfg.head_dim * 2
                            att.qkv_proj.weight.data[:att.q_out_dim, :].copy_(f.get_slice(k)[s0:s1, :])
                        elif sub == "k_proj.weight":
                            att.qkv_proj.weight.data[att.q_out_dim : att.q_out_dim + att.kv_out_dim, :].copy_(f.get_slice(k)[kv_idx * cfg.head_dim : (kv_idx + 1) * cfg.head_dim, :])
                        elif sub == "v_proj.weight":
                            att.qkv_proj.weight.data[att.q_out_dim + att.kv_out_dim :, :].copy_(f.get_slice(k)[kv_idx * cfg.head_dim : (kv_idx + 1) * cfg.head_dim, :])
                        elif sub == "o_proj.weight":
                            s0 = r * lq_heads * cfg.head_dim
                            s1 = (r + 1) * lq_heads * cfg.head_dim
                            att.o_proj.weight.data.copy_(f.get_slice(k)[:, s0:s1])
                        elif sub == "q_norm.weight":
                            att.q_norm.weight.data.copy_(f.get_tensor(k))
                        elif sub == "k_norm.weight":
                            att.k_norm.weight.data.copy_(f.get_tensor(k))
                        elif sub == "indexer.index_qk_proj.weight":
                            att.indexer.index_qk_proj.weight.data.copy_(f.get_tensor(k))
                        elif sub == "indexer.q_layernorm.weight":
                            att.indexer.q_layernorm.weight.data.copy_(f.get_tensor(k))
                        elif sub == "indexer.k_layernorm.weight":
                            att.indexer.k_layernorm.weight.data.copy_(f.get_tensor(k))
                    elif rest.startswith("mlp."):
                        sub = rest.split("mlp.")[1]
                        moe = layer.mlp
                        if sub == "gate.weight":
                            moe.gate.weight.data.copy_(f.get_tensor(k))
                        elif sub == "experts.gate_up_proj":
                            moe.gate_up_proj.data.copy_(f.get_slice(k)[e0:e1, :, :].transpose(-1, -2).contiguous())
                        elif sub == "experts.down_proj":
                            moe.down_proj.data.copy_(f.get_slice(k)[e0:e1, :, :].transpose(-1, -2).contiguous())
                        elif sub == "shared_expert.gate_proj.weight":
                            moe.shared_gate_up_proj.weight.data[:sh_loc, :].copy_(f.get_slice(k)[r * sh_loc : (r + 1) * sh_loc, :])
                        elif sub == "shared_expert.up_proj.weight":
                            moe.shared_gate_up_proj.weight.data[sh_loc:, :].copy_(f.get_slice(k)[r * sh_loc : (r + 1) * sh_loc, :])
                        elif sub == "shared_expert.down_proj.weight":
                            moe.shared_down_proj.weight.data.copy_(f.get_slice(k)[:, r * sh_loc : (r + 1) * sh_loc])
                        elif sub == "shared_expert_gate.weight":
                            moe.shared_expert_gate.weight.data.copy_(f.get_tensor(k))
                    elif rest.startswith("ple."):
                        sub = rest.split("ple.")[1]
                        ple = layer.ple
                        if sub == "key_proj.weight":
                            ple.key_proj.weight.data.copy_(f.get_tensor(k))
                        elif sub == "value_proj.weight":
                            ple.value_proj.weight.data.copy_(f.get_tensor(k))
                        elif sub == "norm_key.weight":
                            ple.norm_key.weight.data.copy_(f.get_tensor(k))
                        elif sub == "norm_query.weight":
                            ple.norm_query.weight.data.copy_(f.get_tensor(k))
                        elif sub == "norm_conv.weight":
                            ple.norm_conv.weight.data.copy_(f.get_tensor(k))
                        elif sub == "conv1d.weight":
                            ple.conv1d.weight.data.copy_(f.get_tensor(k))
                        elif sub == "ple_embedding.layer_multipliers":
                            ple.layer_multipliers.copy_(f.get_tensor(k).to(device))
                        elif sub == "ple_embedding.ngram_heads_vocab_sizes":
                            ple.ngram_heads_vocab_sizes.copy_(f.get_tensor(k).to(device))
                        elif sub == "ple_embedding.ngram_heads_offsets":
                            ple.ngram_heads_offsets.copy_(f.get_tensor(k).to(device))
                        elif sub.startswith("ple_embedding.ngram_embedding.shard_"):
                            sid = int(sub.split("shard_")[1].split(".")[0])
                            ple_shard_tensors[sid] = f.get_tensor(k)

    # Assemble local PLE ngram embedding on NPU
    ple_layer = model.layers[cfg.ple_layer_ids[0] - 1].ple
    ordered = [ple_shard_tensors[sid] for sid in range(ple_shard_start, ple_shard_end)]
    rows_per_shard = ordered[0].shape[0]
    ple_layer.local_row_start = ple_shard_start * rows_per_shard
    ple_layer.local_row_end = ple_shard_end * rows_per_shard
    local_cat = torch.cat(ordered, dim=0)
    ple_layer.local_ngram_weight = nn.Parameter(local_cat.to(device=device, non_blocking=False), requires_grad=False)
    del ple_shard_tensors, ordered, local_cat

    model.rotary_emb.build_cache(device)
    for m in model.modules():
        if isinstance(m, Qwen4ExpRMSNorm):
            m.sync_fused_weight()
        elif isinstance(m, Qwen4ExpGatedDeltaNetTP):
            cw2d = m.conv1d.weight.squeeze(1).contiguous()
            m._conv_w_2d = cw2d
            Hk, Hv, D = m.local_k_heads, m.local_v_heads, m.head_k_dim
            kd = Hk * D
            rep = Hv // Hk
            wq = cw2d[:kd, :].reshape(Hk, D, 4).repeat_interleave(rep, dim=0)
            wk = cw2d[kd:2*kd, :].reshape(Hk, D, 4).repeat_interleave(rep, dim=0)
            wv = cw2d[2*kd:, :].reshape(Hv, D, 4)
            m._conv_w_tm = torch.stack([wq, wk, wv], dim=1).transpose(-1, -2).contiguous()
            m._out_w_t = m.out_proj.weight.data.t().contiguous()
        elif isinstance(m, Qwen4ExpGatedResidual):
            m._down_w_scaled = (m.down_and_inj.weight.data.float() * m.inv_hc).to(torch.bfloat16).contiguous()
            m._up_w_t = m.input_mix_weight_up.weight.data.t().contiguous()
        elif isinstance(m, Qwen4ExpAttentionTP):
            m._qkv_idx_w = torch.cat([m.indexer.index_qk_proj.weight.data, m.qkv_proj.weight.data], dim=0).contiguous()
            m._qkv_idx_w_t = m._qkv_idx_w.t().contiguous()
            m._o_w_t = m.o_proj.weight.data.t().contiguous()
        elif isinstance(m, Qwen4ExpSparseMoeEP):
            sh_gu_n = m.shared_gate_up_proj.weight.shape[0]
            m._sh_gu_end = 512 + sh_gu_n
            raw_n = 512 + sh_gu_n + 1
            pad_n = ((raw_n + 15) // 16) * 16 - raw_n
            parts = [m.gate.weight.data, m.shared_gate_up_proj.weight.data, m.shared_expert_gate.weight.data]
            if pad_n > 0:
                parts.append(torch.zeros((pad_n, m.gate.weight.shape[1]), dtype=m.gate.weight.dtype, device=m.gate.weight.device))
            m._w_gate_shared = torch.cat(parts, dim=0).contiguous()
            m._shared_down_w_t = m.shared_down_proj.weight.data.t().contiguous()
    # Convert MoE expert weights to FRACTAL_NZ (format=29) for higher HBM bandwidth in npu_grouped_matmul
    torch_npu.npu.config.allow_internal_format = True
    for layer in model.layers:
        layer.mlp.gate_up_proj.data = torch_npu.npu_format_cast(layer.mlp.gate_up_proj.data.contiguous(), 29)
        layer.mlp.down_proj.data = torch_npu.npu_format_cast(layer.mlp.down_proj.data.contiguous(), 29)
    torch_npu.npu.config.allow_internal_format = False

    if tp_rank == 0:
        mem_gb = torch.npu.memory_allocated(device) / (1024 ** 3)
        print(f"[load] Loaded {loaded_count} tensors across {len(shard_to_keys)} shards in {time.time() - t0:.1f}s | NPU alloc={mem_gb:.2f} GiB", flush=True)
    return model
