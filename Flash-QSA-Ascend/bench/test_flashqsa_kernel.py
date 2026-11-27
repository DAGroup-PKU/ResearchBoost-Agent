"""Kernel-level numerical parity & latency benchmark for Ascend C flashqsa_cann::sparse_attn_fwd."""
from __future__ import annotations
import json, math, os, time
import torch
import torch.nn.functional as F
import torch_npu

SO_PATH = "./ascendc_ext/flash_qsa/build/libflashqsa_cann.so"
torch.ops.load_library(SO_PATH)


def ref_qsa_sparse_attn(Q, K, V, top_blocks, q_pos, compress_ratio=4, scale=None):
    """Exact FP32 reference QSA sparse attention (selected 4-tok blocks + causal tail)."""
    B, Hq, S, D = Q.shape
    L_kv = K.shape[2]
    if scale is None:
        scale = D ** -0.5
    Qf = Q.float()
    Kf = K.float()  # [B, 1, L_kv, D]
    Vf = V.float()
    out = torch.zeros_like(Qf)
    for b in range(B):
        for s in range(S):
            p = int(q_pos[s].item())
            blks = top_blocks[b, s].tolist()
            toks = []
            for blk in blks:
                if blk >= 0 and (blk + 1) * compress_ratio - 1 <= p:
                    base = blk * compress_ratio
                    toks.extend([base, base + 1, base + 2, base + 3])
            tail_start = ((p + 1) // compress_ratio) * compress_ratio
            for t in range(tail_start, p + 1):
                toks.append(t)
            idx = torch.tensor(toks, dtype=torch.long, device=Q.device)
            k_sel = Kf[b, 0, idx, :]  # [N, D]
            v_sel = Vf[b, 0, idx, :]  # [N, D]
            scores = torch.matmul(Qf[b, :, s, :], k_sel.transpose(0, 1)) * scale  # [Hq, N]
            probs = torch.softmax(scores, dim=-1)
            out[b, :, s, :] = torch.matmul(probs, v_sel)
    return out.to(Q.dtype)


def time_fn(fn, warmup=3, iters=15):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main():
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    Hq, Hkv, D, cr, K_blk = 3, 1, 256, 4, 512
    scale = D ** -0.5

    print("=== 1. Kernel-Level Numerical Parity Tests ===", flush=True)
    parity_cases = [
        ("prefill_L4096_S16",   1, 16, 4096,  4080),
        ("prefill_L16384_S16",  1, 16, 16384, 16368),
        ("prefill_L65536_S16",  1, 16, 65536, 65520),
        ("prefill_early_pos",   1, 16, 4096,  0),     # tests partial valid blocks + causal tail 0..3
        ("decode_64k_B1",       1, 1,  65536, 65535), # tests split-K FlashDecoding!
        ("decode_64k_B1_tail2", 1, 1,  65536, 65533), # tail_len = 2 (65532, 65533)
        ("decode_64k_B16",      16, 1, 65536, 65535), # tests split-K B=16!
        ("decode_64k_B32",      32, 1, 65536, 65535), # tests B=32 (split_k=1)
    ]
    parity_results = {}
    all_pass = True
    for name, B, S, L, start_pos in parity_cases:
        torch.manual_seed(1234)
        Q = torch.randn(B, Hq, S, D, dtype=torch.bfloat16, device=device)
        K = torch.randn(B, Hkv, L, D, dtype=torch.bfloat16, device=device)
        V = torch.randn(B, Hkv, L, D, dtype=torch.bfloat16, device=device)
        num_blocks = L // cr
        # Generate distinct random block indices per (b, s)
        scores_rand = torch.randn(B, S, num_blocks, device=device)
        top_blocks = scores_rand.topk(min(K_blk, num_blocks), dim=-1).indices.to(torch.int32).contiguous()
        q_pos = torch.arange(start_pos, start_pos + S, dtype=torch.int32, device=device)

        out_kernel = torch.ops.flashqsa_cann.sparse_attn_fwd(Q, K, V, top_blocks, q_pos, cr, scale)
        torch.npu.synchronize()
        out_ref = ref_qsa_sparse_attn(Q, K, V, top_blocks, q_pos, cr, scale)

        kf = out_kernel.float()
        rf = out_ref.float()
        cos = float(F.cosine_similarity(kf.reshape(1, -1), rf.reshape(1, -1)).item())
        rel_l2 = float((kf - rf).norm().item() / (rf.norm().item() + 1e-12))
        max_abs = float((kf - rf).abs().max().item())
        ok = (cos > 0.9995) and (rel_l2 < 5e-3)
        all_pass = all_pass and ok
        parity_results[name] = {"cos_sim": round(cos, 6), "rel_l2": round(rel_l2, 6), "max_abs": round(max_abs, 5), "pass": ok}
        status = "PASS" if ok else "FAIL"
        print(f"  [{name:20s}] cos={cos:.6f} rel_L2={rel_l2:.6f} max_abs={max_abs:.5f} -> {status}", flush=True)

    print("\n=== 2. Kernel-Level Latency Benchmarks (Ascend C FlashQSA) ===", flush=True)
    bench_cases = [
        ("prefill_L4096_S4096",    1, 4096,  4096,  0),
        ("prefill_L16384_S16384",  1, 16384, 16384, 0),
        ("prefill_L32768_S32768",  1, 32768, 32768, 0),
        ("prefill_L65536_S65536",  1, 65536, 65536, 0),
        ("chunk2048_into_64k",     1, 2048,  65536, 63488),
        ("chunk4096_into_64k",     1, 4096,  65536, 61440),
        ("decode_64k_B1",          1, 1,     65536, 65535),
        ("decode_64k_B16",         16, 1,    65536, 65535),
        ("decode_64k_B32",         32, 1,    65536, 65535),
    ]
    bench_results = {}
    for name, B, S, L, start_pos in bench_cases:
        torch.npu.empty_cache()
        Q = torch.randn(B, Hq, S, D, dtype=torch.bfloat16, device=device)
        K = torch.randn(B, Hkv, L, D, dtype=torch.bfloat16, device=device)
        V = torch.randn(B, Hkv, L, D, dtype=torch.bfloat16, device=device)
        num_blocks = L // cr
        top_blocks = torch.randint(0, num_blocks, (B, S, K_blk), dtype=torch.int32, device=device)
        q_pos = torch.arange(start_pos, start_pos + S, dtype=torch.int32, device=device)
        iters = 3 if S >= 32768 else (10 if S >= 2048 else 50)
        ms = time_fn(lambda: torch.ops.flashqsa_cann.sparse_attn_fwd(Q, K, V, top_blocks, q_pos, cr, scale), warmup=3, iters=iters)
        sparse_flops = 4.0 * B * Hq * S * (K_blk * cr) * D
        tflops = sparse_flops / (ms * 1e9)
        bench_results[name] = {"ms": round(ms, 4), "sparse_tflops": round(tflops, 3)}
        print(f"  [{name:22s}] {ms:8.4f} ms | sparse_TFLOPS={tflops:.3f}", flush=True)
        del Q, K, V, top_blocks, q_pos

    out_path = "<WORK_DIR>.json"
    with open(out_path, "w") as f:
        json.dump({"all_pass": all_pass, "parity": parity_results, "bench": bench_results}, f, indent=2)
    print(f"[SAVED] {out_path} | all_pass={all_pass}", flush=True)
    assert all_pass, "Kernel parity check failed!"


if __name__ == "__main__":
    main()
