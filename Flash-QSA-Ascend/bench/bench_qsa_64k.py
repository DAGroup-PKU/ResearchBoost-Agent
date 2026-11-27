"""Frozen QSA Layer 64K Microbenchmark (1x Ascend 910C, Hq=3, Hkv=1, D=256, budget=2048, ratio=4, BF16)."""
from __future__ import annotations
import argparse, json, math, os, sys, time
import torch
import torch.nn.functional as F
import torch_npu

# Import baseline QSA classes
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_target(path: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("qwen4_exp_target", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qwen4_exp_target"] = mod
    spec.loader.exec_module(mod)
    return mod


def time_fn(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def build_qsa_layer(mod, device):
    cfg = mod.Qwen4ExpConfig()
    cfg.layer_types = ("full_attention",)
    cfg.num_hidden_layers = 1
    torch.manual_seed(42)
    attn = mod.Qwen4ExpAttentionTP(cfg, layer_idx=0, tp_rank=0, tp_size=8, tp_group=None).to(device=device, dtype=torch.bfloat16)
    attn.tp_size = 1  # single-NPU microbench with TP=8 per-rank shapes (Hq=3, Hkv=1)
    # Initialize weights to realistic scale (std=0.02)
    for p in attn.parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, mean=0.0, std=0.02)
        else:
            torch.nn.init.zeros_(p)
    for m in attn.modules():
        if isinstance(m, mod.Qwen4ExpRMSNorm):
            m.sync_fused_weight()
    rotary = mod.Qwen4ExpRotaryEmbedding(cfg, device=device, max_cached_len=65664)
    rotary.build_cache(device)
    if not hasattr(rotary, "cos_cache") or rotary.cos_cache.shape[1] < 65600:
        # Manually extend rotary cache to 65600
        pos = torch.arange(65600, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, rotary.inv_freq.float())
        emb = torch.cat((freqs, freqs), dim=-1)
        rotary.cos_cache = emb.cos().to(torch.bfloat16).unsqueeze(0).contiguous()
        rotary.sin_cache = emb.sin().to(torch.bfloat16).unsqueeze(0).contiguous()
    return cfg, attn, rotary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--skip-full-64k", action="store_true")
    args = ap.parse_args()

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    mod = load_target(args.target)
    cfg, attn, rotary = build_qsa_layer(mod, device)
    attn.eval()

    results = {"target": args.target, "prefill_full": {}, "prefill_chunked_64k": {}, "decode_64k": {}}
    print(f"=== QSA 64K Microbenchmark: {args.target} ===", flush=True)

    # 1. Full-sequence prefill: L = 4096, 16384, 32768, 65536
    for L in [4096, 16384, 32768, 65536]:
        if L == 65536 and args.skip_full_64k:
            results["prefill_full"]["65536"] = {"error": "AICORE_TIMEOUT_507014 (>40 GiB dense mask)"}
            print("[PREFILL FULL L=65536] SKIPPED (verified AICORE_TIMEOUT_507014 on dense-mask baseline)", flush=True)
            continue
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats(device)
        try:
            cache = mod.Qwen4ExpHybridCache(cfg, batch_size=1, max_seq_len=L + 64, tp_size=8, device=device)
            x = torch.randn(1, L, cfg.hidden_size, dtype=torch.bfloat16, device=device)
            full_cos = rotary.cos_cache[:, :L, :]
            full_sin = rotary.sin_cache[:, :L, :]
            with torch.no_grad():
                def run_full():
                    cache.reset()
                    return attn(x, full_cos, full_sin, cache, start_pos=0)
                ms = time_fn(run_full, warmup=2, iters=5 if L <= 16384 else 3)
                # Breakdown: indexer only
                def run_idx():
                    return attn.indexer(x, full_cos, full_sin, cache, start_pos=0)
                idx_ms = time_fn(run_idx, warmup=2, iters=5 if L <= 16384 else 3)
            peak_gb = torch.npu.max_memory_allocated(device) / (1024 ** 3)
            sparse_flops = 4.0 * 1 * 3 * L * min(L, 2048) * 256
            dense_flops = 2.0 * 1 * 3 * L * L * 256  # causal half
            results["prefill_full"][str(L)] = {
                "total_ms": round(ms, 3),
                "indexer_ms": round(idx_ms, 3),
                "attn_proj_ms": round(max(ms - idx_ms, 0.0), 3),
                "peak_hbm_gib": round(peak_gb, 3),
                "sparse_tflops": round(sparse_flops / (ms * 1e9), 3),
                "dense_equiv_tflops": round(dense_flops / (ms * 1e9), 3),
            }
            print(f"[PREFILL FULL L={L:5d}] total={ms:8.2f} ms | idx={idx_ms:7.2f} ms | attn+proj={ms-idx_ms:7.2f} ms | peak={peak_gb:.2f} GiB", flush=True)
            del cache, x
        except Exception as e:
            err_msg = str(e).splitlines()[0][:180]
            results["prefill_full"][str(L)] = {"error": err_msg}
            print(f"[PREFILL FULL L={L:5d}] FAILED/OOM: {err_msg}", flush=True)
        torch.npu.empty_cache()

    # 2. Chunked prefill into 65536 KV: chunk=2048 and chunk=4096 (measure last chunk at kv_len=65536 AND total 64K)
    for chunk in [2048, 4096]:
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats(device)
        try:
            L = 65536
            cache = mod.Qwen4ExpHybridCache(cfg, batch_size=1, max_seq_len=L + 64, tp_size=8, device=device)
            x_chunk = torch.randn(1, chunk, cfg.hidden_size, dtype=torch.bfloat16, device=device)
            full_cos = rotary.cos_cache[:, :L, :]
            full_sin = rotary.sin_cache[:, :L, :]
            start_last = L - chunk
            # Pre-populate cache up to start_last
            cache.k_cache[0].normal_(0, 0.1)
            cache.v_cache[0].normal_(0, 0.1)
            cache.indexer_raw_keys[0].normal_(0, 0.1)
            if hasattr(cache, "indexer_block_keys") and 0 in cache.indexer_block_keys:
                cache.indexer_block_keys[0].normal_(0, 0.1)
                cache.indexer_block_count[0] = start_last // 4
            with torch.no_grad():
                def run_last_chunk():
                    if hasattr(cache, "indexer_block_count") and 0 in cache.indexer_block_count:
                        cache.indexer_block_count[0] = start_last // 4
                    return attn(x_chunk, full_cos, full_sin, cache, start_pos=start_last)
                last_ms = time_fn(run_last_chunk, warmup=2, iters=5)

                def run_last_idx():
                    if hasattr(cache, "indexer_block_count") and 0 in cache.indexer_block_count:
                        cache.indexer_block_count[0] = start_last // 4
                    return attn.indexer(x_chunk, full_cos, full_sin, cache, start_pos=start_last)
                last_idx_ms = time_fn(run_last_idx, warmup=2, iters=5)

                # Full 64K chunked sweep
                def run_all_chunks():
                    cache.reset()
                    for pos in range(0, L, chunk):
                        attn(x_chunk, full_cos[:, :pos + chunk, :], full_sin[:, :pos + chunk, :], cache, start_pos=pos)
                all_ms = time_fn(run_all_chunks, warmup=1, iters=2)
            peak_gb = torch.npu.max_memory_allocated(device) / (1024 ** 3)
            results["prefill_chunked_64k"][f"chunk_{chunk}"] = {
                "last_chunk_total_ms": round(last_ms, 3),
                "last_chunk_idx_ms": round(last_idx_ms, 3),
                "last_chunk_attn_proj_ms": round(max(last_ms - last_idx_ms, 0.0), 3),
                "full_64k_total_ms": round(all_ms, 3),
                "peak_hbm_gib": round(peak_gb, 3),
            }
            print(f"[PREFILL CHUNK={chunk} -> 64K] last_chunk={last_ms:7.2f} ms (idx={last_idx_ms:6.2f}) | full_64k={all_ms:8.2f} ms | peak={peak_gb:.2f} GiB", flush=True)
            del cache, x_chunk
        except Exception as e:
            err_msg = str(e).splitlines()[0][:180]
            results["prefill_chunked_64k"][f"chunk_{chunk}"] = {"error": err_msg}
            print(f"[PREFILL CHUNK={chunk} -> 64K] FAILED: {err_msg}", flush=True)
        torch.npu.empty_cache()

    # 3. Decode at 64K: kv_len=65536, S=1, B=1, 16, 32
    for B in [1, 16, 32]:
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats(device)
        try:
            L = 65536
            cache = mod.Qwen4ExpHybridCache(cfg, batch_size=B, max_seq_len=L + 16, tp_size=8, device=device)
            cache.k_cache[0].normal_(0, 0.1)
            cache.v_cache[0].normal_(0, 0.1)
            cache.indexer_raw_keys[0].normal_(0, 0.1)
            if hasattr(cache, "indexer_block_keys") and 0 in cache.indexer_block_keys:
                cache.indexer_block_keys[0].normal_(0, 0.1)
                cache.indexer_block_count[0] = (L - 1) // 4
            x = torch.randn(B, 1, cfg.hidden_size, dtype=torch.bfloat16, device=device)
            full_cos = rotary.cos_cache[:, :L, :].expand(B, L, -1)
            full_sin = rotary.sin_cache[:, :L, :].expand(B, L, -1)
            with torch.no_grad():
                def run_dec():
                    if hasattr(cache, "indexer_block_count") and 0 in cache.indexer_block_count:
                        cache.indexer_block_count[0] = (L - 1) // 4
                    return attn(x, full_cos, full_sin, cache, start_pos=L - 1)
                ms = time_fn(run_dec, warmup=3, iters=15)

                def run_dec_idx():
                    if hasattr(cache, "indexer_block_count") and 0 in cache.indexer_block_count:
                        cache.indexer_block_count[0] = (L - 1) // 4
                    return attn.indexer(x, full_cos, full_sin, cache, start_pos=L - 1)
                idx_ms = time_fn(run_dec_idx, warmup=3, iters=15)
            peak_gb = torch.npu.max_memory_allocated(device) / (1024 ** 3)
            results["decode_64k"][f"B{B}"] = {
                "total_ms": round(ms, 3),
                "indexer_ms": round(idx_ms, 3),
                "attn_proj_ms": round(max(ms - idx_ms, 0.0), 3),
                "peak_hbm_gib": round(peak_gb, 3),
            }
            print(f"[DECODE 64K B={B:2d}] total={ms:7.3f} ms | idx={idx_ms:7.3f} ms | attn+proj={ms-idx_ms:7.3f} ms | peak={peak_gb:.2f} GiB", flush=True)
            del cache, x
        except Exception as e:
            err_msg = str(e).splitlines()[0][:180]
            results["decode_64k"][f"B{B}"] = {"error": err_msg}
            print(f"[DECODE 64K B={B:2d}] FAILED: {err_msg}", flush=True)
        torch.npu.empty_cache()

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
