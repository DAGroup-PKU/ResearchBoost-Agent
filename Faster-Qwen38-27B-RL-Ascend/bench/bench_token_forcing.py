"""Mandatory Token-Forcing Logprob Parity Check on real Step 0 256K trajectories.

Scores the EXACT SAME forced token sequences from step_0.pt on both:
  1. Prefill chunks (via runner.model.forward hook + model.compute_logits)
  2. Decode steps (via runner.execute_model forced-token teacher forcing)
Works identically across untouched Eager Baseline, Optimized TP=4, and Optimized TP=2.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml


STEP0_PATH = (
    "<SHARED_FS>"
    "author/projects/qwen38_27b_910c_rl_128npu/output/"
    "qwen38_128npu_256k_tis_grpo_16x8_10steps/sample_cache/step_0.pt"
)


def load_real_trajectories(path: str, num_trajs: int, prefill_len: int, decode_len: int) -> list[dict]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    samples = data["samples_list"]
    trajs = []
    need = prefill_len + decode_len
    for idx, s in enumerate(samples):
        ids = s.input_ids if hasattr(s, "input_ids") else s["input_ids"]
        toks = ids.reshape(-1).tolist()
        if len(toks) < need:
            continue
        trajs.append({
            "idx": idx,
            "orig_len": int(ids.numel()),
            "prefill_ids": toks[:prefill_len],
            "decode_ids": toks[prefill_len:need],
        })
        if len(trajs) >= num_trajs:
            break
    return trajs


def gather_token_logprobs(model, hidden_states: torch.Tensor, target_ids: torch.Tensor, chunk_sz: int = 512) -> torch.Tensor:
    """Compute exact log P(target_id | hidden) in FP32 using the model TP-sharded LM head."""
    # Note: model.compute_logits runs lm_head + TP all_gather -> full [N, vocab] logits on rank 0 (or all ranks)
    N = hidden_states.shape[0]
    out_lps = []
    for s in range(0, N, chunk_sz):
        e = min(s + chunk_sz, N)
        h = hidden_states[s:e]
        logits = model._orig_compute_logits(h, None)
        if logits is not None:
            lsm = F.log_softmax(logits.float(), dim=-1)
            tgt = target_ids[s:e].to(logits.device, dtype=torch.long)
            lp = lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu().to(torch.float64)
            out_lps.append(lp)
    if out_lps:
        return torch.cat(out_lps, dim=0)
    return torch.empty(0, dtype=torch.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", default="/workdir/models/Qwen3.8-27B")
    parser.add_argument("--step0", default=STEP0_PATH)
    parser.add_argument("--num-trajs", type=int, default=4)
    parser.add_argument("--prefill-len", type=int, default=8192)
    parser.add_argument("--decode-len", type=int, default=64)
    parser.add_argument("--save-ref", default=None)
    parser.add_argument("--compare-ref", default=None)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--disable-gdn-graph", action="store_true")
    parser.add_argument("--use-ref-solve-tril", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("VLLM_USE_V1", "1")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_SSM_CONV_STATE_LAYOUT", "DS")

    import torch_npu  # noqa: F401
    from torch_npu.contrib import transfer_to_npu  # noqa: F401

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")

    from ares.commons.global_vars import set_vllm_version
    set_vllm_version("085")
    from ares.engines.vllm_plugins import AresLLM
    from ares.engines.request_context_manager import MockRequestContext, set_req_ctx
    from ares.engines._vllm_0_8_5.sampling_params import SamplingParams

    set_req_ctx(MockRequestContext())

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    cfg.pop("use_async_engine", None)
    cfg["distributed_executor_backend"] = "external_launcher"
    cfg["use_async_engine"] = False
    cfg["skip_tokenizer_init"] = True
    cfg["disable_log_stats"] = False
    cfg["seed"] = 0
    cfg["profile_config"] = SimpleNamespace(hope_profiler_enabled=False)

    trajs = load_real_trajectories(args.step0, args.num_trajs, args.prefill_len, args.decode_len)

    t0 = time.perf_counter()
    if args.disable_gdn_graph:
        import ares.engines.vllm_plugins.ascend.model_executor.layers.gdn_ops_manual as gm
        gm._PREFILL_GRAPH_M = 999999
    if args.use_ref_solve_tril:
        import ares.engines.vllm_plugins.ascend.model_executor.layers.gdn_ops_manual as gm
        def _ref_solve(L_strict):
            N = L_strict.shape[-1]
            I = torch.eye(N, dtype=L_strict.dtype, device=L_strict.device)
            return torch.linalg.solve_triangular(I + L_strict, I.expand_as(L_strict), upper=False)
        gm._batched_solve_unit_lower_tri = _ref_solve
    llm = AresLLM(model=args.model, is_eval=True, **cfg)
    load_s = time.perf_counter() - t0

    runner = llm.llm_engine.model_executor.driver_worker.model_runner
    model = runner.model

    # Run 1 trajectory at a time so prefill chunks & decode steps map 1:1 to exact token positions
    prefill_lps_all = []
    decode_lps_all = []

    orig_model_fwd = model.forward
    orig_compute_logits = model.compute_logits
    model._orig_compute_logits = orig_compute_logits
    orig_exec = runner.execute_model

    state = {"active": False, "traj": None, "pos": 0, "dec_step": 0, "pf_lps": [], "dc_lps": []}

    def hooked_model_fwd(*f_args, **f_kwargs):
        out = orig_model_fwd(*f_args, **f_kwargs)
        if not state["active"]:
            return out
        inp_ids = f_kwargs.get("input_ids", f_args[0] if f_args else None)
        n_total = inp_ids.shape[0]
        full_seq = state["traj"]["prefill_ids"] + state["traj"]["decode_ids"]
        cur_pos = state["pos"]
        if cur_pos < len(state["traj"]["prefill_ids"]):
            n_real = min(n_total, len(state["traj"]["prefill_ids"]) - cur_pos)
            tgt = torch.tensor(full_seq[cur_pos + 1 : cur_pos + n_real + 1], dtype=torch.long)
            lp = gather_token_logprobs(model, out[:n_real], tgt)
            if local_rank == 0:
                state["pf_lps"].append(lp)
            state["pos"] += n_real
        return out

    def hooked_compute_logits(hidden_states, sampling_metadata):
        logits = orig_compute_logits(hidden_states, sampling_metadata)
        if state["active"] and state["pos"] >= len(state["traj"]["prefill_ids"]):
            # Decode step (works identically for Eager AND ACLGraph!)
            dec_idx = state["dec_step"]
            # dec_idx==0 is the logits from last prefill token (already scored in pf_lps),
            # dec_idx>=1 are true decode steps scoring decode_ids[dec_idx]
            if dec_idx >= 1 and dec_idx < len(state["traj"]["decode_ids"]):
                if logits is not None:
                    lsm = F.log_softmax(logits[:1].float(), dim=-1)
                    tgt = int(state["traj"]["decode_ids"][dec_idx])
                    lp = lsm[0, tgt].cpu().to(torch.float64).unsqueeze(0)
                    if local_rank == 0:
                        state["dc_lps"].append(lp)
        return logits

    def hooked_exec(*e_args, **e_kwargs):
        out = orig_exec(*e_args, **e_kwargs)
        if state["active"] and out is not None and out.sampled_token_ids and len(out.sampled_token_ids[0]) > 0:
            dec_idx = state["dec_step"]
            if dec_idx < len(state["traj"]["decode_ids"]):
                forced_tok = int(state["traj"]["decode_ids"][dec_idx])
                out.sampled_token_ids[0][0] = forced_tok
                state["dec_step"] += 1
        return out

    model.forward = hooked_model_fwd
    model.compute_logits = hooked_compute_logits
    runner.execute_model = hooked_exec

    sampling = SamplingParams(
        max_tokens=args.decode_len,
        temperature=0.0,
        ignore_eos=True,
        detokenize=False,
    )

    torch.npu.synchronize()
    t1 = time.perf_counter()
    for tr in trajs:
        state["active"] = True
        state["traj"] = tr
        state["pos"] = 0
        state["dec_step"] = 0
        state["pf_lps"] = []
        state["dc_lps"] = []
        _ = llm.generate([{"prompt_token_ids": tr["prefill_ids"]}], sampling_params=sampling, use_tqdm=False)
        state["active"] = False
        if local_rank == 0:
            prefill_lps_all.append(torch.cat(state["pf_lps"], dim=0))
            decode_lps_all.append(torch.cat(state["dc_lps"], dim=0))
    torch.npu.synchronize()
    run_s = time.perf_counter() - t1

    if local_rank == 0:
        pf_lp = torch.cat(prefill_lps_all, dim=0)
        dc_lp = torch.cat(decode_lps_all, dim=0)
        all_lp = torch.cat([pf_lp, dc_lp], dim=0)
        nonfinite = int((~torch.isfinite(all_lp)).sum().item())

        def stats(lp_cur, lp_ref):
            diff = (lp_cur - lp_ref).abs()
            lr = lp_cur - lp_ref
            k3 = (torch.exp(lr) - 1.0 - lr).mean().item()
            return {
                "n_tokens": int(lp_cur.numel()),
                "nonfinite": int((~torch.isfinite(lp_cur)).sum().item()),
                "approx_kl": round(k3, 8),
                "mean_signed_kl": round((lp_ref - lp_cur).mean().item(), 8),
                "abs_mean": round(diff.mean().item(), 6),
                "abs_p50": round(torch.quantile(diff, 0.50).item(), 6),
                "abs_p95": round(torch.quantile(diff, 0.95).item(), 6),
                "abs_p99": round(torch.quantile(diff, 0.99).item(), 6),
                "max_abs_diff": round(diff.max().item(), 6),
            }

        result = {
            "config": args.config,
            "num_trajs": len(trajs),
            "prefill_len": args.prefill_len,
            "decode_len": args.decode_len,
            "total_scored_tokens": int(all_lp.numel()),
            "prefill_tokens": int(pf_lp.numel()),
            "decode_tokens": int(dc_lp.numel()),
            "nonfinite": nonfinite,
            "load_s": round(load_s, 2),
            "scoring_s": round(run_s, 2),
        }
        if args.save_ref:
            torch.save({"trajs": trajs, "pf_lp": pf_lp, "dc_lp": dc_lp, "meta": result}, args.save_ref)
            print(f"[TOKEN_FORCING_REF_SAVED] {args.save_ref} | {json.dumps(result)}", flush=True)
        if args.compare_ref:
            ref = torch.load(args.compare_ref, map_location="cpu", weights_only=False)
            ref_all = torch.cat([ref["pf_lp"], ref["dc_lp"]], dim=0)
            result["all"] = stats(all_lp, ref_all)
            result["prefill"] = stats(pf_lp, ref["pf_lp"])
            result["decode"] = stats(dc_lp, ref["dc_lp"])
            result["pass"] = bool(nonfinite == 0 and result["all"]["approx_kl"] < 1e-3)
            d_pf = (pf_lp - ref["pf_lp"]).abs()
            topv, topi = torch.topk(d_pf, min(10, d_pf.numel()))
            worst = [(int(i), int(i)//args.prefill_len, int(i)%args.prefill_len, round(float(ref["pf_lp"][i]), 4), round(float(pf_lp[i]), 4), round(float(v), 4)) for v, i in zip(topv, topi)]
            print(f"[WORST_POS] (flat, traj, pos, ref, cur, diff): {worst}", flush=True)
            # Also print per-chunk (0..4095 vs 4096..8191) abs_p95 for traj 0
            t0_d = d_pf[:args.prefill_len]
            print(f"[TRAJ0_HALVES] first4k_p95={torch.quantile(t0_d[:4096], 0.95).item():.6f} max={t0_d[:4096].max().item():.6f} | second4k_p95={torch.quantile(t0_d[4096:], 0.95).item():.6f} max={t0_d[4096:].max().item():.6f}", flush=True)
            print(f"[TOKEN_FORCING_PARITY] {json.dumps(result)}", flush=True)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(result, indent=2))

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
