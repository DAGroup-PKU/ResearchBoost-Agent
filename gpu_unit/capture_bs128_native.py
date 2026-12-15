"""Run a separate eager TP16 or attention-DP2 diagnostic on generated token IDs after native timing."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import time



def merge_replicas(first, second):
    import torch
    for key, width in (("scores", 512), ("selected", 10), ("weights", 10)):
        if first[key].shape != (60, 128, width) or first[key].dtype != second[key].dtype:
            raise ValueError(f"Invalid gathered router {key} geometry or dtype")
        if not torch.equal(first[key], second[key]):
            raise ValueError(f"Attention replicas disagree on gathered router {key}")
    lengths = [record["sequence_lengths"] for record in (first, second)]
    if any(x.shape != (64,) or x.dtype not in (torch.int32, torch.int64) or x.min() < 1 for x in lengths):
        raise ValueError("Missing local sequence lengths for balanced attention DP")
    result = dict(first, sequence_lengths=torch.cat(lengths))
    if "rids" in first or "rids" in second:
        for field in ("input_ids", "positions"):
            result[field] = torch.cat([first[field], second[field]])
        result["rids"] = first["rids"] + second["rids"]
        if len(set(result["rids"])) != 128:
            raise ValueError("Overlapping attention replica request IDs")
        for layer, hidden in first["layer_hidden"].items():
            if not torch.equal(hidden, second["layer_hidden"][layer]):
                raise ValueError("Attention replicas disagree on gathered MoE inputs")
    return result


def run(rank, mode, aligned=False, layer0=False, detail=False):
    import requests
    import bench_bs128_397b_ep16 as bench
    from capture_seed_router import instrument

    if detail:
        layer0 = True
    if layer0:
        aligned = True
    name = "layer0-router" if layer0 else ("aligned-router" if aligned else "router")
    if detail:
        name = "gdn-detail"
    sync = Path("/sync") / name
    output = Path("/work/out") / name
    tree = bench.B.materialize(bench.B.tree_of("/cand/qwen35moe_bs8"), Path("/tmp/router-candidate"))
    model = tree / "python/sglang/srt/models/qwen2_moe.py"
    model.write_text(instrument(model.read_text()))
    if layer0:
        import capture_bs128_layer0
        attention = model.with_name("qwen3_5.py")
        attention.write_text(capture_bs128_layer0.instrument(attention.read_text()))
        if detail:
            kernel = tree / "python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py"
            kernel.write_text(capture_bs128_layer0.instrument_kernel(kernel.read_text()))
    env, flags = bench.B.candidate_switches(f"/control/{mode}/switches.json")
    output.mkdir(exist_ok=True)
    env.update(RBB_ROUTER_ROWS="128", RBB_ROUTER_RANKS="0,8" if mode.startswith("dp2") else "0",
               RBB_ROUTER_DP_SIZE="2" if mode.startswith("dp2") else "1",
               RBB_DIAGNOSTIC_DIR=str(output))
    if detail:
        env["RBB_GDN_DETAIL"] = "1"
    if aligned:
        env["RBB_ROUTER_ROW_IDENTITY"] = "1"
    os.environ["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")])
    bench.sync_barrier(sync, "ready", rank)
    process, log = bench.launch_sglang_node(
        tree, "/opt/researchboost/assets/Qwen3.5-397B-A17B", rank, os.environ.get("MASTER_ADDR", "10.0.0.1"),
        29760, 30760, output / f"server_r{rank}.log", env, flags, "eth0",
        ",".join(f"mlx5_bond_{i}:1" for i in range(8)), "3", ["--disable-cuda-graph"])
    done = sync / "finished"
    try:
        if rank:
            deadline = time.monotonic() + 5400
            while not done.exists():
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("Router diagnostic worker stopped or timed out")
                time.sleep(2)
        else:
            url = "http://127.0.0.1:30760"
            if bench.wait_server_ready(url, process)["status"] != "ok":
                raise RuntimeError("Router diagnostic did not become ready")
            rng = Random(397128)
            prompts = [[rng.randrange(512, 100000) for _ in range(8192)] for _ in range(128)]
            ids = [f"synthetic-{i:03d}" for i in range(len(prompts))]
            identity_args = dict(rid=ids, return_logprob=True, logprob_start_len=-1) if aligned else {}
            response = requests.post(url + "/generate", json={
                **identity_args, "input_ids": prompts, "sampling_params": {
                    "temperature": 0, "max_new_tokens": 256, "ignore_eos": True}}, timeout=2400)
            response.raise_for_status()
            results = response.json()
            if len(results) != 128 or any(item["meta_info"]["completion_tokens"] != 256 for item in results):
                raise ValueError("Incomplete diagnostic batch")
            if aligned:
                manifest = {}
                for item in results:
                    meta = item["meta_info"]
                    rid = meta["id"]
                    generated = [x[1] for x in meta["output_token_logprobs"]]
                    if rid in manifest or rid not in ids or len(generated) != 256:
                        raise ValueError("Unmatched synthetic response")
                    prompt = prompts[ids.index(rid)]
                    manifest[rid] = dict(prompt_sha256=sha256(json.dumps(prompt).encode()).hexdigest(),
                                         prompt_length=len(prompt), generated=generated)
                (output / "sequences.json").write_text(json.dumps(manifest))
            if not all((output / f"router-step{i}-rank0.pt").is_file() for i in range(4)):
                raise ValueError("Missing full-batch router observations")
            if mode.startswith("dp2"):
                import torch
                for step in range(4):
                    files = [output / f"router-step{step}-rank{r}.pt" for r in (0, 8)]
                    row = merge_replicas(*(torch.load(p, weights_only=True, map_location="cpu") for p in files))
                    torch.save(row, output / f"router-step{step}-global.pt")
            if layer0 and not all((output / f"attention-step{step}-rank{r}.pt").is_file()
                                  for step in range(4) for r in range(16)):
                raise ValueError("Incomplete first-layer attention observations")
            (output / "complete").touch(exist_ok=False)
    finally:
        if rank == 0:
            done.touch()
        bench.stop_proc(process, log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank", type=int, choices=[0, 1])
    parser.add_argument("--mode", choices=("tp16", "dp2", "dp2-prefill"), default="tp16")
    parser.add_argument("--aligned", action="store_true")
    parser.add_argument("--layer0", action="store_true")
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    run(args.rank, args.mode, args.aligned, args.layer0, args.detail)
