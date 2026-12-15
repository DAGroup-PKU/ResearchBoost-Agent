"""Run the historical tensor/expert-parallel SGLang engine on generated requests and time matched decode lengths."""
import argparse
import json
import os
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter


def serving_argv(model, ranks, extra):
    return ["--model-path",str(model),"--tp",str(ranks),"--ep",str(ranks),"--mem-fraction-static","0.85",
          "--chunked-prefill-size","8192","--linear-attn-prefill-backend","flashinfer",
          "--linear-attn-decode-backend","flashinfer","--mamba-ssm-dtype","bfloat16",
          "--kv-cache-dtype","fp8_e4m3","--cuda-graph-bs-decode","8","--log-level","warning",
          *extra]


def measure(args):
    switches=json.loads(args.switches.read_text())
    os.environ.update(switches["environment"])
    if args.backup is not None and args.ranks == 4:
        os.environ["SGLANG_OPT_SM90_MOE_REP4"] = str(args.backup)
    elif args.backup is not None:
        name = "SGLANG_OPT_SM90_MOE_EP8_BACKUP_R"
        if int(switches["environment"].get(name, "0")) <= 0:
            raise ValueError("Expected the historical EP8 backup configuration")
        if not args.backup:
            os.environ[name] = "0"
    import sglang as sgl
    from sglang.srt.server_args import prepare_server_args
    argv = serving_argv(args.model, args.ranks, switches["server_args"])
    if args.capture:
        argv.append("--disable-cuda-graph")
    engine=sgl.Engine(server_args=prepare_server_args(argv))
    try:
        def generate(seed, count):
            rng=Random(seed)
            prompts=[[rng.randrange(512,100000) for _ in range(args.context)] for _ in range(8)]
            begin=perf_counter()
            sampling = dict(temperature=0, max_new_tokens=count, ignore_eos=True)
            kwargs = {}
            if args.sampled_logprobs:
                sampling.update(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0)
                kwargs.update(return_logprob=True, top_logprobs_num=0)
            result = engine.generate(input_ids=prompts, sampling_params=sampling, **kwargs)
            if args.sampled_logprobs and any(len(r["meta_info"]["output_token_logprobs"]) != count for r in result):
                raise ValueError("Missing sampled-token probabilities")
            elapsed=perf_counter()-begin
            if len(result)!=8 or any(r["meta_info"]["completion_tokens"] != count or
                                     r["meta_info"]["prompt_tokens"] != args.context for r in result):
                raise ValueError("Incomplete batch")
            return elapsed
        if args.capture:
            generate(args.capture_seed,16)
            return dict(diagnostic=True,context=args.context,capture_seed=args.capture_seed)
        generate(121,16)
        if args.forward_timings:
            directory = args.forward_timings
            if args.profile_with_timer:
                engine.start_profile(output_dir=str(args.profile_with_timer), num_steps=12,
                                     activities=["GPU"], profile_by_stage=True,
                                     profile_stages=["decode"], with_stack=False, record_shapes=False)
            (directory / "armed").touch(exist_ok=False)
            generate(129,64)
            ranks = [json.loads((directory / f"rank{r}.json").read_text()) for r in range(args.ranks)]
            if any(len(times) != 40 or min(times) <= 0 for times in ranks):
                raise ValueError("Incomplete forward graph timing")
            return dict(median_max_rank_graph_ms=median(map(max, zip(*ranks))), steps=40,
                        context=args.context, backup=args.backup)
        if args.profile_dir:
            engine.start_profile(output_dir=str(args.profile_dir), num_steps=12,
                                 activities=["GPU"], profile_by_stage=True,
                                 profile_stages=["decode"], with_stack=False, record_shapes=False)
            generate(129,48)
            return dict(profile_dir=str(args.profile_dir), context=args.context, backup=args.backup)
        durations=[]
        for trial in range(3):
            # Independent, equal-length prefixes avoid reuse between the paired measurements.
            counts=(32,96) if trial%2==0 else (96,32)
            observations={count:generate(122+2*trial+i,count) for i,count in enumerate(counts)}
            durations.append(observations)
        ms=[1000*(row[96]-row[32])/64 for row in durations]
        return dict(context=args.context, batch=8, backup=args.backup, windows_s=durations,
                    incremental_decode_ms=ms,median_ms=median(ms))
    finally:
        engine.shutdown()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("switches",type=Path)
    p.add_argument("--ranks",type=int,choices=(4,8),default=4)
    config=p.add_mutually_exclusive_group(required=True)
    config.add_argument("--backup",type=int,choices=(0,1))
    config.add_argument("--as-submitted",action="store_true",help="Use the submitted source and switches without toggle overrides")
    p.add_argument("--capture-seed", type=int, default=121)
    p.add_argument("--context",type=int,default=8192)
    p.add_argument("--sampled-logprobs", action="store_true", help="Use the BS8 judge sampling settings and request token probabilities")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--capture",action="store_true")
    mode.add_argument("--profile-dir",type=Path)
    mode.add_argument("--forward-timings",type=Path)
    p.add_argument("--profile-with-timer",type=Path,help="Collect a GPU trace around the first 12 timed steps")
    a=p.parse_args()
    if a.profile_with_timer and not a.forward_timings:
        p.error("--profile-with-timer requires --forward-timings")
    print(json.dumps(measure(a)),flush=True)
