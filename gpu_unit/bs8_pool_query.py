"""Run the submitted framework's model construction and cache sizing in its CPU container."""
import argparse
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from sglang_kv_worker import cache_configurator
from sglang_model_memory import build_qwen_moe, resident_storage_sizes


@contextmanager
def configured_pool(model_dir, manifest):
    os.environ.update(manifest["environment"])
    from sglang.srt.runtime_context import SpawnRanks, override_platform, publish
    from sglang.srt.server_args import ServerArgs
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--page-size", type=int, required=True)
    cli.add_argument("--scheduler-recv-interval", type=int, required=True)
    cli.add_argument("--max-running-requests", type=int, default=None)
    cli.add_argument("--max-total-tokens", type=int, default=None)
    cli.add_argument("--mem-fraction-static", type=float, default=None)
    cli.add_argument("--max-mamba-cache-size", type=int, default=None)
    cli.add_argument("--mamba-full-memory-ratio", type=float, default=None)
    cli.add_argument("--cuda-graph-max-bs", type=int, default=None)
    config = cli.parse_args(manifest["server_args"])
    kwargs = dict(
        model_path=model_dir,
        device="cpu",
        tp_size=8,
        ep_size=8,
        mem_fraction_static=0.85 if config.mem_fraction_static is None else config.mem_fraction_static,
        page_size=config.page_size,
        mamba_ssm_dtype="bfloat16",
        kv_cache_dtype="fp8_e4m3",
        scheduler_recv_interval=config.scheduler_recv_interval,
    )
    for field in (
        "max_running_requests",
        "max_total_tokens",
        "max_mamba_cache_size",
        "mamba_full_memory_ratio",
        "cuda_graph_max_bs",
    ):
        value = getattr(config, field)
        if value is not None:
            kwargs[field] = value
    with override_platform(is_cuda=True):
        args = ServerArgs(**kwargs)
        publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
        model_config, kvc = cache_configurator(args, 60)
        yield model_config, kvc


def query_pool(kvc, preload_free_bytes, observed_free_gib):
    from sglang.srt.runtime_context import get_parallel, get_schedule
    from sglang.srt.mem_cache import kv_cache_configurator
    if len(observed_free_gib) != 8 or min(observed_free_gib) <= 0:
        raise ValueError("Expected positive native pool-entry readings for eight ranks")
    def observed(device, gpu_id, distributed=False, **kwargs):
        return min(observed_free_gib) if distributed else observed_free_gib[gpu_id]
    with get_parallel().override(world_group=SimpleNamespace(cpu_group=None)), patch.object(
            kv_cache_configurator, "get_available_gpu_memory", observed):
        pool = kvc._resolve_memory_pool_config(min(preload_free_bytes) / 2**30)
    mamba_slots = get_schedule().max_mamba_cache_size
    pc_factory = getattr(kv_cache_configurator, "create_memory_pool_configurator", None)
    if pc_factory is None:
        from sglang.srt.model_executor.pool_configurator import create_memory_pool_configurator as pc_factory
    pc = pc_factory(kvc)
    mamba_per_req = int(kvc.mambaish_config.mamba2_cache_params.mamba_cache_per_req)
    pool_bytes = int(pool.max_total_num_tokens) * int(pc._cell_size) + int(mamba_slots) * mamba_per_req
    return dict(max_tokens=pool.max_total_num_tokens, max_requests=pool.max_running_requests,
                mamba_slots=mamba_slots, pool_bytes=pool_bytes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("switches", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--memory", type=Path)
    args = parser.parse_args()
    switches = json.loads(args.switches.read_text())
    with configured_pool("/model", switches) as (config, kvc):
        if args.memory:
            query = json.loads(args.memory.read_text())
            result = query_pool(kvc, query["preload"], [n / 2**30 for n in query["available"]])
        else:
            result = list(resident_storage_sizes(build_qwen_moe(config.hf_config, 8)))
    args.output.write_text(json.dumps(result))
