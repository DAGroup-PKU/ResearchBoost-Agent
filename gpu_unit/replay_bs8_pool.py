"""Resolve EP8 KV capacity from meta-model storages and actual pre-pool backup allocations."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "pkg"), str(root / "mem")]
from sglang_kv_worker import resolve_pre_capture_pool
from sglang_model_memory import build_qwen_moe, resident_storage_sizes


def replay(model_dir, manifest, records, preload_free_bytes, *, observed_free_gib=None, peer_calibration=None):
    from bs8_pool_query import configured_pool, query_pool
    if (observed_free_gib is None and len(records) != 8) or len(preload_free_bytes) != 8:
        raise ValueError("Expected eight EP8 ranks")
    with configured_pool(model_dir, manifest) as (model_config, kvc):
        from sglang.srt.runtime_context import get_parallel, get_schedule
        if observed_free_gib is not None:
            return query_pool(kvc, preload_free_bytes, observed_free_gib)
        model = build_qwen_moe(model_config.hf_config, 8)
        from bs8_allocator import replay_allocations
        allocators, late = replay_allocations(list(resident_storage_sizes(model)), records,
                                              preload_free_bytes, peer_calibration)
        with get_parallel().override(world_group=SimpleNamespace(cpu_group=None)):
            pool = resolve_pre_capture_pool(kvc, allocators, preload_free_bytes)
        return dict(max_tokens=pool.max_total_num_tokens, max_requests=pool.max_running_requests,
                    mamba_slots=get_schedule().max_mamba_cache_size, late_backup_bytes=late,
                    pre_pool_allocated_bytes=[a.allocated for a in allocators],
                    pre_pool_reserved_bytes=[a.reserved for a in allocators],
                    peer_memory_bytes=[a.overhead for a in allocators],
                    pre_pool_free_bytes=[a.capacity-a.reserved-a.overhead for a in allocators])


def pool_gap(local, preload_free, cpu_allocated, cpu_reserved, peer_memory):
    """Decompose the free-memory error, relative to the supplied pre-load capacity."""
    gap = dict(live_torch=local["allocated"] - cpu_allocated,
               awaiting_free=local["active"] - local["allocated"],
               cached_torch=(local["reserved"] - local["active"]) - (cpu_reserved - cpu_allocated),
               outside_torch_less_preload_occupancy=preload_free - local["free"] - local["reserved"] - peer_memory)
    if sum(gap.values()) != preload_free - cpu_reserved - peer_memory - local["free"]:
        raise ValueError("Pool memory accounting failed to conserve bytes")
    return gap


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("switches", type=Path)
    parser.add_argument("residency", type=Path)
    parser.add_argument("--peer-calibration", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fixture-free-gib", type=float)
    group.add_argument("--gpu-directory", type=Path)
    args = parser.parse_args()
    actual = []
    if args.gpu_directory:
        actual = [json.loads((args.gpu_directory / f"pool-rank{r}.json").read_text()) for r in range(8)]
        if [r["rank"] for r in actual] != list(range(8)):
            raise ValueError("Incorrect rank in native pool records")
        free = [round(r["preload_free_gib"] * 2**30) for r in actual]
    else:
        free = [round(args.fixture_free_gib * 2**30)] * 8
    result = replay(args.model, json.loads(args.switches.read_text()), json.loads(args.residency.read_text()), free,
                    peer_calibration=json.loads(args.peer_calibration.read_text()) if args.peer_calibration else None)
    if actual:
        observed = []
        gaps = []
        for i, rank in enumerate(actual):
            query, = [q for q in rank["queries"] if q["distributed"]]
            observed.append(query["free_gib"])
            if "local" in query:
                gaps.append(pool_gap(query["local"], free[i], result["pre_pool_allocated_bytes"][i],
                                     result["pre_pool_reserved_bytes"][i], result["peer_memory_bytes"][i]))
        if len(gaps) == 8:
            result["free_gap_bytes"] = gaps
        result["from_native_free"] = replay(args.model, json.loads(args.switches.read_text()), [], free,
                                             observed_free_gib=observed)
        result["native"] = [{k: r[k] for k in ("max_tokens","max_requests","mamba_slots")} for r in actual]
        result["kv_token_error"] = [result["max_tokens"] - r["max_tokens"] for r in actual]
    print(json.dumps(result))
