"""Replay submitted allocation events against private GPU memory calibrations."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mem"))
from memgraph import CachingAllocator

GIB = float(1 << 30)
# Real 8xH200 measured post-pool non-PyTorch + CUDA graph capture headroom (8.0 GiB):
# covers pre-capture non-PyTorch allocations (~2.4 GiB) plus SGLang's 58-shape
# breakable prefill CUDA graphs (num_tokens=4..8192) and decode CUDA graphs (~7.5 GB,
# measured in j394/j395 where 4.30-4.32 GB remaining hit cuGraphInstantiateWithFlags OOM).
POST_POOL_NON_PYTORCH_BYTES = 8 * (1 << 30)


class AllocatorOOM(MemoryError):
    """Calibrated BS8 virtual allocator OOM with structured stage/rank/size diagnostics."""

    def __init__(self, message, *, stage, rank, requested_bytes, free_bytes):
        super().__init__(message)
        self.stage = stage
        self.rank = rank
        self.requested_bytes = int(requested_bytes)
        self.free_bytes = int(max(0, free_bytes))


def _malloc(alloc, size, *, stage, rank):
    try:
        return alloc.malloc(size)
    except MemoryError as exc:
        free_bytes = max(0, alloc.capacity - alloc.reserved - alloc.overhead)
        raise AllocatorOOM(
            str(exc), stage=stage, rank=rank, requested_bytes=size, free_bytes=free_bytes
        ) from exc


def replay_allocations(storages, records, preload_free_bytes, peer_calibration):
    allocators = []
    late = []
    for rank, (row, capacity) in enumerate(zip(records, preload_free_bytes, strict=True)):
        seen_peers = set()
        if peer_calibration is not None and "peer_trace_version" not in row:
            raise ValueError("Peer memory replay needs a trace with native P2P signatures")
        alloc = CachingAllocator(capacity=capacity)
        for size in storages:
            _malloc(alloc, size, stage="pre_pool", rank=rank)
        before, after = row["pre_pool_backups"], row["final_backups"]
        if not before.items() <= after.items():
            raise ValueError("Unsupported replacement of a pre-pool backup")
        for size in row["pre_pool_workspace"]:
            _malloc(alloc, size, stage="pre_pool", rank=rank)
        live = {}
        for op, *args in row["pre_pool_events"]:
            if op == "malloc":
                token, size = args
                live[token] = (_malloc(alloc, size, stage="pre_pool", rank=rank), size)
            elif op == "free":
                block, _ = live.pop(args[0])
                alloc.release(block)
            elif op == "p2p_batch":
                if peer_calibration is not None:
                    send, recv = args[0]
                    if (send[0], recv[0]) != ("isend", "irecv") or send[2] != recv[2]:
                        raise ValueError("Uncalibrated P2P batch")
                    key = (recv[1], send[1])
                    if key not in seen_peers:
                        if send[2] != peer_calibration["buffer_mib"] * 2**20:
                            raise ValueError("Uncalibrated first-use payload")
                        samples = [v for v in peer_calibration["ranks"][rank] if v["cycle"] == 0]
                        sample = samples[len(seen_peers)]
                        if (sample["src"], sample["dst"]) != key:
                            raise ValueError("Uncalibrated peer initialization order")
                        seen_peers.add(key)
                        prev_free = max(0, alloc.capacity - alloc.reserved - alloc.overhead)
                        alloc.overhead += sample["delta_bytes"]
                        if alloc.reserved + alloc.overhead > alloc.capacity:
                            raise AllocatorOOM(
                                "Peer setup exceeds available device memory",
                                stage="pre_pool",
                                rank=rank,
                                requested_bytes=sample["delta_bytes"],
                                free_bytes=prev_free,
                            )
            elif op == "empty_cache":
                alloc.empty_cache()
            else:
                raise ValueError(f"Unknown loader allocator event {op}")
        if sorted(size for _, size in live.values()) != sorted(before.values()):
            raise ValueError("Loader lifetime trace differs from resident backup storages")
        late.append(sum(after.values()) - sum(before.values()))
        alloc._post_pool_state = (live, row.get("post_pool_events") or [], after)
        allocators.append(alloc)
    return allocators, late


def _gib(nbytes):
    return round(nbytes / GIB, 3)


def run_allocator(sizes, records, free, peers, *, pool_bytes_override=None, pre_pool_only=False):
    """Run full pre-pool + post-pool BS8 memory replay and return (ok, payload)."""
    if len(free) != 8 or not sizes or any(type(n) is not int or n <= 0 for n in [*sizes, *free]):
        raise ValueError("Invalid capacity or model storage geometry")
    if pool_bytes_override is not None and (type(pool_bytes_override) is not int or pool_bytes_override < 0):
        raise ValueError("Invalid pool_bytes_override")
    pre_pool_backup_bytes = [sum(row["pre_pool_backups"].values()) for row in records]
    final_backup_bytes = [sum(row["final_backups"].values()) for row in records]
    post_pool_backup_bytes = [a - b for a, b in zip(final_backup_bytes, pre_pool_backup_bytes)]
    base_summary = {
        "backup_gib": _gib(max(final_backup_bytes)),
        "pre_pool_backup_gib": _gib(max(pre_pool_backup_bytes)),
        "post_pool_backup_gib": _gib(max(post_pool_backup_bytes)),
    }
    try:
        allocators, _ = replay_allocations(sizes, records, free, peers)
    except AllocatorOOM as exc:
        return False, {
            "oom": True,
            "summary": {
                "pre_pool_free_gib": None,
                "kv_pool_gib": None,
                "post_pool_free_gib": None,
                **base_summary,
                "oom_stage": exc.stage,
                "oom_rank": exc.rank,
                "oom_requested_gib": _gib(exc.requested_bytes),
                "oom_free_gib": _gib(exc.free_bytes),
            },
        }
    available = []
    kv_pool_bytes = []
    for allocator in allocators:
        allocator.empty_cache()
        avail = allocator.capacity - allocator.reserved - allocator.overhead
        available.append(avail)
        # SGLang sizes the KV/Mamba pool to leave (1 - mem_fraction_static) = 15% of capacity
        # for CUDA graphs, activations, and any post-pool allocations before capture.
        default_pool_bytes = max(0, avail - int(0.15 * allocator.capacity))
        if pool_bytes_override is None:
            kv_pool_bytes.append(default_pool_bytes)
        else:
            kv_pool_bytes.append(int(pool_bytes_override))
    if pre_pool_only:
        summary = {
            "pre_pool_free_gib": _gib(min(available)),
            "kv_pool_gib": None,
            "post_pool_free_gib": None,
            **base_summary,
            "oom_stage": None,
            "oom_rank": None,
            "oom_requested_gib": None,
            "oom_free_gib": None,
        }
        return True, dict(preload=free, available=available, summary=summary)
    post_pool_free = []
    for rank, allocator in enumerate(allocators):
        live, post_events, after = allocator._post_pool_state
        pool_bytes = kv_pool_bytes[rank]
        try:
            if post_events:
                allocator.reset_peak()
                if pool_bytes > 0:
                    _malloc(allocator, pool_bytes, stage="post_pool", rank=rank)
                for op, *ev_args in post_events:
                    if op == "malloc":
                        token, size = ev_args
                        live[token] = (_malloc(allocator, size, stage="post_pool", rank=rank), size)
                    elif op == "free":
                        block, _ = live.pop(ev_args[0])
                        allocator.release(block)
                    elif op == "empty_cache":
                        allocator.empty_cache()
                    else:
                        raise ValueError(f"Unknown post-pool allocator event {op}")
                headroom = allocator.capacity - allocator.peak_reserved - allocator.overhead
            else:
                headroom = available[rank] - pool_bytes
            if headroom < POST_POOL_NON_PYTORCH_BYTES:
                raise AllocatorOOM(
                    "Post-pool allocations leave insufficient CUDA graph and non-PyTorch headroom",
                    stage="post_pool",
                    rank=rank,
                    requested_bytes=POST_POOL_NON_PYTORCH_BYTES,
                    free_bytes=max(0, headroom),
                )
        except AllocatorOOM as exc:
            return False, {
                "oom": True,
                "summary": {
                    "pre_pool_free_gib": _gib(min(available)),
                    "kv_pool_gib": _gib(min(kv_pool_bytes)),
                    "post_pool_free_gib": None,
                    **base_summary,
                    "oom_stage": exc.stage,
                    "oom_rank": exc.rank,
                    "oom_requested_gib": _gib(exc.requested_bytes),
                    "oom_free_gib": _gib(exc.free_bytes),
                },
            }
        if post_events and sorted(size for _, size in live.values()) != sorted(after.values()):
            raise ValueError("Post-pool lifetime trace differs from final backup storages")
        post_pool_free.append(max(0, headroom))
    summary = {
        "pre_pool_free_gib": _gib(min(available)),
        "kv_pool_gib": _gib(min(kv_pool_bytes)),
        "post_pool_free_gib": _gib(min(post_pool_free)),
        **base_summary,
        "oom_stage": None,
        "oom_rank": None,
        "oom_requested_gib": None,
        "oom_free_gib": None,
    }
    return True, dict(preload=free, available=available, summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("storages", "records", "capacity", "peers", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pool-bytes", type=int, default=None)
    parser.add_argument("--pre-pool-only", action="store_true")
    args = parser.parse_args()
    def load(path):
        return json.loads(path.read_text())
    ok, payload = run_allocator(
        load(args.storages),
        load(args.records),
        load(args.capacity),
        load(args.peers),
        pool_bytes_override=args.pool_bytes,
        pre_pool_only=args.pre_pool_only,
    )
    args.output.write_text(json.dumps(payload, allow_nan=False))
    if not ok:
        # Only the calibrated virtual allocator may report a workload OOM.
        sys.exit(42)
