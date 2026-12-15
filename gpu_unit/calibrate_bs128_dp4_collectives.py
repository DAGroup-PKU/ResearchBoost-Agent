"""4-GPU H200 inside-graph collective calibration for BS128 DP=4, combined with 16-GPU xnode timings.

Measures real 4-GPU intra-node NVLink collectives under CUDA graph capture using
the exact inside_graph protocol from decode_collective_graph.py:
  - all_gather     (nbytes=262144,   bfloat16, launches=1 and 16)
  - reduce_scatter (nbytes=262144,   bfloat16, launches=1 and 16)
  - all_reduce     (nbytes=262144,   bfloat16, launches=1 and 16)
  - all_gather     (nbytes=15892480, bfloat16, launches=1 and 16)

Then builds the 16-rank collective-inside-dp4.json by mapping the 4-GPU intra-node
measurements onto the four identical NVLink quads ([0..3], [4..7], [8..11], [12..15])
and merging the already-measured 16-GPU cross-node [0..15] entries from
collective-inside-dp2.json (1048576 B all_gather/reduce_scatter) and
collective-inside-dp1.json (1048576 B all_reduce).
"""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys

import torch
import torch.distributed as dist
from sglang.srt.distributed import parallel_state as ps
from sglang.srt.runtime_context import SpawnRanks, publish
from sglang.srt.server_args import ServerArgs

ROOT = Path(__file__).resolve().parents[1]
for sub in ("gpu_unit", "pkg"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from decode_collective_graph import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("--dp2-collectives", type=Path, required=True)
    parser.add_argument("--dp1-collectives", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 4 or int(os.environ["LOCAL_WORLD_SIZE"]) != 4:
        raise ValueError("Expected 4 ranks on a single H200 node")
    torch.cuda.set_device(local)

    server = ServerArgs(
        model_path=args.model_dir, device="cuda", tp_size=4, ep_size=4,
        dp_size=1, nnodes=1, node_rank=0, page_size=64,
    )
    publish(server, role="scheduler", ranks=SpawnRanks(world_rank=rank, gpu_id=local))
    ps.init_distributed_environment(world, rank, local_rank=local)
    ps.initialize_model_parallel()
    try:
        group = ps.get_tp_group()
        if group.world_size != 4 or group.ranks != [0, 1, 2, 3]:
            raise ValueError(f"Unexpected 4-GPU group: {group.ranks}")

        specs = [
            ("all_gather", 262144, "bfloat16"),
            ("all_gather", 15892480, "bfloat16"),
            ("reduce_scatter", 262144, "bfloat16"),
            ("all_reduce", 262144, "bfloat16"),
        ]
        samples = []
        for op, nbytes, dtype_name in specs:
            for count in (1, 16):
                times = measure(op, nbytes, getattr(torch, dtype_name), group, count, inside_graph=True)
                samples.append(dict(
                    op=op, members=[0, 1, 2, 3], nbytes=nbytes, dtype=dtype_name,
                    launches=count, rank=rank, median_us=median(times), samples_us=times,
                ))

        records = [None] * 4 if rank == 0 else None
        dist.gather_object(samples, records, dst=0)
        if rank == 0:
            device_name = torch.cuda.get_device_name()
            torch_ver = str(torch.__version__)
            nccl_ver = list(torch.cuda.nccl.version())

            dp2 = json.loads(args.dp2_collectives.read_bytes())
            dp1 = json.loads(args.dp1_collectives.read_bytes())
            for name, ref in (("dp2", dp2), ("dp1", dp1)):
                if (ref.get("device") != device_name
                        or ref.get("torch") != torch_ver
                        or list(ref.get("nccl", ())) != nccl_ver
                        or ref.get("inside_graph") is not True):
                    raise ValueError(f"Runtime mismatch with {name} collectives: {ref.get('device')}/{ref.get('torch')}/{ref.get('nccl')}")

            ranks_out = [[] for _ in range(16)]
            for r in range(16):
                quad = r // 4
                lane = r % 4
                members = list(range(quad * 4, quad * 4 + 4))
                for row in records[lane]:
                    ranks_out[r].append(dict(row, members=members, rank=r))
                # Merge 16-GPU cross-node [0..15] all_gather & reduce_scatter (1048576 B) from dp2
                for row in dp2["ranks"][r]:
                    if len(row["members"]) == 16 and row["nbytes"] == 1048576 and row["dtype"] == "bfloat16":
                        ranks_out[r].append(dict(row))
                # Merge 16-GPU cross-node [0..15] all_reduce (1048576 B) from dp1
                for row in dp1["ranks"][r]:
                    if (len(row["members"]) == 16 and row["op"] == "all_reduce"
                            and row["nbytes"] == 1048576 and row["dtype"] == "bfloat16"):
                        ranks_out[r].append(dict(row))

            combined = dict(
                dp=4,
                inside_graph=True,
                device=device_name,
                torch=torch_ver,
                nccl=nccl_ver,
                ranks=ranks_out,
            )
            # Validate immediately against native_network_lookup for launches=1 and 16.
            from decode_timeline import native_network_lookup
            for launches in (1, 16):
                fn = native_network_lookup(combined, launches=launches)
                for op, members, nbytes in [
                    ("all_gather", (0, 1, 2, 3), 262144),
                    ("reduce_scatter", (0, 1, 2, 3), 262144),
                    ("all_reduce", (0, 1, 2, 3), 262144),
                    ("all_gather", (0, 1, 2, 3), 15892480),
                    ("all_gather", tuple(range(16)), 1048576),
                    ("reduce_scatter", tuple(range(16)), 1048576),
                    ("all_reduce", tuple(range(16)), 1048576),
                ]:
                    val = fn(op, members, (nbytes, "bfloat16"))
                    print(f"  launches={launches:2d} {op:15s} world={len(members):2d} bytes={nbytes:8d} -> {val:.3f} us", flush=True)

            args.out.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(combined))
            tmp.replace(args.out)
            print("DP4_COLLECTIVES_CALIBRATION_DONE", args.out, flush=True)
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


if __name__ == "__main__":
    main()
