"""Reconstruct the PP2 x EP8 critical path from rank-local CPU activity and native transport calibrations."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from megatron_grouped_mm import measured_grouped_gemms
from training_timeline import ddp_bucket_lookup, pp_pair_lookup, price_gradient_layout, replay_training_mesh, token_collective_lookup


def price(streams, grouped, wire, ddp, resident, primitives):
    if len(streams) != 16 or not all(streams):
        raise ValueError("Missing rank activity")
    token = token_collective_lookup(wire)
    converted = []
    for rank, stream in enumerate(streams):
        output = []
        for event in stream:
            if "compute_us" in event or "elapsed_us" in event:
                raise ValueError("Device times must come from private measurements")
            if "primitive" in event:
                op = event["primitive"]
                duration = primitives.duration(rank, op, event["operands"])
                if op.startswith("deepep_"):
                    event = dict(expert_exchange=op, elapsed_us=duration, members=event["members"])
                else:
                    event = dict(compute_us=duration)
            elif "grouped_gemm" in event:
                op, k, n, counts = event["grouped_gemm"]
                event = dict(compute_us=grouped[op, k, n, tuple(counts)])
            elif "gradient_scale" in event:
                event = dict(compute_us=price_gradient_layout(event["gradient_scale"], event["token_dtype"], resident))
            elif "token_collective" in event:
                event = dict(event, elapsed_us=token(event))
            output.append(event)
        converted.append(output)
    return replay_training_mesh(converted, pp_pair_lookup(wire, per_pair=True), None,
                                native_bucket_us=ddp_bucket_lookup(ddp), per_pair=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("activity", "grouped", "wire", "ddp", "resident", "profiles"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    grouped = measured_grouped_gemms()
    grouped.update(measured_grouped_gemms(args.grouped))
    def load(p):
        return json.loads(p.read_text())
    streams = [load(args.activity / f"activity-{rank}.json") for rank in range(16)]
    from sft_primitive_costs import PrimitiveCosts
    costs = PrimitiveCosts(Path(__file__).parent / "data", args.profiles)
    print(json.dumps(dict(covered_mesh_us=price(streams, grouped, load(args.wire), load(args.ddp), load(args.resident), costs))))
