"""A move to another resident copy preserves logical IDs but must fail physical parity."""
import json
from pathlib import Path
import sys

import torch

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "pkg"), str(root / "gpu_unit")]
from ep8_native_policy import NativeEP8Policy
from merge_ep4_routes import verify_ep8
from sglang_route_trace import RouteCapture, decode_slots


def check(record, header):
    policy = NativeEP8Policy(header)
    placements = list(zip(*(row["layers"] for row in record), strict=True))
    ids = [list(range(10)) for _ in range(8)]
    snapshots = [torch.zeros((60, RouteCapture.words), dtype=torch.int32) for _ in range(8)]
    slots = [[len(layer)-64 for layer in row["layers"]] for row in record]
    for layer, residents in enumerate(placements):
        for rank, targets in enumerate(policy.assign(ids, residents)):
            meta = snapshots[rank][layer]
            meta[0] = len(targets)
            for i, (slot, count) in enumerate(targets.items()):
                expert = residents[rank][slot]
                meta[4+i], meta[68+i] = slot, count
                meta[132+i*8:140+i*8] = torch.arange(expert, 80, 10)
    expected = verify_ep8(snapshots, slots, record, policy)
    source = next(r for r in range(8) if snapshots[r][0, 0] > 0)
    src = snapshots[source][0]
    i = int(src[0])-1
    gid = placements[0][source][src[4+i]]
    dest, = [r for r in range(8) if r != source and gid in placements[0][r]]
    dst = snapshots[dest][0]
    j = int(dst[0])
    src[0] -= 1
    dst[0] += 1
    dst[4+j], dst[68+j] = placements[0][dest].index(gid), src[68+i]
    dst[132+j*8:140+j*8] = src[132+i*8:140+i*8]
    torch.testing.assert_close(decode_slots(snapshots, placements, 8, 10), expected)
    try:
        verify_ep8(snapshots, slots, record, policy)
    except ValueError as exc:
        assert "physical-slot assignment" in str(exc)
    else:
        raise AssertionError("Wrong resident copy accepted")


if __name__ == "__main__":
    check(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
    print("Correct EP8 physical assignments passed; moving an expert to its other resident copy failed")
