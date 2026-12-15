"""Exercise the C++ evaluator with trusted controls before starting a model."""
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "eval"), str(root / "pkg")]
from blind_cpp import run_inputs, run_one
from blind_process import CandidateError
from ep8_native_policy import NativeEP8Policy
from sglang_ep8 import assign


if __name__ == "__main__":
    image, archived, changed = sys.argv[1:]
    owners = [list(range(64*r, 64*(r+1))) + [64*((r-1-j%7)%8)+j for j in range(21)] for r in range(8)]
    chosen = [[(row*7 + j) % 64 for j in range(10)] for row in range(8)]
    counts = assign(chosen, owners)
    outputs = []
    for header in (archived, changed):
        policy = NativeEP8Policy(header, run_isolated=partial(run_one, image), reference_header=archived)
        outputs.append(policy.assign(chosen, owners))
    assert outputs[0] == counts
    assert outputs[1] != counts and sum(outputs[1][0].values()) == 80
    source = Path(archived).read_text()
    with TemporaryDirectory() as tmp:
        candidate = Path(tmp) / "candidate.cuh"
        for revised, diagnostic in (
            (source.replace("is_bkp ? (64u + loc)", "is_bkp ? (63u + loc)"), "outside"),
            (Path(changed).read_text().replace("smem.broute.act_own[fi] = static_cast<uint8_t>(own);",
                            "smem.broute.act_own[fi] = 250;"), "different weights"),
        ):
            assert revised != source
            candidate.write_text(revised)
            try:
                policy = NativeEP8Policy(candidate, run_isolated=partial(run_one, image), reference_header=archived)
                policy.assign(chosen, owners)
            except ValueError as exc:
                assert diagnostic in str(exc), exc
            else:
                raise AssertionError("Unsupported or incorrect policy was scored")
    assert run_inputs(image, '#include <iostream>\nint main(){int n;std::cin>>n;std::cout<<n+1;}', ["3","5"]) == ["4","6"]
    try:
        run_inputs(image, "invalid C++ source", [""])
    except CandidateError:
        pass
    else:
        raise AssertionError("Invalid source accepted")
    print("Isolated archived and edited C++ policies passed.")
