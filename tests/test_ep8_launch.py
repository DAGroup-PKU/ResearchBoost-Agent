"""Test archived cast, handoff and direct-push routing at the extension boundary."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from sglang_ep8_launch import dispatch
from sglang_nvls import multicast_state


def test_launch_variants():
    from sglang.kernels.ops.moe import hopper_bf16_moe_smallm
    def weight(*shape):
        return torch.empty(shape, device="meta", dtype=torch.bfloat16)
    args = (weight(8, 4096), weight(512, 4096), weight(64, 2048, 4096), weight(64, 4096, 1024),
            weight(256, 4096), weight(4096, 128), weight(4096), 0, 64)
    state = multicast_state(args[0], 0)
    for backup in (False, True):
        for skip, push, cap, suffix in ((False, False, None, ""), (True, False, None, "_no_cast"),
                                        (True, True, None, "_no_cast"), (True, True, state, "_nvls_push")):
            out, method = dispatch(hopper_bf16_moe_smallm, args,
                dict(w13_backup=weight(21, 2048, 4096) if backup else None,
                     w2_backup=weight(21, 4096, 1024) if backup else None,
                     skip_cast=skip, nvls_direct_push=push), cap)
            assert method == "run_ep8" + ("_bkp" if backup else "") + suffix
            assert out.dtype == (torch.float32 if suffix == "_no_cast" else torch.bfloat16)
            assert out.shape == args[0].shape
            if cap is not None:
                assert out.untyped_storage()._cdata == cap.sentinel_b_base.untyped_storage()._cdata


if __name__ == "__main__":
    test_launch_variants()
