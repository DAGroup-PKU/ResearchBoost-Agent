"""Run the archived indexed and gather/scatter wrappers on identical CPU state trajectories."""
import os
from unittest.mock import patch

import torch

from gdn_reference import decode
from sglang_gdn_state import meta_flashinfer, observe_decode


def reference_leaf(q, k, v, a, b, A_log, dt_bias, state, initial_state=None, initial_state_indices=None, **kwargs):
    if state is None:
        state, indices = initial_state, initial_state_indices
    else:
        indices = torch.arange(len(state), dtype=torch.int32)
    def unpack(tensor):
        return tensor.transpose(0, 1)
    out = decode(unpack(q), unpack(k), unpack(v), a, b, A_log=A_log, dt_bias=dt_bias,
                 ssm_states=state, cache_indices=indices)
    return out.transpose(0, 1), state


def run():
    torch.set_num_threads(1)
    torch.manual_seed(397)
    def rand(*shape):
        return torch.randn(*shape).bfloat16()
    initial = rand(11, 8, 128, 128)
    states = [initial.clone() for _ in range(3)]
    gate_params = dict(A_log=rand(8).float(), dt_bias=rand(8))
    kernels = [meta_flashinfer(), meta_flashinfer()]
    for kernel in kernels:
        kernel._decode_fn = reference_leaf
    for slots in ((1, 3, 2, 5, 7, 9, 8, 6), (9, 1, 5, 3, 10, 6, 4, 2)):
        x = rand(8, 1536)
        q, k, v = [t.view(1, 8, -1, 128) for t in x.split((256, 256, 1024), dim=1)]
        inputs = dict(q=q, k=k, v=v, a=rand(8, 8), b=rand(8, 8), cache_indices=torch.tensor(slots, dtype=torch.int32),
                      query_start_loc=torch.arange(9, dtype=torch.int32), **gate_params)
        expected = decode(**inputs, ssm_states=states[2])
        for enabled, kernel, state in zip(("0", "1"), kernels, states):
            with patch.dict(os.environ, {"SGLANG_OPT_SM90_GDN_STATE_POOL": enabled}):
                out, signature = observe_decode(kernel, dict(inputs, ssm_states=state), slots, emulate=False)
            assert signature[0] == ("indexed" if enabled == "1" else "gather_scatter")
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            torch.testing.assert_close(state, states[2], rtol=0, atol=0)
    print("Both archived state paths match the CPU recurrence on two consecutive, reordered batches.")


if __name__ == "__main__":
    run()
