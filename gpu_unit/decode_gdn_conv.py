"""Check the archived fused projection unpack and indexed Conv1D update, then time it."""
import statistics

import torch
import torch.nn.functional as F

from sglang_gdn_conv import conv_signature


def measure_conv(rows, kh, vh, packed, reverse_slots=False, pool_size=None):
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkvzba_causal_conv1d_update_contiguous, fused_qkvzba_split_reshape_cat_contiguous)
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

    dim = (2 * kh + vh) * 128
    rng = torch.Generator().manual_seed(397)
    def rand(*size):
        return torch.randn(*size, generator=rng, dtype=torch.bfloat16)

    weight = rand(dim, 4)
    state = rand(pool_size or rows+1, dim, 3)
    wg, sg = weight.cuda(), state.cuda()
    separate_state = sg.clone()
    def call(qkvz, ba, slots, state_pool):
        return fused_qkvzba_causal_conv1d_update_contiguous(qkvz, ba, state_pool, wg, None, slots,
                    qkv_dim=dim, v_dim=vh*128, num_v_heads=vh, head_v_dim=128, activation="silu")

    for step in range(3):
        slots = torch.arange(1, rows+1, dtype=torch.int32)
        if reverse_slots:
            slots = slots.flip(0)
        if step == 1:
            slots = slots.flip(0)
            slots[0] = -1
        x = rand(rows, dim + vh*128 + 2*vh)
        qkvz, ba = x.cuda().split((dim+vh*128, 2*vh), dim=1)
        if not packed:
            qkvz, ba = qkvz.contiguous(), ba.contiguous()
        slot_gpu = slots.cuda()
        out, z, b, a = call(qkvz, ba, slot_gpu, sg)
        mixed, split_z, split_b, split_a = fused_qkvzba_split_reshape_cat_contiguous(qkvz, ba, kh, vh, 128, 128)
        legacy = causal_conv1d_update(mixed, separate_state, wg, None, "silu", conv_state_indices=slot_gpu)
        # The legacy update leaves padding rows unwritten. The fused output for those
        # rows is checked against the input below, along with the complete state pool.
        active = slot_gpu >= 0
        torch.testing.assert_close(legacy[active], out[active], atol=.04, rtol=.02)
        for standalone, fused in ((split_z, z), (split_b, b), (split_a, a), (separate_state, sg)):
            torch.testing.assert_close(standalone, fused, atol=0, rtol=0)
        expected = x[:, :dim].clone()
        for row, slot in enumerate(slots.tolist()):
            if slot < 0:
                continue
            window = torch.cat((state[slot], x[row, :dim, None]), dim=-1)
            expected[row] = F.silu((window.float() * weight.float()).sum(-1))
            state[slot] = window[:, 1:]
        torch.testing.assert_close(out.cpu(), expected, atol=.04, rtol=.02)
        torch.testing.assert_close(sg.cpu(), state, atol=0, rtol=0)
        torch.testing.assert_close(z.cpu().flatten(1), x[:, dim:dim+vh*128], atol=0, rtol=0)
        torch.testing.assert_close(torch.cat((b,a), dim=1).cpu(), x[:, -2*vh:], atol=0, rtol=0)

    # Each decode layer owns an independent state pool.
    pools = [sg.clone() for _ in range(8)]
    def timing(op, signature, launch):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for pool in pools:
                launch(pool)
        samples = []
        for _ in range(11):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end)*1000/len(pools))
        return dict(op=op, signature=signature, median_us=statistics.median(samples), samples_us=samples)
    return [
        timing("gdn_fused_conv", conv_signature(qkvz, ba, sg, wg, slot_gpu, "silu", slots.tolist()),
               lambda pool: call(qkvz, ba, slot_gpu, pool)),
        timing("gdn_unpack", (rows, qkvz.shape[1], ba.shape[1], qkvz.stride(0), ba.stride(0), str(qkvz.dtype)),
               lambda _: fused_qkvzba_split_reshape_cat_contiguous(qkvz, ba, kh, vh, 128, 128)),
        timing("gdn_conv", (rows, *wg.shape, *sg.shape, *sg.stride(), str(mixed.dtype), *slots.tolist()),
               lambda pool: causal_conv1d_update(mixed, pool, wg, None, "silu", conv_state_indices=slot_gpu)),
    ]
