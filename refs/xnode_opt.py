"""Adaptive two-node schedule:
- Small batch (bs <= 256): keep TP16 serial (flat all_reduce beats DP2-Attn and TBO on 2x8 GPUs, matching real 397B SGLang).
- Larger batch: DP2-Attention (each node runs attention on half the batch with fast intra-node all_reduce), then all_gather for MoE."""
import emu
import numpy as np
from emu import dist

LAYERS, ROW = 12, 4096 * 2


def _tp16(model, x):
    for l in range(LAYERS):
        y = model.attention(l, x)
        dist.all_reduce(y, nbytes=len(y) * ROW)
        x = x + y
        y = model.moe(l, x)
        dist.all_reduce(y, nbytes=len(y) * ROW)
        x = x + y
    return x


def _dp2_attn(model, x):
    me = emu.rank(); nd = me // 8; node = list(range(nd * 8, nd * 8 + 8)); half = len(x) // 2
    mine = x[nd * half : (nd + 1) * half].copy()
    for l in range(LAYERS):
        y = model.attention_node(l, mine)
        dist.all_reduce(y, nbytes=half * ROW, group=node)
        mine = mine + y
        g = dist.all_gather(mine, nbytes=len(x) * ROW)
        full = np.concatenate([g[:half], g[8 * half : 9 * half]])
        y2 = model.moe(l, full)
        dist.all_reduce(y2, nbytes=len(x) * ROW)
        full = full + y2
        mine = full[nd * half : (nd + 1) * half].copy()
    return full


def decode_step(model, x):
    return _tp16(model, x) if len(x) <= 256 else _dp2_attn(model, x)
