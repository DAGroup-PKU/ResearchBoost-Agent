from emu import dist

LAYERS, ROW = 12, 4096 * 2   # bytes per row


def decode_step(model, x):
    """runs on each of the 16 GPUs (0-7 on node 0, 8-15 on node 1). x = all rows of the batch, the same on every GPU."""
    for l in range(LAYERS):
        y = model.attention(l, x)
        dist.all_reduce(y, nbytes=len(y) * ROW)
        x = x + y
        y = model.moe(l, x)
        dist.all_reduce(y, nbytes=len(y) * ROW)
        x = x + y
    return x
