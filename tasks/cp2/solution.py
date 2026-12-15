import emu


def layer(L, lens):
    """runs on every GPU. lens = document lengths in the packed row. Return this GPU's output shard; together they must cover every token once"""
    R, me, S = emu.world_size(), emu.rank(), sum(lens)
    c = S // (2 * R)
    mine = [(me * c, (me + 1) * c), ((2 * R - 1 - me) * c, (2 * R - me) * c)]   # standard zigzag over the whole row
    shard = L.load(mine)
    shard = L.attention(shard)
    return L.mlp(shard)
