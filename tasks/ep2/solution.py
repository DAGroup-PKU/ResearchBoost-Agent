import emu
from emu import dist


def placement(R, E, budget, max_per_layer, hists):
    """extra[layer][r] = experts GPU r stores besides its own block r*E/R .. (r+1)*E/R. budget = copies that fit on one GPU, all layers together;
    hists[layer] = past use counts of the experts"""
    return [[[] for _ in range(R)] for _ in hists]


def moe_layer(experts, x, ids, w, stored):
    """runs on every GPU. ids[t] = the 10 experts token t uses, w = their weights, stored[r] = set of experts on GPU r"""
    R, E, me = emu.world_size(), 512, emu.rank()
    work = {int(e): [0, 1, 2, 3] for e in set(ids.ravel().tolist()) if e // (E // R) == me}   # home GPU computes all 4 quarters
    y = experts(x, ids, w, work)
    dist.all_reduce(y, nbytes=8 * 4096 * 4)
    return y
