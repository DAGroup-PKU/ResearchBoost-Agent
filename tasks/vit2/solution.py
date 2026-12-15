import emu
from emu import dist
from task import EMBED_BYTES, MAX_CALL, PIXEL_BYTES  # noqa: F401

CHUNK = 2500


def encode(vit, items, max_patches):
    """runs on every GPU. items = [(patches, pixels)] of this GPU's samples. Return their embeddings in the same order.
    dist.all_gather_object(obj) shares small metadata; dist.all_to_all(objs, nbytes) sends objs[d] (nbytes[d] bytes) to GPU d.
    Count PIXEL_BYTES per patch sent out and 2 * EMBED_BYTES per patch sent back (embedding, and its gradient in backward)."""
    out, call = [], []
    for it in items:   # own items only, in order, about 2,500 patches per call
        if call and sum(n for n, _ in call) + it[0] > CHUNK:
            out += vit(call); call = []
        call.append(it)
    return out + (vit(call) if call else [])
