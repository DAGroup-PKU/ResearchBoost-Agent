"""Observe routed slots after a fused K12/K34 launch, before its workspace is reused."""
import torch


class RouteCapture:
    # Common prefix of MoeActiveMeta and MoeEp8ActiveMeta through slots[64][8].
    words = 4 + 64 + 64 + 64*8

    def __init__(self, layers, device):
        self.storage = torch.full((layers,self.words), -1, device=device,dtype=torch.int32)

    def record(self, layer, workspace):
        if workspace.dtype != torch.int32 or workspace.device != self.storage.device or workspace.ndim != 1:
            raise ValueError("Expected a fused MoE int32 workspace on the capture device")
        self.storage[layer].copy_(workspace[:self.words])

    def snapshot(self):
        # Can be called after graph replay. Copies are placed in the graph by record().
        return self.storage.to(device="cpu",copy=True)


def decode_slots(rank_snapshots, placements, rows, topk):
    """Reassemble logical IDs from physical experts and per-token slots across EP ranks."""
    if not 1 <= rows <= 8 or topk not in (8,10) or not rank_snapshots:
        raise ValueError("Expected a nonempty fused small-batch EP trace")
    layers = len(placements)
    if any(s.device.type != "cpu" or s.dtype != torch.int32 or s.shape != (layers,RouteCapture.words)
           for s in rank_snapshots):
        raise ValueError("Incomplete or incompatible rank snapshots")
    selected = torch.full((layers,rows*topk), -1, dtype=torch.int64)
    for i, residents in enumerate(placements):
        if len(residents) != len(rank_snapshots):
            raise ValueError("Missing placement for a rank")
        for labels,snap in zip(residents,rank_snapshots):
            meta = snap[i]
            active = int(meta[0])
            if not 0 <= active <= 64:
                raise ValueError("Unrecorded or invalid fused metadata")
            for j in range(active):
                slot,count = int(meta[4+j]),int(meta[68+j])
                if not 0 <= slot < len(labels) or not 1 <= count <= rows:
                    raise ValueError("Invalid physical expert slot or token count")
                expert = labels[slot]
                offsets = meta[132+j*8:132+j*8+count].tolist()
                if len(set(offsets)) != count:
                    raise ValueError("Duplicate routed slot within an expert")
                for offset in offsets:
                    if not 0 <= offset < rows*topk or selected[i,offset] not in (-1,expert):
                        raise ValueError("Conflicting assignment for token lane")
                    selected[i,offset] = expert
    selected = selected.view(layers,rows,topk)
    if (selected < 0).any() or (selected.sort(-1).values.diff(dim=-1) == 0).any():
        raise ValueError("Missing or repeated expert in captured top-k")
    return selected


class CapturedRoutes:
    def __init__(self, selected):
        if selected.device.type != "cpu" or selected.ndim != 3 or selected.dtype != torch.int64:
            raise ValueError("Expected CPU int64 [layer,token,lane] routes")
        self.selected = selected

    def ids(self, layer, rows, experts, topk):
        ids = self.selected[layer]
        if ids.shape != (rows,topk) or (ids<0).any() or (ids>=experts).any():
            raise ValueError("Captured route geometry differs from the requested launch")
        return ids.tolist()

    def __call__(self, *args):
        raise ValueError("Captured expert IDs cannot supply router logits to an unfused path")


def selected_ids(source, layer, rows, experts, topk):
    if isinstance(source,CapturedRoutes):
        return source.ids(layer,rows,experts,topk)
    scores = source(layer,rows,experts)
    if scores.shape != (rows,experts) or scores.device.type != "cpu":
        raise ValueError("Expected CPU logits matching the archived fused router")
    return scores.to(torch.bfloat16).argsort(descending=True,stable=True)[:,:topk].tolist()
