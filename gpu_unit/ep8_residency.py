"""Observe physical W13 and W2 expert owners through the native model's two loading phases."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.multiprocessing import start_processes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from sglang_weight_loader import ExpertMatrices, LoaderAllocations, resident_bytes, weight_loader


def replay_rank(rank, archive, switches, store, output):
    dist.init_process_group("gloo", rank=rank, world_size=8, init_method="file://" + store)
    try:
        srt = archive / "srt"
        workspace_sizes = []
        allocations = LoaderAllocations()
        load, finish, _ = weight_loader(srt / "layers/quantization/unquant.py", dist.group.WORLD,
                                       switches, model_source=srt / "models/qwen3_5.py", workspace_sizes=workspace_sizes,
                                       allocations=allocations)
        layers = []
        owners = torch.arange(rank * 64, (rank + 1) * 64)
        for layer_id in range(60):
            experts = SimpleNamespace(layer_id=layer_id, w13_weight=ExpertMatrices((64, 2048, 4096), owners.clone(), allocations=allocations),
                                      w2_weight=ExpertMatrices((64, 4096, 1024), owners.clone(), allocations=allocations))
            load(experts)
            layers.append(SimpleNamespace(mlp=SimpleNamespace(experts=experts)))
        def backups():
            sizes = {}
            for index, layer in enumerate(layers):
                for name in ("_w13_ep8_backup", "_w2_ep8_backup"):
                    matrix = getattr(layer.mlp.experts, name, None)
                    if matrix is not None:
                        sizes[f"{index}.{name}"] = 2 * matrix.shape[0] * matrix.shape[1] * matrix.shape[2]
            return sizes
        pre_pool_events = allocations.events.copy()
        pre_pool_backups = backups()
        pre_pool_workspace = list(workspace_sizes)
        before = sum(resident_bytes(layer.mlp.experts) for layer in layers)
        finish(SimpleNamespace(hidden_size=4096, layers=layers))
        placement = []
        for layer in layers:
            expert = layer.mlp.experts
            ids = expert.w13_weight.labels.tolist()
            if ids != expert.w2_weight.labels.tolist():
                raise ValueError("Primary expert matrices have different owners")
            a, b = (getattr(expert, name, None) for name in ("_w13_ep8_backup", "_w2_ep8_backup"))
            if (a is None) != (b is None) or a is not None and a.labels.tolist() != b.labels.tolist():
                raise ValueError("Backup matrices have different owners")
            placement.append(ids + (a.labels.tolist() if a is not None else []))
        records = [None] * 8 if rank == 0 else None
        dist.gather_object(dict(layers=placement, pre_pool_bytes=before,
                                w13_interleaved=[l.mlp.experts.w13_swiglu_interleaved for l in layers],
                                peer_trace_version=1, pre_pool_events=pre_pool_events,
                                pre_pool_workspace=pre_pool_workspace, pre_pool_backups=pre_pool_backups, final_backups=backups(),
                                post_pool_bytes=sum(resident_bytes(l.mlp.experts) for l in layers)),
                           records, dst=0)
        if rank == 0:
            output.write_text(json.dumps(records))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path, help="Python sglang package directory")
    parser.add_argument("switches", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        start_processes(replay_rank, args=(args.archive, json.loads(args.switches.read_text())["environment"],
                                          str(Path(tmp) / "store"), args.output),
                        nprocs=8, start_method="fork")
