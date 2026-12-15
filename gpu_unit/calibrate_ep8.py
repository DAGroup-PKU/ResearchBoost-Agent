"""Time the original 397B fused EP8 kernel on synthetic or checkpoint-routed BS8 tokens."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from low_batch_cost import LowBatchCost, features
from sglang_ep8 import assign


def synthetic(seed, batches):
    generator = torch.Generator().manual_seed(seed)
    for i in range(batches):
        population = (10, 16, 24, 40, 64, 96, 192, 384, 512)[i % 9]
        start = int(torch.randint(512, (), generator=generator))
        experts = (torch.arange(population) + start) % 512
        if i % 2:
            experts = torch.randperm(512, generator=generator)[:population]
        yield torch.stack([experts[torch.randperm(population, generator=generator)[:10]] for _ in range(8)])


@torch.inference_mode()
def measure(source, batches, backups, *, assignment=assign, skip_cast=True):
    spec = importlib.util.spec_from_file_location("archived_ep8_cost", source / "hopper_bf16_moe_smallm.py")
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    compile_original = kernel.load_jit

    def compile_local(name, *args, cuda_files, **kwargs):
        paths = [source / Path(f).name for f in cuda_files]
        digest = sha256(b"".join(path.read_bytes() for path in paths)).hexdigest()[:16]
        return compile_original(f"{name}_{digest}", *args, cuda_files=list(map(str, paths)), **kwargs)

    kernel.load_jit = compile_local
    options = dict(dtype=torch.bfloat16, device="cuda")
    torch.manual_seed(527)
    hidden = torch.randn(8, 4096, **options)
    hidden[:, :8] = torch.eye(8, **options)
    router = torch.zeros(512, 4096, **options)
    weights = [torch.randn(64 + backups, *shape, **options) for shape in ((2048, 4096), (4096, 1024))]
    main_up, main_down = (w[:64] for w in weights)
    copy_up, copy_down = (w[64:] if backups else None for w in weights)
    shared = [torch.zeros(shape, **options) for shape in ((256, 4096), (4096, 128), (4096,))]
    flush = torch.empty(96 << 20, device="cuda", dtype=torch.uint8)
    scores = torch.arange(10, 0, -1, **options).expand(8, -1)
    columns = torch.arange(8, device="cuda")[:, None]
    labels = [list(range(r*64, (r+1)*64)) + [64*((r-1-j%7)%8)+j for j in range(backups)] for r in range(8)]
    work = [assignment(ids.tolist(), labels) for ids in batches]
    samples = []
    for rank in range(8):
        def launch():
            return kernel.hopper_bf16_full_moe_ep8(hidden, router, main_up, main_down, *shared,
                                                    rank*64, (rank+1)*64, skip_cast=skip_cast,
                                                    w13_backup=copy_up, w2_backup=copy_down)
        router.zero_()
        router[batches[0].cuda(), columns] = scores
        launch()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        meta = kernel._get_ep8_workspace(hidden.device)[0]
        for index, ids in enumerate(batches):
            router.zero_()
            router[ids.cuda(), columns] = scores
            graph.replay()
            words = meta[:132].cpu()
            active = int(words[0])
            counts = dict(zip(words[4:4+active].tolist(), words[68:68+active].tolist()))
            if counts != work[index][rank]:
                raise ValueError("CPU and CUDA disagree on dispatched tokens")
            times = []
            for _ in range(5):
                start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                flush.fill_(1)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) * 1000)
            ranges = {slot: (0, 4, n) for slot, n in counts.items()}
            samples.append((ranges, median(times)))
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save-fit", type=Path)
    mode.add_argument("--fit", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--bf16-output", action="store_true", help="Measure the original BF16 residual path, not FP32 handoff")
    parser.add_argument("--backups", default="0,21", help="Comma-separated backup slot counts to calibrate")
    args = parser.parse_args()
    if args.fit and json.loads(args.fit.read_text()).get('skip_cast', True) != (not args.bf16_output):
        parser.error('Output variant does not match fit')
    if args.trace and args.save_fit:
        parser.error("Calibration requires synthetic inputs")
    if args.trace:
        ids = torch.load(args.trace, weights_only=True)["selected"]
        if ids.ndim != 4 or ids.shape[1:] != (60, 8, 10):
            raise ValueError("Expected 397B BS8 learned routing")
        batches = list(ids.flatten(0, 1))
    else:
        batches = list(synthetic(args.seed, 96))
    if args.save_fit:
        # Cover highly concentrated routes at both extremes of expert reuse.
        lanes = torch.arange(80).reshape(8, 10)
        for home in range(8):
            for span in (10, 21, 32, 43, 56, 64):
                batches.append(home*64 + lanes % span)
                if span <= 43:
                    batches.append(home*64 + 21 + lanes % span)
    table = {} if args.save_fit else json.loads(args.fit.read_text())["entries"]
    backup_list = [int(x) for x in args.backups.split(",") if x.strip()]
    for backups in backup_list:
        samples = measure(args.source, batches, backups, skip_cast=not args.bf16_output)
        if args.save_fit:
            fit = LowBatchCost([dict(features=features(ranges), us=us) for ranges, us in samples])
            table[str(backups)] = dict(coefficients=fit.coefficients.tolist(), minimum=fit.minimum.tolist(),
                                       maximum=fit.maximum.tolist(), samples=len(samples))
        else:
            fit = LowBatchCost.from_record(table[str(backups)])
            errors = [abs(estimated / us - 1) for ranges, us in samples
                      if (estimated := fit.estimate(ranges)) is not None]
            print(json.dumps(dict(backups=backups, covered=len(errors), samples=len(samples),
                                  median_relative_error=median(errors) if errors else None,
                                  p95_relative_error=float(torch.tensor(errors).quantile(.95)) if errors else None)), flush=True)
    if args.save_fit:
        args.save_fit.write_text(json.dumps(dict(device=torch.cuda.get_device_name(), rows=8, entries=table,
                                                  skip_cast=not args.bf16_output,
                                                  wrapper_sha256=sha256((args.source/'hopper_bf16_moe_smallm.py').read_bytes()).hexdigest(),
                                                  header_sha256=sha256((args.source/'hopper_bf16_moe_ep8_h4096.cuh').read_bytes()).hexdigest()), indent=2)+'\n')
