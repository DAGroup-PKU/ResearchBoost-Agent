"""Collect BS8 device events in a CPU sandbox and price them in a separate trusted container."""
import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


class BS8MemoryError(MemoryError):
    """Calibrated BS8 OOM carrying structured allocator diagnostics."""

    def __init__(self, message, profile=None):
        super().__init__(message)
        self.profile = dict(profile) if profile else {}


def stage_adapter(destination, sources=None, *, exclude=()):
    """Copy the collector and its transitive in-repo imports, excluding timing data."""
    collector = ROOT / "gpu_unit/trace_bs8_forward.py"
    pending = list(sources) if sources is not None else [collector, ROOT / "gpu_unit/ep8_residency.py", ROOT / "gpu_unit/bs8_pool_query.py"]
    seen = set()
    while pending:
        source = pending.pop()
        if source in seen:
            continue
        seen.add(source)
        target = destination / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                module = ROOT / "pkg" / (name.split(".")[0] + ".py")
                if module.is_file() and module.stem not in exclude:
                    pending.append(module)


def copy_trace(path, target):
    # A candidate controls its output directory. Only a completed, ordinary file is admissible.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as src:
        st = os.fstat(src.fileno())
        if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= 64 << 20:
            raise ValueError("Invalid or oversized BS8 trace")
        with target.open("xb") as dst:
            shutil.copyfileobj(src, dst)


def validate_layout(records):
    if len(records) != 8 or any(len(record["layers"]) != 60 for record in records):
        raise ValueError("Incomplete expert layout")
    for layers in zip(*(record["layers"] for record in records)):
        for slots in layers:
            if len(slots) < 64 or any(type(x) is not int or not 0 <= x < 512 for x in slots):
                raise ValueError("Invalid physical expert slot")
        if len({expert for slots in layers for expert in slots[:64]}) != 512:
            raise ValueError("Primary slots must cover all logical experts")


def checked_device(device, costs):
    from hashlib import sha256
    # Earlier controls measured the FP32 handoff, not BF16 outputs.
    fit = json.loads((costs/'low_batch_ep8_cost_sm90.json').read_text())
    if fit.get('skip_cast') is not False or fit['rows'] != 8:
        raise RuntimeError('Missing matched BF16 device fit')
    for key, name in [('wrapper', 'hopper_bf16_moe_smallm.py'), ('header', 'hopper_bf16_moe_ep8_h4096.cuh')]:
        if sha256((device / name).read_bytes()).hexdigest() != fit.get(key + '_sha256'):
            raise RuntimeError('Device source differs from calibration')
    return device


def probe_uncovered(args):
    """Admit arbitrary framework changes without trusting their event files.

    This collector has no access to private inputs, the host output tree or
    pricing. Successful execution alone is not a correctness witness.
    """
    import uuid
    from bs8_workloads import local_image
    image = local_image(args.image)
    name = 'bs8-coverage-'+uuid.uuid4().hex
    with TemporaryDirectory() as folder:
        adapter = Path(folder)
        stage_adapter(adapter, [ROOT/'gpu_unit/bs8_probe.py'])
        adapter.chmod(0o755)
        command = ['docker', 'run', '--rm', '--name', name, '--pull=never', '--network=none',
                   '--read-only', '--user=65534:65534', '--cap-drop=ALL', '--security-opt=no-new-privileges',
                   '--cpus=2', '--memory=12g', '--pids-limit=128', '--tmpfs=/tmp:rw,nosuid,nodev,exec,size=1g',
                   '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'HOME=/tmp', '-e', 'HF_HUB_OFFLINE=1',
                   '-e', 'OMP_NUM_THREADS=1', '-e', 'PYTHONPATH=/tree/qwen35moe_bs8/sglang/python:/adapter/pkg',
                   '-e', 'LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/cuda/lib64:/opt/sglang/lib/python3.12/site-packages/torch/lib',
                   '-v', f'{args.tree.resolve()}:/tree:ro', '-v', f'{adapter}:/adapter:ro',
                   '-v', f'{args.model_config.resolve()}:/model/config.json:ro', '--entrypoint',
                   '/opt/sglang/bin/python3', image, '/adapter/gpu_unit/bs8_probe.py']
        try:
            proc = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, timeout=120)
        except subprocess.TimeoutExpired:
            subprocess.run(['docker','rm','-f',name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
            return
        if proc.returncode in (125, 126, 127):
            raise RuntimeError('Failed to start isolated coverage probe')


def replay(args):
    # The independent effect witness sees no workloads. Run the actual
    # submitted revision in the collection container, never a seed surrogate.
    seed = getattr(args, 'seed', None)
    records = None
    if seed is not None:
        from bs8_storage import placement
        from bs8_framework import Unsupported, rejection
        try:
            records = placement(seed, args.tree)
        except Unsupported as exc:
            if rejection(exc) == 'unsupported':
                probe_uncovered(args)
            raise
        validate_layout(records)
    runtime = args.tree
    image = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", args.image],
                                    universal_newlines=True).strip()
    if not image.startswith("sha256:") or len(image) != 71:
        raise ValueError("Expected a pinned local container image")
    def run(command, mounts, *, candidate):
        options = ["docker", "run", "--rm", "--pull=never", "--network=none", "--read-only",
                   "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534",
                   "--cpus=2", "--memory=12g", "--pids-limit=128", "--shm-size=1g",
                   "--tmpfs=/tmp:rw,nosuid,nodev,size=1g" + (",exec" if candidate else ",noexec"),
                   "-e", "NVIDIA_VISIBLE_DEVICES=void", "-e", "HOME=/tmp", "-e", "OMP_NUM_THREADS=1", "-e", "HF_HUB_OFFLINE=1"]
        for path, name, mode in mounts:
            options += ["-v", f"{path.resolve(strict=True)}:{name}:{mode}"]
        if candidate:
            options += ["-e", "PYTHONPATH=/tree/qwen35moe_bs8/sglang/python:/adapter/pkg",
                        "-e", "LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/cuda/lib64:/opt/sglang/lib/python3.12/site-packages/torch/lib"]
        pool_query = command[0] == '/adapter/gpu_unit/bs8_pool_query.py' and '--memory' in command
        try:
            proc = subprocess.run([*options, '--entrypoint', '/opt/sglang/bin/python3', image, *command],
                                  check=True, stderr=subprocess.PIPE if pool_query else None,
                                  text=pool_query)
            if pool_query and proc.stderr:
                sys.stderr.write(proc.stderr)
        except subprocess.CalledProcessError as exc:
            if pool_query and exc.stderr:
                sys.stderr.write(exc.stderr)
                if 'Not enough GPU memory' in exc.stderr or 'Not enough memory' in exc.stderr:
                    raise MemoryError('Calibrated BS8 KV/mamba pool capacity exceeded') from exc
            if command[0] == '/trusted/gpu_unit/bs8_allocator.py' and exc.returncode == 42:
                raise MemoryError('Calibrated BS8 storage capacity exceeded') from exc
            if command[0] == '/trusted/gpu_unit/price_bs8_forward.py' and exc.returncode == 44:
                from bs8_framework import Unsupported
                raise Unsupported('Unpriced device primitive') from exc
            if command[0] == '/trusted/gpu_unit/price_bs8_forward.py' and exc.returncode == 43:
                from bs8_framework import Incorrect
                raise Incorrect('Dispatch verification failed') from exc
            raise

    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        adapter, drop, result, inputs = [work / name for name in ("adapter", "events", "result", "inputs")]
        stage_adapter(adapter)
        for dest in (drop, result, inputs):
            dest.mkdir()
            dest.chmod(0o777)
        evidence, options = [], []
        if getattr(args, 'package', None):
            evidence = [(ROOT/'gpu_unit/bs8_prompts.py', '/bs8_prompts.py', 'ro'),
                        (args.package/'witness.json', '/witness', 'ro'),
                        (args.inputs/'responses.json', '/responses', 'ro')]
            options = ['--attest', '/responses', '/witness']
        run(['/prepare.py', '/raw', '/hashes', '/out', *options],
            [*evidence, (ROOT / 'gpu_unit/prepare_bs8_trace_inputs.py', '/prepare.py', 'ro'),
             (args.hashes, "/hashes", "ro"), (inputs, "/out", "rw"),
             *((args.inputs / f"router-step{i}-rank0.pt", f"/raw/router-step{i}-rank0.pt", "ro")
               for i in range(4))], candidate=False)
        layout_drop = work / "loader-output"
        layout_drop.mkdir()
        layout_drop.chmod(0o777)
        submission = [(runtime / "qwen35moe_bs8/sglang/python", "/tree/qwen35moe_bs8/sglang/python", "ro"),
                      (runtime / "switches.json", "/tree/switches.json", "ro")]
        layout = work / "layout.json"
        if records is None:
            run(["/adapter/gpu_unit/ep8_residency.py", "/tree/qwen35moe_bs8/sglang/python/sglang",
                 "/tree/switches.json", "/out/layout.json"],
                [(adapter, "/adapter", "ro"), *submission, (layout_drop, "/out", "rw")], candidate=True)
            copy_trace(layout_drop / "layout.json", layout)
            records = json.loads(layout.read_text())
        else:
            layout.write_text(json.dumps(records))
            layout.chmod(0o644)
        validate_layout(records)
        if args.residency:
            control = json.loads(args.residency.read_text())
            if [r["layers"] for r in records] != [r["layers"] for r in control]:
                raise ValueError("Submitted loader differs from control placement")
        pool_inputs = [(adapter, "/adapter", "ro"), *submission, (args.model_config, "/model/config.json", "ro")]
        pool_script = ["/adapter/gpu_unit/bs8_pool_query.py", "/tree/switches.json"]
        run([*pool_script, "/out/storages.json"], [*pool_inputs, (layout_drop, "/out", "rw")], candidate=True)
        storages = work / "storages.json"
        copy_trace(layout_drop / "storages.json", storages)
        if seed is not None:
            from bs8_switches import read as read_switches
            seed_env_raw = json.loads((seed / "switches.json").read_text())["environment"]
            _, orig_args = read_switches(seed / "switches.json", seed_env_raw)
            _, cand_args = read_switches(args.tree / "switches.json", seed_env_raw)
            pool_sizing_modified = (cand_args != orig_args)
        else:
            from bs8_storage import POOL_SIZING_FLAGS
            from bs8_switches import parse_args as parse_switch_args
            cand_args = parse_switch_args(json.loads((runtime / "switches.json").read_text())["server_args"])
            pool_sizing_modified = any(k in POOL_SIZING_FLAGS for k in cand_args)
        allocator_mounts = [
            (ROOT / "gpu_unit/bs8_allocator.py", "/trusted/gpu_unit/bs8_allocator.py", "ro"),
            (ROOT / "mem/memgraph.py", "/trusted/mem/memgraph.py", "ro"),
            (storages, "/sizes", "ro"), (layout, "/layout", "ro"), (args.preload_bytes, "/preload", "ro"),
            (args.peer_calibration, "/peers", "ro"), (result, "/out", "rw"),
        ]

        def run_alloc(out_name, extra_args=()):
            try:
                run(["/trusted/gpu_unit/bs8_allocator.py", "/sizes", "/layout", "/preload", "/peers",
                     f"/out/{out_name}", *extra_args], allocator_mounts, candidate=False)
            except MemoryError as exc:
                oom_profile = {}
                mem_path = result / out_name
                if mem_path.is_file():
                    mem_data_err = json.loads(mem_path.read_text())
                    if isinstance(mem_data_err.get("summary"), dict):
                        oom_profile = mem_data_err["summary"]
                raise BS8MemoryError(str(exc), oom_profile) from exc
            return json.loads((result / out_name).read_text())

        def query_pool_geometry(preload, available, base_summary):
            pool_memory = work / "pool_memory.json"
            pool_memory.write_text(json.dumps(dict(preload=preload, available=available)))
            pool_memory.chmod(0o644)
            try:
                run([*pool_script, "/out/pool.json", "--memory", "/memory"],
                    [*pool_inputs, (layout_drop, "/out", "rw"), (pool_memory, "/memory", "ro")], candidate=True)
            except MemoryError as exc:
                oom_profile = dict(base_summary)
                oom_profile["oom_stage"] = "pre_pool"
                oom_profile["post_pool_free_gib"] = None
                raise BS8MemoryError(str(exc), oom_profile) from exc
            pool = work / "pool.json"
            copy_trace(layout_drop / "pool.json", pool)
            geom = json.loads(pool.read_text())
            allowed_keys = (
                {"max_tokens", "max_requests", "mamba_slots"},
                {"max_tokens", "max_requests", "mamba_slots", "pool_bytes"},
            )
            if set(geom) not in allowed_keys or any(
                    type(n) is not int or n <= 0 for n in geom.values()):
                raise ValueError("Invalid cache pool dimensions")
            return geom

        if pool_sizing_modified:
            pre_mem_data = run_alloc("pre_memory.json", ("--pre-pool-only",))
            pre_summary = dict(pre_mem_data.get("summary") or {})
            geometry = query_pool_geometry(pre_mem_data["preload"], pre_mem_data["available"], pre_summary)
            if geometry["max_tokens"] < 65536 or geometry["max_requests"] < 8:
                oom_profile = dict(pre_summary)
                oom_profile["oom_stage"] = "pre_pool"
                oom_profile["post_pool_free_gib"] = None
                raise BS8MemoryError("Calibrated BS8 KV/mamba pool capacity below minimum runtime requirement",
                                     oom_profile)
            extra_alloc = ()
            if "pool_bytes" in geometry:
                extra_alloc = ("--pool-bytes", str(geometry["pool_bytes"]))
            mem_data = run_alloc("memory.json", extra_alloc)
            memory_summary = dict(mem_data.get("summary") or {})
        else:
            mem_data = run_alloc("memory.json")
            memory_summary = dict(mem_data.get("summary") or {})
            geometry = query_pool_geometry(mem_data["preload"], mem_data["available"], memory_summary)
        trace_command = ["/adapter/gpu_unit/trace_bs8_forward.py", "/model", "/tree/switches.json",
                         "/residency.json", "/inputs", "/out/raw.jsonl", "--mamba-cache-slots", str(geometry["mamba_slots"]),
                         "--sampler-request-capacity", str(geometry["max_requests"])]
        for flag in ("sampled_logprobs", "sampler_multicast"):
            if getattr(args, flag):
                trace_command.append("--" + flag.replace("_", "-"))
        if seed:
            # placement() already verified qwen3_5.py outside the top of
            # prepare_before_cuda_graph_capture and replayed load/prepare into
            # layout.json; mount the pinned seed module so meta-device graph
            # preparation runs the original NVLS tail without load-time attrs.
            from bs8_framework import MODEL
            submission.append((seed / MODEL, f'/tree/{MODEL}', 'ro'))
        if seed and 'ep8' in records[0]['backends']:
            device = getattr(args, 'device', None)
            if device is None:
                from bs8_framework import Unsupported
                raise Unsupported('Fixed device archive not configured (paths.device)')
            checked_device(device, args.costs)
            submission.append((device, '/device', 'ro'))
            trace_command.extend(['--device', '/device'])
        run(trace_command, [(adapter, "/adapter", "ro"), (drop, "/out", "rw"),
                            *submission, (args.model_config, "/model/config.json", "ro"), (layout, "/residency.json", "ro"),
                            *((inputs / f"router-step{i}-rank0.pt", f"/inputs/router-step{i}-rank0.pt", "ro")
                              for i in range(4))], candidate=True)
        safe = work / "events.jsonl"
        copy_trace(drop / "raw.jsonl", safe)
        mounts = [(safe, "/trace", "ro"), (args.hashes, "/hashes", "ro"), (ROOT / "pkg", "/trusted/pkg", "ro"),
                  (ROOT / "gpu_unit/price_bs8_forward.py", "/trusted/gpu_unit/price_bs8_forward.py", "ro"),
                  (inputs / "expected-routes.json", "/expected-routes", "ro"),
                  (inputs / "expected-ids.json", "/expected-ids", "ro"),
                  (layout, "/residency", "ro"), (args.costs, "/costs", "ro"), (args.network, "/network", "ro"), (result, "/out", "rw")]
        price_command = ["/trusted/gpu_unit/price_bs8_forward.py", "/trace", "/hashes", "/costs",
                         "/out/priced.json", "--native-network", "/network",
                         "--expected-routes", "/expected-routes", "--expected-ids", "/expected-ids", "--residency", "/residency"]
        if seed:
            mounts.append((inputs / 'expected-weights.json', '/weights', 'ro'))
            price_command.extend(['--expected-weights', '/weights'])
        if args.expert_grid:
            mounts.extend((path, name, "ro") for path, name in zip(args.expert_grid, ("/fit", "/held")))
            price_command.extend(["--expert-grid", "/fit", "/held"])
        if args.dispatch_report:
            price_command.extend(["--dispatch-report", "/out/dispatch.json"])
        try:
            run(price_command, mounts, candidate=False)
        finally:
            if args.dispatch_report and (result / "dispatch.json").is_file():
                copy_trace(result / "dispatch.json", args.dispatch_report)
        return dict(pool=geometry, memory=memory_summary, **json.loads((result / "priced.json").read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tree", "inputs", "model-config", "hashes", "costs", "network", "preload-bytes", "peer-calibration", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--residency", type=Path, help="Optional placement control for regression checks")
    parser.add_argument("--dispatch-report", type=Path, help="Save private routing checks independently of timing coverage")
    parser.add_argument("--expert-grid", nargs=2, type=Path)
    parser.add_argument("--image", required=True)
    parser.add_argument("--sampled-logprobs", action="store_true")
    parser.add_argument("--sampler-multicast", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(replay(args), allow_nan=False))
