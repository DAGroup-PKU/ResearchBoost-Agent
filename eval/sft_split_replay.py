"""Run an original SFT submission on a CPU mesh and evaluate its emitted operations privately."""
import argparse
import ast
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from bs8_split_replay import ROOT, copy_trace, stage_adapter
from sft_source import IncorrectWork, UnsupportedRevision, checked_settings, edit_footprint
from sft_work_check import extract_program, reconcile

sys.path.insert(0, str(ROOT / "gpu_unit"))
from prepare_sft_storage import prepare


def snapshot_file(source, target):
    try:
        copy_trace(source, target)
    except OSError as exc:
        if exc.errno not in (errno.ENOENT, errno.ELOOP, errno.EISDIR, errno.EACCES, errno.ENXIO):
            raise
        raise UnsupportedRevision(f'No readable regular trace for {target.name}') from exc


def _fallback_guarded_lines(source_path, bodies):
    """Lines inside executed functions (e.g., after an early return) or same-file helpers they call."""
    if not bodies or not source_path.is_file():
        return set()
    try:
        module = ast.parse(source_path.read_bytes())
    except SyntaxError:
        return set()

    # Map each function/method to its owner scope (class name or None for module-level),
    # and collect same-file class attribute types (e.g., `self.linear_attn = Qwen3_5GatedDeltaNet(...)`).
    funcs = []
    class_names = set()
    for node in ast.walk(module):
        if isinstance(node, ast.ClassDef):
            class_names.add(node.name)

    attr_types = {}
    def visit(node, owner=None):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, owner=child.name)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end = child.end_lineno or child.lineno
                funcs.append((owner, child.name, child.lineno, end, child))
                if owner is not None:
                    for sub in ast.walk(child):
                        target = value = None
                        if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                            target, value = sub.targets[0], sub.value
                        elif isinstance(sub, ast.AnnAssign):
                            target, value = sub.target, sub.value
                        if (isinstance(target, ast.Attribute)
                                and isinstance(target.value, ast.Name) and target.value.id == "self"
                                and isinstance(value, ast.Call)
                                and isinstance(value.func, ast.Name) and value.func.id in class_names):
                            attr_types[(owner, target.attr)] = value.func.id
                visit(child, owner=owner)
            else:
                visit(child, owner=owner)
    visit(module)

    by_key = {}
    for entry in funcs:
        by_key.setdefault((entry[0], entry[1]), []).append(entry)

    executed = [f for f in funcs if any(f[2] < n <= f[3] for n in bodies)]
    if not executed:
        return set()

    extra = set()
    seen_funcs = set()
    queue = list(executed)
    while queue:
        entry = queue.pop()
        ident = (entry[0], entry[1], entry[2], entry[3])
        if ident in seen_funcs:
            continue
        seen_funcs.add(ident)
        owner, _, start, end, node = entry
        extra.update(range(start + 1, end + 1))

        targets = set()
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            fn = sub.func
            if isinstance(fn, ast.Name):
                targets.add((None, fn.id))
            elif isinstance(fn, ast.Attribute) and owner is not None:
                if isinstance(fn.value, ast.Name) and fn.value.id in ("self", "cls"):
                    targets.add((owner, fn.attr))
                    if (owner, fn.attr) in attr_types:
                        targets.add((attr_types[(owner, fn.attr)], "forward"))
                elif (isinstance(fn.value, ast.Attribute)
                      and isinstance(fn.value.value, ast.Name)
                      and fn.value.value.id in ("self", "cls")
                      and (owner, fn.value.attr) in attr_types):
                    targets.add((attr_types[(owner, fn.value.attr)], fn.attr))
                elif (fn.attr == "forward"
                      and isinstance(fn.value, ast.Call)
                      and isinstance(fn.value.func, ast.Name)
                      and fn.value.func.id == "super"):
                    targets.add((owner, "hf_forward"))
        for key in targets:
            for target_entry in by_key.get(key, ()):
                t_ident = (target_entry[0], target_entry[1], target_entry[2], target_entry[3])
                if t_ident not in seen_funcs:
                    queue.append(target_entry)

    # Also treat a same-class compatibility wrapper (e.g. a refactored legacy method whose
    # body solely delegates to an already-executed method on the same class) as guarded.
    executed_keys = {(f[0], f[1]) for f in funcs if (f[0], f[1], f[2], f[3]) in seen_funcs}
    for owner, name, start, end, node in funcs:
        if owner is None or (owner, name, start, end) in seen_funcs:
            continue
        stmts = [
            s for s in node.body
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
        ]
        if len(stmts) != 1:
            continue
        stmt = stmts[0]
        call = stmt.value if isinstance(stmt, (ast.Expr, ast.Return)) else None
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.value.id in ("self", "cls")
                and (owner, call.func.attr) in executed_keys):
            extra.update(range(start + 1, end + 1))
    return extra


def check_execution(edits, reports, *, require_mesh=True, tree=None):
    """Evidence for this run only. Never fill a mesh miss with a numerical hit."""
    direct = guarded = functions = added_functions = 0
    for name, changes in edits.items():
        def collect(field):
            seen = set()
            for report in reports:
                lines = report[name][field]
                if not isinstance(lines, list) or not all(type(n) is int and n > 0 for n in lines):
                    raise UnsupportedRevision('Invalid line evidence')
                seen.update(lines)
            return seen
        lines, inactive, bodies = map(collect, ('lines', 'guarded', 'bodies'))
        if bodies:
            functions += 1
            added_functions += int(changes['added'])
        elif require_mesh and changes['added'] and any(r[name]['defines_functions'] for r in reports):
            raise UnsupportedRevision(f'Imported but did not execute framework functions in {name}')
        fallback = None
        for start, end in changes['intervals']:
            if any(start <= n <= end for n in lines):
                direct += 1
            elif any(start <= n <= end for n in inactive):
                guarded += 1
            else:
                if fallback is None:
                    if tree is not None and not changes['added'] and name.startswith('/seed/'):
                        fallback = _fallback_guarded_lines(Path(tree) / name.removeprefix('/seed/'), bodies)
                    else:
                        fallback = set()
                if any(start <= n <= end for n in fallback):
                    guarded += 1
                elif require_mesh:
                    raise UnsupportedRevision(f'Unobserved framework change at {name}:{start}-{end}')
    return dict(direct=direct, guarded=guarded, modules_with_body_calls=functions,
                new_modules_with_body_calls=added_functions)


def replay(args):
    settings = checked_settings(args.tree, args.trusted_seed)
    edits = edit_footprint(args.tree, args.trusted_seed)
    image = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", args.image], text=True).strip()
    if not image.startswith("sha256:") or len(image) != 71:
        raise ValueError("Expected a pinned local container image")
    def run(command, mounts, *, collector):
        common = ["docker", "run", "--rm", "--pull=never", "--network=none", "--read-only",
                  "--user=65534:65534" if collector else f"--user={os.geteuid()}:{os.getegid()}", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                  "--cpus=16" if collector else "--cpus=2", "--memory=48g", "--pids-limit=3072", "--shm-size=2g",
                  "--tmpfs=/tmp:rw,exec,nosuid,nodev,size=4g", "-e", "NVIDIA_VISIBLE_DEVICES=void",
                  "-e", "HOME=/tmp", "-e", "OMP_NUM_THREADS=1", "-e", "HF_HUB_OFFLINE=1"]
        if collector:
            common += ["-e", "PYTHONPATH=/seed/moe_sft/Megatron-LM:/seed/moe_sft/slime:/check/pkg",
                       "-e", "GLOO_SOCKET_IFNAME=lo", "-e", "TRANSFER_LAW_TRAINING_TRACE_DIR=/out",
                       "-e", "TRANSFER_LAW_SUBMISSION_SWITCHES=/seed/switches.json",
                       "-e", "TRANSFER_LAW_GDN_PROFILE=/check/gpu_unit/data/gdn.json",
                       "-e", "TRANSFER_LAW_SFT_PROFILE=/check/gpu_unit/data/loss.json"]
        for path, name, access in mounts:
            common += ["-v", f"{path.resolve(strict=True)}:{name}:{access}"]
        return subprocess.run([*common, "--entrypoint", "/bin/sh", image, "-c",
                               'export LD_LIBRARY_PATH=/usr/local/cuda/compat:$LD_LIBRARY_PATH; exec python3 "$@"',
                               "python3", *command], check=True, stdout=subprocess.DEVNULL if collector else subprocess.PIPE)

    with TemporaryDirectory() as directory:
        base = Path(directory)
        adapter, drop, frozen = (base / n for n in ("adapter", "drop", "frozen"))
        sources = [ROOT / "tests/test_training_mesh.py"]
        if args.numerical:
            sources.extend(ROOT / "tests" / name for name in ("test_training_mesh_numeric.py", "test_training_sft.py"))
        stage_adapter(adapter, sources=sources, exclude=("optimizer_cost",))
        storage = adapter / "gpu_unit/data"
        storage.mkdir(parents=True)
        prepare(args.profiles, args.data, storage)
        drop.mkdir()
        drop.chmod(0o777)
        if args.save_events:
            frozen = args.save_events
        frozen.mkdir()
        footprint = base / 'edits.json'
        footprint.write_text(json.dumps(list(edits)))
        footprint.chmod(0o444)
        switches = base / 'switches.json'
        evidence = {}
        def collect_evidence(directory, prefix, label):
            reports = []
            for rank in range(16):
                name = f'{prefix}-{rank}.json'
                snapshot_file(directory / name, frozen / name)
                reports.append(json.loads((frozen / name).read_bytes()))
            evidence[label] = check_execution(edits, reports, require_mesh=label == 'mesh', tree=args.tree)

        if args.numerical:
            mounts = [(adapter, '/check', 'ro'), (args.tree, '/seed', 'ro'), (drop, '/out', 'rw'),
                      (footprint, '/edits.json', 'ro')]
            run(["/check/tests/test_training_sft.py"], mounts, collector=True)
            run(["/check/tests/test_training_mesh_numeric.py", "/seed/moe_sft/Megatron-LM/megatron/core",
                 str(args.router_seed), "/out", '--observe-edits'], mounts, collector=True)
            collect_evidence(drop, 'numeric-coverage', 'numerical')
            for rank in range(16):
                name = f"numeric-{rank}.json"
                snapshot_file(drop / name, frozen / name)
        def mesh(tree, label, program=None):
            # Never share a writable mount between the two executions. In particular
            # a submitted schedule can write /out but cannot write the witness.
            output = base / label
            output.mkdir(mode=0o700)
            output.chmod(0o777)
            cmd = ["/check/tests/test_training_mesh.py", "/seed/moe_sft/Megatron-LM/megatron/core",
                   "--all-layers", "--gdn-config", "/model", "--ddp-accumulation", "--sft-response",
                   str(args.response), "--numerical-routes", "--router-seed", str(args.router_seed),
                   "--device-budgets", "/budgets.json"]
            mounts = [(adapter, '/check', 'ro'), (args.config, '/model/config.json', 'ro'),
                      (args.budgets, '/budgets.json', 'ro'), (output, '/out', 'rw')]
            if program is None:
                mounts.extend([(tree, '/seed', 'ro'), (footprint, '/edits.json', 'ro')])
                cmd.append('--observe-edits')
            else:
                mounts.extend([(tree / 'moe_sft', '/seed/moe_sft', 'ro'), (switches, '/seed/switches.json', 'ro')])
            if getattr(args, 'rows', None) is not None:
                cmd.append('--frozen-inputs')
                mounts.append((args.rows, '/rows.bin', 'ro'))
            if getattr(args, 'routes', None) is not None:
                cmd.append('--frozen-routes')
                mounts.append((args.routes, '/routes', 'ro'))
            if program is not None:
                cmd.extend(["--reconstruct", "/program.json"])
                mounts.append((program, "/program.json", "ro"))
            try:
                run(cmd, mounts, collector=True)
            except subprocess.CalledProcessError as exc:
                if program is None and exc.returncode not in (125, 126, 127) and any(output.glob('incomplete-*.json')):
                    raise IncorrectWork('Missing forward or backward work') from exc
                raise
            snapshot = base / (label + "-snapshot")
            snapshot.mkdir()
            if program is None:
                collect_evidence(output, 'coverage', 'mesh')
            for rank in range(16):
                for kind in ("activity", "optimizer"):
                    name = f"{kind}-{rank}.json"
                    snapshot_file(output / name, snapshot / name)
            return snapshot

        observed = mesh(args.tree, "submitted")
        # Only bounded, data-only PP decisions and layer flags cross this boundary.
        # Re-run all kernels, routing, loss, DDP, memory and optimizer on pinned code.
        stages = extract_program(observed)
        schedule_edited = any(p.endswith('/pipeline_parallel/schedules.py') for p in edits)
        if schedule_edited:
            for st in stages:
                st['custom_schedule'] = True
        split = len(stages[0]['layers'])
        if split != 24 and not any(arg.partition('=')[0] in ('--decoder-first-pipeline-num-layers',
                '--decoder-last-pipeline-num-layers') for arg in settings['train_args']):
            # A source policy can choose the PP partition without launcher flags.
            # Only the validated contiguous partition enters the pinned witness.
            settings['train_args'].extend(['--decoder-first-pipeline-num-layers', str(split)])
        switches.write_text(json.dumps(settings, allow_nan=False))
        switches.chmod(0o444)
        program = base / 'program.json'
        program.write_text(json.dumps(stages, allow_nan=False))
        program.chmod(0o444)
        witness = mesh(args.trusted_seed, 'witness', program)
        optimizer_edited = any(
            p.endswith('/model.py') or p.endswith('/stateless_adam.py') or '/optimizer/' in p
            for p in edits
        )
        attention_recompute_edited = any(
            p.endswith('/recompute.py') or p.endswith('/transformer/attention.py')
            or p.endswith('/transformer_block.py') or p.endswith('/fused_a2a.py')
            or p.endswith('/expert_replay.py')
            for p in edits
        )
        gdn_edited = any(p.endswith('/qwen3_5.py') for p in edits)
        expected_omp = int(settings['environment'].get('OMP_NUM_THREADS', '1'))
        reconcile(observed, witness, frozen, args.response,
                  allow_optimizer_diff=optimizer_edited,
                  allow_attention_replay=attention_recompute_edited,
                  allow_gdn_edit=gdn_edited,
                  expected_omp_threads=expected_omp)
        elements = args.elements
        if split != 24 or stages[0].get('vpp', 1) > 1:
            # The original per-rank counts apply only to the original split.
            # Recount shards on the independent pinned execution, preserving
            # the total number of optimized parameters across all ranks.
            counts = [json.loads((witness / f'optimizer-{rank}.json').read_bytes())['optimizer_elements']
                      for rank in range(16)]
            if sum(counts) != sum(json.loads(args.elements.read_bytes())):
                raise UnsupportedRevision('Unmatched PP optimizer geometry')
            elements = base / 'elements.json'
            elements.write_text(json.dumps(counts))
        result = json.loads(run(["/trusted/gpu_unit/score_sft_step.py", "/events", "/grouped", "/wire", "/profiles",
                               "/elements", "/budgets", "/expected-routes"], [
                                   (ROOT / "pkg", "/trusted/pkg", "ro"), (ROOT / "gpu_unit", "/trusted/gpu_unit", "ro"),
                                   (args.data, "/trusted/gpu_unit/data", "ro"), (frozen, "/events", "ro"),
                                   (args.grouped, "/grouped", "ro"), (args.wire, "/wire", "ro"),
                                   (args.profiles, "/profiles", "ro"), (elements, "/elements", "ro"),
                                   (args.expected_routes, "/expected-routes", "ro"), (args.budgets, "/budgets", "ro")], collector=False).stdout)
        result['execution_evidence'] = evidence
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tree", "config", "data", "profiles", "grouped", "wire", "elements", "budgets", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--save-events", type=Path, help="New private directory retained for independent rescoring")
    parser.add_argument("--trusted-seed", type=Path, required=True)
    parser.add_argument("--expected-routes", type=Path, required=True)
    parser.add_argument("--numerical", action="store_true")
    parser.add_argument("--response", type=int, required=True)
    parser.add_argument("--router-seed", type=int, default=122)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    result = replay(args)
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
