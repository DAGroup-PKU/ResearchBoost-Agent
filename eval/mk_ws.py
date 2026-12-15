"""Create an isolated agent workspace for a task with the data generator stripped out.
The workspace receives pre-generated `public_cases.pkl` (seed=0) instead of `cases(seed)` source code,
so the model cannot inspect workload generator parameters or magic numbers."""
import argparse
import importlib.util
import pickle
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build_workspace(task_name: str, out_dir: Path, public_seed: int = 0):
    tdir = ROOT / "tasks" / task_name
    if not tdir.is_dir():
        raise FileNotFoundError(f"Unknown task: {task_name}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    # 1. Copy simulator package & task files
    for fname in ("emu.py", "emu_cpp.py", "gpu.py", "net.py", "hw_profile.py", "evaluate.py", "cost.json", "io.json"):
        shutil.copy2(ROOT / "pkg" / fname, out_dir / fname)
    if (ROOT / "pkg" / "hw" / "default.json").exists():
        (out_dir / "hw").mkdir(exist_ok=True)
        shutil.copy2(ROOT / "pkg" / "hw" / "default.json", out_dir / "hw" / "default.json")
    for lib in (ROOT / "cpp").glob("libemu_cpp.*"):
        shutil.copy2(lib, out_dir / lib.name)
    shutil.copy2(tdir / "TASK.md", out_dir / "TASK.md")
    shutil.copy2(tdir / "solution.py", out_dir / "solution.py")

    # 2. Generate public_cases.pkl using the hidden generator
    sys.path[:0] = [str(ROOT / "pkg"), str(tdir)]
    spec = importlib.util.spec_from_file_location("_gen_task", tdir / "task.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pub_cases = list(mod.cases(public_seed))
    (out_dir / "public_cases.pkl").write_bytes(pickle.dumps(pub_cases))

    # 3. Strip generator helpers and cases(seed) from task.py inside the agent workspace
    src = (tdir / "task.py").read_text()
    src = re.sub(r"def _gen_\w+\([^)]*\):.*?(?=\ndef |\Z)", "", src, flags=re.S)
    stripped, n = re.subn(
        r"def cases\(seed[^)]*\):.*?(?=\ndef |\Z)",
        (
            "def cases(seed=0):\n"
            "    import pickle\n"
            "    from pathlib import Path\n"
            "    for c in pickle.loads(Path(__file__).with_name('public_cases.pkl').read_bytes()):\n"
            "        yield c\n\n"
        ),
        src,
        flags=re.S,
    )
    if n != 1:
        raise RuntimeError(f"Failed to strip cases(seed) from {tdir / 'task.py'}")
    (out_dir / "task.py").write_text(stripped)
    print(f"Built generator-free workspace for {task_name} at {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    build_workspace(args.task, args.out_dir, args.seed)
