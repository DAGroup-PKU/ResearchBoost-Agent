"""Blind agent workspace: the agent gets TASK.md, a starting solution.py, evaluate.py (source), public cases, and the
simulator + task harness ONLY as compiled bytecode (no .py source, no calibration JSON files, docstrings stripped).

python3 eval/mk_ws_blind.py <task> <out_dir>
"""
import argparse
import importlib.util
import json
import pickle
import py_compile
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _compile(src_text, name, out_dir):
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / f"{name}.py"
        sp.write_text(src_text)
        py_compile.compile(str(sp), cfile=str(out_dir / f"{name}.pyc"), dfile=f"{name}.py", optimize=2, doraise=True)


def build(task, out_dir, public_seed=0):
    tdir = ROOT / "tasks" / task
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    sys.path[:0] = [str(ROOT / "pkg"), str(tdir)]

    # public cases from the hidden generator
    spec = importlib.util.spec_from_file_location("_gen_task", tdir / "task.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    (out_dir / "public_cases.pkl").write_bytes(pickle.dumps(list(mod.cases(public_seed))))

    # harness without generator, compiled
    src = (tdir / "task.py").read_text()
    src = re.sub(r"def _gen_\w+\([^)]*\):.*?(?=\ndef |\Z)", "", src, flags=re.S)
    src, n = re.subn(r"def cases\(seed[^)]*\):.*?(?=\ndef |\Z)",
                     "def cases(seed=0):\n    import pickle\n    from pathlib import Path\n"
                     "    for c in pickle.loads(Path(__file__).with_name('public_cases.pkl').read_bytes()):\n        yield c\n\n",
                     src, flags=re.S)
    assert n == 1
    _compile(src, "task", out_dir)

    # simulator, compiled; calibration tables embedded in a compiled module instead of JSON files
    import hw_profile
    _compile(f"C = {json.dumps(hw_profile.C)!r}\nIO = {json.dumps(hw_profile.IO)!r}\nimport json as _j\nC = _j.loads(C)\nIO = _j.loads(IO)\nNAME = 'embedded'\n",
             "hw_profile", out_dir)
    for name in ("emu", "emu_cpp", "gpu", "net"):
        _compile((ROOT / "pkg" / f"{name}.py").read_text(), name, out_dir)
    for lib in (ROOT / "cpp").glob("libemu_cpp.*"):
        shutil.copy2(lib, out_dir / lib.name)

    # readable files
    shutil.copy2(ROOT / "pkg" / "evaluate.py", out_dir / "evaluate.py")
    shutil.copy2(tdir / "TASK.md", out_dir / "TASK.md")
    shutil.copy2(tdir / "solution.py", out_dir / "solution.py")
    print(f"blind workspace for {task}: {sorted(p.name for p in out_dir.iterdir())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task"); ap.add_argument("out_dir", type=Path); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build(a.task, a.out_dir, a.seed)
