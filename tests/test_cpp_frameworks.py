"""Validate real-GPU accuracy parity of emu_cpp against emu.py across all 8 check_*.py framework suites."""
import os
import runpy
import sys
import time
from io import StringIO
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "pkg"
EP_EMU_DIR = Path(os.environ.get("EP_EMU_DIR", str(REPO_ROOT.parent / "ep_sim" / "emu")))

sys.path.insert(0, str(PKG_DIR))
import emu as py_emu  # noqa: E402
import emu_cpp  # noqa: E402

CHECKS = [
    "check_emu.py",
    "check_fsdp.py",
    "check_offload.py",
    "check_ckpt.py",
    "check_vit2.py",
    "check_xnode.py",
    "check_net16.py",
    "check_sglang16.py",
]


def run_suite(use_cpp: bool):
    results = {}
    orig_cwd = os.getcwd()
    os.chdir(EP_EMU_DIR)
    if str(EP_EMU_DIR) not in sys.path:
        sys.path.insert(0, str(EP_EMU_DIR))
    try:
        for script in CHECKS:
            # Clear cached modules so each script re-imports cleanly
            for mod in ["emu", "pkg.emu", "gpu", "net", "pkg.gpu", "pkg.net", "check_tbo", "check_sglang16"]:
                sys.modules.pop(mod, None)
            mod_emu = emu_cpp if use_cpp else py_emu
            sys.modules["emu"] = mod_emu
            sys.modules["pkg.emu"] = mod_emu
            buf = StringIO()
            old_stdout = sys.stdout
            sys.stdout = buf
            t0 = time.perf_counter()
            try:
                runpy.run_path(str(EP_EMU_DIR / script), run_name="__main__")
            finally:
                dt = time.perf_counter() - t0
                sys.stdout = old_stdout
            results[script] = (buf.getvalue().strip(), dt)
    finally:
        os.chdir(orig_cwd)
    return results


if __name__ == "__main__":
    py_res = run_suite(use_cpp=False)
    cpp_res = run_suite(use_cpp=True)

    all_match = True
    print(f"{'Suite':18s} {'Py (s)':>8s} {'Cpp (s)':>8s} {'Speedup':>8s} {'Output Match'}")
    print("-" * 62)
    for s in CHECKS:
        py_out, py_t = py_res[s]
        cpp_out, cpp_t = cpp_res[s]
        match = (py_out == cpp_out)
        if not match:
            all_match = False
        print(f"{s:18s} {py_t:8.3f} {cpp_t:8.3f} {py_t / max(cpp_t, 1e-9):7.2f}x {'EXACT' if match else 'DIFF'}")
        if not match:
            print("  [PY ]", py_out[:200])
            print("  [CPP]", cpp_out[:200])
    assert all_match, "Mismatch between emu.py and emu_cpp.py on framework checks!"
    print("\nALL 8 REAL-GPU FRAMEWORK SUITES MATCH EXACTLY!")
