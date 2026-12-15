"""run_local.py <task> <solution.py> [seed]: grade one solution file outside its workspace (hidden seed)."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
task_name, sol_path = sys.argv[1], sys.argv[2]
sys.path[:0] = [str(ROOT / "pkg"), str(ROOT / "tasks" / task_name)]

import evaluate  # noqa: E402

spec = importlib.util.spec_from_file_location("solution", sol_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["solution"] = mod
spec.loader.exec_module(mod)
print(json.dumps(evaluate.evaluate(mod, int(sys.argv[3]) if len(sys.argv) > 3 else 0)))
