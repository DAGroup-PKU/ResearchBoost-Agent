"""Score independent route histograms after calibration. Report accuracy before accepting a curve."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from low_batch_expert_cost import validate_expert_grid




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("holdout", type=Path)
    args = parser.parse_args()
    report = validate_expert_grid(json.loads(args.fit.read_text()), json.loads(args.holdout.read_text()))
    print(json.dumps(report))
    sys.exit(0 if report["passed"] else 1)
