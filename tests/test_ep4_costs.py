"""Check all archived EP4 measurements are reachable, with unmeasured work reported."""
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"pkg"))
from decode_costs import kernel_lookup, calibrated_components

if __name__ == "__main__":
    lookup = kernel_lookup()
    for file in ("low_batch_ep4_sm90.json","low_batch_rep4_sm90.json"):
        calibration = json.loads((root/"gpu_unit/data"/file).read_text())
        for pattern in ("skewed","mixed"):
            for variant,entry in calibration[pattern].items():
                for work in entry["work_by_rank"]:
                    component, us = lookup("ep4_geometry",variant,(entry["width"],8,work))
                    assert component == "ep4_fused_experts" and us > 0
    report = calibrated_components([("ep4_geometry","primary",(3072,7,())),("ep8_fused",1,{})])
    assert report["uncalibrated_calls"] == {"ep4_fused_experts":1, "ep8_fused_experts":1}
    print("Measured rank workloads resolve and unsupported fused workloads are counted.")
