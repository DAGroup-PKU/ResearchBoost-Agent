"""Estimate sparse GDN kernel time across validated state capacities using fixed active slots."""
import json
from math import isfinite
from statistics import median


def pool_key(op, signature):
    # Use a JSON copy because native launch shapes are nested and the trace is immutable.
    s = json.loads(json.dumps(signature))
    if op == "hopper_gdn":
        sizes = [s[1][i][0] for i in (2, 4)]
        if sizes[0][0] != sizes[1][0]:
            raise ValueError("Inconsistent convolution and recurrence capacities")
        slots = sizes[0][0]
        for shape in sizes:
            shape[0] = None
    else:
        index = {"gdn_geometry": 3, "gdn_conv": 3, "gdn_fused_conv": 5}[op]
        slots = s[index]
        s[index] = None
        if op == "gdn_geometry" and s[0] == "indexed":
            if s[12] != slots:
                raise ValueError("Indexed GDN uses a different output pool")
            s[12] = None
    return (op, json.dumps(s, separators=(",", ":"))), slots


class GDNPoolCosts:
    """An unseen capacity can use only its own measured kernel, layout and slot ordering."""

    def __init__(self, reports):
        samples = {}
        for kind, report in reports:
            if kind not in ("fit", "holdout"):
                raise ValueError("Invalid calibration split")
            for op, rows in (("gdn_geometry", report.get("state_access", [])),
                             (None, report.get("convolution", [])), (None, report.get("entries", []))):
                for row in rows:
                    name = op or row.get("op")
                    if name not in {"gdn_geometry", "gdn_fused_conv", "gdn_conv", "hopper_gdn"}:
                        continue
                    key, size = pool_key(name, row["signature"])
                    us = row["median_us"]
                    if not isfinite(us) or us <= 0 or type(size) is not int or size <= 0:
                        raise ValueError("Invalid GDN calibration")
                    buckets = samples.setdefault(key, {"fit": {}, "holdout": {}})
                    buckets[kind].setdefault(size, []).append(us)
        self.curves = {}
        for key, groups in samples.items():
            fit, held = groups["fit"], groups["holdout"]
            if len(fit) < 3 or len(held) < 2 or fit.keys() & held.keys():
                continue
            low, high = min(fit), max(fit)
            if not all(low < size < high for size in held):
                continue
            # Active slots, strides and launch shape are identical. Test a constant
            # duration against independent capacities before admitting it to replay.
            us = median(median(v) for v in fit.values())
            error = max(abs(us/median(v)-1) for v in held.values())
            if error <= .10:
                self.curves[key] = (low, high, us, error)

    def lookup(self, op, signature):
        try:
            key, size = pool_key(op, signature)
        except (ValueError, TypeError, IndexError, KeyError):
            return None
        curve = self.curves.get(key)
        if curve and curve[0] <= size <= curve[1]:
            return curve[2]
        return None
