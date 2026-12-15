"""Estimate fused-kernel time from the rank's assigned expert ranges."""
import numpy as np


def features(work):
    spans = [(end-start,count) for start,end,count in work.values()]
    return [1.0, float(bool(spans)), sum(q for q,_ in spans), sum(q*(c-1) for q,c in spans),
            sum(q<4 for q,_ in spans)]


class LowBatchCost:
    def __init__(self, samples):
        x=np.array([r["features"] for r in samples],dtype=float)
        y=np.array([r["us"] for r in samples],dtype=float)
        if x.ndim!=2 or len(y)<x.shape[1] or np.any(y<=0):
            raise ValueError("Insufficient positive GPU samples")
        from scipy.optimize import nnls
        self.coefficients=nnls(x/y[:,None],np.ones_like(y))[0]
        self.minimum=x.min(0)
        self.maximum=x.max(0)

    @classmethod
    def from_record(cls, record):
        model=cls.__new__(cls)
        model.coefficients=np.asarray(record["coefficients"])
        model.minimum=np.asarray(record["minimum"])
        model.maximum=np.asarray(record["maximum"])
        if any(x.shape!=(5,) or not np.all(np.isfinite(x)) for x in (model.minimum,model.maximum,model.coefficients)):
            raise ValueError("Invalid low-batch cost calibration")
        if np.any(model.coefficients<0) or np.any(model.minimum>model.maximum):
            raise ValueError("Invalid features or cost bounds")
        return model

    def estimate(self, work):
        x=np.asarray(features(work))
        return float(x@self.coefficients) if np.all((x>=self.minimum)&(x<=self.maximum)) else None
