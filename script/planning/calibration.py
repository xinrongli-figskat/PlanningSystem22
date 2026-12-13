"""Explicit linear research calibration; no automatic clinical BMD inference."""
from dataclasses import dataclass, asdict
import hashlib
import json
import numpy as np
from .params import load_params


@dataclass(frozen=True)
class LinearCalibration:
    slope: float
    intercept: float
    source: str
    method: str = "provided_linear"
    unit: str = "mg/ml"
    reference_validated: bool = False
    muscle_hu: float = None
    fat_hu: float = None
    muscle_reference: float = None
    fat_reference: float = None

    def __post_init__(self):
        if not np.isfinite(self.slope) or self.slope <= 0 or not np.isfinite(self.intercept):
            raise ValueError("calibration requires finite intercept and positive slope")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("calibration source must be explicit")
        if self.unit != "mg/ml":
            raise ValueError("calibration unit must be mg/ml")
        if not isinstance(self.reference_validated, bool):
            raise ValueError("calibration reference_validated must be bool")
        for name in ("muscle_hu", "fat_hu", "muscle_reference", "fat_reference"):
            value = getattr(self, name)
            if value is not None and not np.isfinite(value):
                raise ValueError("calibration reference must be finite")

    def apply(self, hu):
        return self.slope * np.asarray(hu, dtype=float) + self.intercept

    def to_dict(self):
        return asdict(self)

    @property
    def fingerprint(self):
        data = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


def fit_internal_calibration(muscle_hu, fat_hu, source, params=None):
    """Fit two project reference points. Their clinical validity is NOT assumed."""
    params = load_params() if params is None else params
    ref = params["calibration"]
    m, f = float(muscle_hu), float(fat_hu)
    mr, fr = float(ref["muscle_reference"]), float(ref["fat_reference"])
    if not np.isfinite([m, f, mr, fr]).all() or m - f < ref["min_hu_separation"]:
        raise ValueError("calibration muscle HU must exceed fat HU by min_hu_separation")
    slope = (mr - fr) / (m - f)
    return LinearCalibration(slope, mr - slope*m, source, "internal_two_point",
                             "mg/ml", False, m, f, mr, fr)

