"""Inference only for a binary, L1-regularized logistic regression.

Use LassoRiskModel.from_json(path).predict_proba(extracted_features).
All vectors follow FEATURE_COLUMNS. Export the training means, positive scales
and coefficients in standardized space, with the intercept for the positive
class. In BMD mode train and scale F1-F5 in calibrated units. Training,
calibration and geometry eligibility are separate from prediction.

The bundled example contains arbitrary, untrained weights for integration tests.
Its output is not a clinical risk estimate.
"""
import json
import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Tuple

from .feature_schema import BMD_COLUMNS, FEATURE_COLUMNS


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate model field: " + key)
        result[key] = value
    return result


def _finite(value):
    # JSON booleans are subclasses of int. Do not silently accept them as 0/1.
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            return math.isfinite(value)
        except OverflowError:
            return False
    return False


def _vector(data, key):
    values = data.get(key)
    if not isinstance(values, list) or len(values) != len(FEATURE_COLUMNS):
        raise ValueError(f"{key} must have one entry per feature")
    for name, value in zip(FEATURE_COLUMNS, values):
        if not _finite(value):
            raise ValueError(f"{key} for {name} must be a finite number")
        if key == "scaler_std" and value <= 0:
            raise ValueError(f"scaler_std for {name} must be positive")
    return tuple(map(float, values))


@dataclass(frozen=True)
class LassoRiskModel:
    model_version: str
    use_bmd: bool
    feature_names: Tuple[str, ...]
    scaler_mean: Tuple[float, ...]
    scaler_std: Tuple[float, ...]
    coefficients: Tuple[float, ...]
    intercept: float
    is_placeholder: bool = False

    @classmethod
    def from_json(cls, path) -> "LassoRiskModel":
        """Load a new immutable model. Reject ambiguous ordering and invalid scales."""
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"),
                          object_pairs_hook=_unique_object)
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object for the risk model")
        version = data.get("model_version")
        if not isinstance(version, str) or not version.strip():
            raise ValueError("model_version must be a nonempty string")
        if not isinstance(data.get("use_bmd"), bool):
            raise ValueError("use_bmd must be a boolean")
        placeholder = data.get("is_placeholder", False)
        if not isinstance(placeholder, bool):
            raise ValueError("is_placeholder must be a boolean")
        if data.get("feature_names") != list(FEATURE_COLUMNS):
            raise ValueError("feature_names must match FEATURE_COLUMNS exactly in order: "
                             + ", ".join(FEATURE_COLUMNS))
        if not _finite(data.get("intercept")):
            raise ValueError("intercept must be a finite number")
        return cls(model_version=version, use_bmd=data["use_bmd"], feature_names=FEATURE_COLUMNS,
                   scaler_mean=_vector(data, "scaler_mean"), scaler_std=_vector(data, "scaler_std"),
                   coefficients=_vector(data, "coefficients"), intercept=float(data["intercept"]),
                   is_placeholder=placeholder)

    def predict_proba(self, features: dict) -> float:
        """Compute P(y=1), listing all missing or invalid active inputs in ValueError."""
        missing = []
        terms = [self.intercept]
        for name, mean, scale, beta in zip(self.feature_names, self.scaler_mean,
                                           self.scaler_std, self.coefficients):
            if beta == 0.0:
                continue
            key = BMD_COLUMNS.get(name, name) if self.use_bmd else name
            value = features.get(key)
            if not _finite(value):
                missing.append(key)
                continue
            terms.append(beta * ((float(value) - mean) / scale))
        if missing:
            raise ValueError("missing or invalid required features: " + ", ".join(missing))
        try:
            z = math.fsum(terms)
        except (ValueError, OverflowError) as exc:
            raise ValueError("risk model linear predictor overflow") from exc
        # The exponent is never positive, even for very large negative logits.
        t = math.exp(-abs(z))
        return 1.0 / (1.0 + t) if z >= 0 else t / (1.0 + t)
