"""JSON inference, synthetic input directions and extract_features integration."""
import json
import math
import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np

from planning.calibration import LinearCalibration
from planning.feature_pipeline import FEATURE_COLUMNS, extract_features
from planning.risk_model import LassoRiskModel
from tests.test_features_pipeline import _context


EXAMPLE = Path(__file__).resolve().parents[1] / "planning" / "lasso_model.example.json"


def _config():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def _load(**updates):
    data = dict(_config(), **updates)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return LassoRiskModel.from_json(path)


def test_risk_extract_features_hu_and_bmd():
    vol, anatomy, plan = _context()
    hu = extract_features(vol, anatomy, plan)
    assert math.isnan(hu["f10_age"])
    model = LassoRiskModel.from_json(str(EXAMPLE))
    assert model.is_placeholder and not model.use_bmd
    assert tuple(model.feature_names) == FEATURE_COLUMNS
    assert model.coefficients[-1] == 0
    p = model.predict_proba(hu)
    assert type(p) is float and 0. < p < 1.
    both = extract_features(vol, anatomy, plan, calib=LinearCalibration(0.8, 5., "synthetic"))
    assert model.predict_proba(both) == p
    bmd = _load(use_bmd=True)
    with TestCase().assertRaisesRegex(ValueError, "f1_entry_bmd.*f5_thread_bmd"):
        bmd.predict_proba(hu)
    # Re-label just the five calibrated values for an independent HU-mode comparison.
    mapped = dict(hu)
    for name in FEATURE_COLUMNS[:5]:
        mapped[name] = both[name[:-3] + "_bmd"]
    assert bmd.predict_proba(both) == model.predict_proba(mapped) != p


def test_risk_placeholder_directions():
    model = LassoRiskModel.from_json(EXAMPLE)
    center = dict(zip(FEATURE_COLUMNS, model.scaler_mean))
    p = model.predict_proba(center)
    for name in FEATURE_COLUMNS[:5]:
        assert model.predict_proba(dict(center, **{name: center[name] + 10.})) < p
    for name in ("f6_cv", "f9_offset_deg"):
        assert model.predict_proba(dict(center, **{name: center[name] + 0.1})) > p


def test_risk_reload_standardization_and_extremes():
    config = dict(_config(), model_version="fixture", is_placeholder=False,
                  scaler_mean=[10.] * 10, scaler_std=[2.] * 10,
                  coefficients=[0.] * 8 + [0.5, -1.], intercept=0.25)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.json"
        path.write_text(json.dumps(config), encoding="utf-8-sig")
        model = LassoRiskModel.from_json(path)
        assert model.model_version == "fixture" and not model.is_placeholder
        with TestCase().assertRaisesRegex(ValueError, "f10_age"):
            model.predict_proba({"f9_offset_deg": 14.})
        row = {"f10_age": np.float32(11.), "f9_offset_deg": 14., "f6_cv": float("nan")}
        # z = 0.25 + 0.5 * 2 - 1 * 0.5
        assert math.isclose(model.predict_proba(row), 1 / (1 + math.exp(-0.75)))
        for intercept, expected in ((-10000., 0.), (10000., 1.)):
            config["intercept"] = intercept
            path.write_text(json.dumps(config), encoding="utf-8")
            assert LassoRiskModel.from_json(path).predict_proba(row) == expected


def test_risk_reports_all_missing_active_features():
    model = LassoRiskModel.from_json(EXAMPLE)
    row = dict(zip(FEATURE_COLUMNS, model.scaler_mean))
    del row["f1_entry_hu"]
    del row["f10_age"]
    for invalid in (None, True, "0", float("nan"), float("inf")):
        row["f9_offset_deg"] = invalid
        with TestCase().assertRaisesRegex(ValueError, "f1_entry_hu.*f9_offset_deg") as caught:
            model.predict_proba(row)
        assert "f10_age" not in str(caught.exception)


def test_risk_rejects_bad_json_models():
    names = list(FEATURE_COLUMNS)
    for key, value in (("model_version", ""), ("use_bmd", 1), ("is_placeholder", "yes"),
                       ("feature_names", names[::-1]), ("feature_names", names[:9] + names[:1]),
                       ("scaler_std", [0.] * 10), ("scaler_std", [-1.] * 10),
                       ("scaler_mean", [float("nan")] * 10), ("intercept", float("inf")),
                       ("coefficients", [True] * 10), ("coefficients", [float("inf")] * 10),
                       ("scaler_mean", [0.] * 9), ("scaler_std", [1.] * 9),
                       ("coefficients", [0.] * 11)):
        with TestCase().assertRaisesRegex(ValueError, key):
            _load(**{key: value})
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "invalid.json"
        missing = _config()
        del missing["intercept"]
        for text in (json.dumps(missing), '{"intercept":0, "intercept":1}'):
            path.write_text(text, encoding="utf-8")
            with TestCase().assertRaisesRegex(ValueError, "intercept"):
                LassoRiskModel.from_json(path)
