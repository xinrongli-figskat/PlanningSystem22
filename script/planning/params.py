"""Validated feature parameters and deterministic content fingerprints."""

from __future__ import annotations

import json
import pathlib
import hashlib
import math

DEFAULT_PARAMS_PATH = pathlib.Path(__file__).resolve().parent / "features_params.json"

def load_params(path=None) -> dict:
    """Read afresh so file edits cannot leave a stale process cache."""
    file = DEFAULT_PARAMS_PATH if path is None else pathlib.Path(path)
    return validate_params(json.loads(file.read_text(encoding="utf-8-sig")))


def validate_params(params):
    """Reject invalid settings before preprocessing or candidate sampling."""
    def number(group, key, minimum=0., strict=True, integer=False):
        try:
            value = params[group][key]
        except (KeyError, TypeError):
            raise ValueError("missing parameter %s.%s" % (group, key)) from None
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or (value <= minimum if strict else value < minimum)
                or (integer and int(value) != value)):
            raise ValueError("invalid parameter %s.%s" % (group, key))
        return value
    for group, keys in {
        "sampling": ("dt_mm", "dr_mm"), "entry": ("step_mm",),
        "junction": ("area_factor", "isthmus_window_mm", "search_max_mm", "slope_window_mm"),
        "zones": ("entry_length_mm", "transition_half_width_mm"),
        "f6": ("segment_mm", "min_mean_hu"),
        "calibration": ("min_hu_separation",), "safety": ("axial_step",),
        "localization": ("spacing", "min_canal_area_mm2", "tol_deg", "junction_reach_mm")
    }.items():
        for key in keys:
            number(group, key)
    for group, keys in {
        "zones": ("radial_extra_mm", "interior_margin_mm"), "f4": ("cortical_margin_mm",),
        "thread": ("core_offset_mm",),
        "safety": ("entry_zone", "wall_margin", "canal_margin", "tip_margin"),
        "localization": ("tip_margin_mm", "width_smooth_sigma_vox", "width_bias_vox")
    }.items():
        for key in keys:
            number(group, key, strict=False)
    for group, key in (("qc", "min_points"), ("f6", "min_segment_points"),
                       ("f6", "min_segments"), ("safety", "n_ring"), ("localization", "max_iter")):
        number(group, key, integer=True)
    # Earlier parameter files use check_safety's default 1 mm margin.
    if "endplate_margin_mm" in params["safety"]:
        number("safety", "endplate_margin_mm", strict=False)
    if params["safety"]["n_ring"] < 3:
        raise ValueError("safety.n_ring must be at least 3")
    if number("zones", "tip_start_fraction", strict=False) >= 1:
        raise ValueError("zones.tip_start_fraction must be less than 1")
    if number("f6", "min_last_fraction", strict=False) > 1:
        raise ValueError("f6.min_last_fraction must be <= 1")
    if params["junction"]["method"] not in ("max_slope", "area_factor"):
        raise ValueError("invalid junction.method")
    if params["f8"]["width"] not in ("outer", "inner"):
        raise ValueError("invalid f8.width")
    for key in ("muscle_reference", "fat_reference"):
        number("calibration", key, minimum=-float("inf"))
    number("localization", "cortical_hu", minimum=-float("inf"))
    if params["calibration"]["muscle_reference"] <= params["calibration"]["fat_reference"]:
        raise ValueError("invalid calibration reference ordering")
    json.dumps(params, allow_nan=False)
    return params


def parameter_fingerprint(params=None):
    params = load_params() if params is None else validate_params(params)
    raw = json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

