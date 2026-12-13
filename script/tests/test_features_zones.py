"""Phase 1.5: spatial regions, density contrast, and invalid geometry."""

import numpy as np
import SimpleITK as sitk

from planning import features as F
from planning.coords import CTGeometry, Volume
from planning.anatomy.distance_fields import DistanceField
from planning.params import load_params
from planning.plan import Plan


def _fixture(transition=False):
    # 0.5 mm voxels; bone surface z=0, cortex z=0..2, screw z=0..40.
    z = -5.25 + np.arange(111) * 0.5
    values = np.where(z < 2, 1200.0, 200.0)
    if transition:
        values[(z >= 10) & (z < 20)] = 350.0
    ct = sitk.GetImageFromArray(np.broadcast_to(values[:, None, None], (111, 25, 25)).copy())
    ct.SetSpacing((0.5, 0.5, 0.5))
    ct.SetOrigin((-6.0, -6.0, -5.25))
    mask = sitk.GetImageFromArray(np.broadcast_to(
        ((z >= 0) & (z < 48))[:, None, None], (111, 25, 25)).astype(np.uint8).copy())
    mask.CopyInformation(ct)
    return Volume.from_sitk(ct), DistanceField.from_mask(mask), Plan(
        [0, 0, 0], [0, 0, 1], 40, 6.5)


def test_zone_layered_cortex_and_transition():
    vol, phi, plan = _fixture()
    flags = []
    out = F.zone_features(vol, phi, plan, 0.0, 15.0, flags=flags)
    expected = (2 * 1200 + 200) / 3
    assert abs(out["f1_entry_hu"] - expected) / expected <= 0.08, out
    assert abs(out["f3_tip_hu"] - 200) <= 5, out
    assert out["f1_entry_hu"] > out["f3_tip_hu"]
    assert flags == [], flags
    vol2, _, _ = _fixture(transition=True)
    other = F.zone_features(vol2, phi, plan, 0.0, 15.0)
    assert abs(other["f2_transition_hu"] - 350) <= 10, other
    assert other["f3_tip_hu"] == out["f3_tip_hu"]


def test_zone_intervals_clipping_and_overlap():
    _, _, plan = _fixture()
    bounds = F.zone_intervals(plan, 0, 15)
    assert bounds == {"f1": (0.0, 3.0), "f2": (10.0, 20.0), "f3": (34.0, 40.0)}
    flags = []
    short = Plan([0, 0, 0], [0, 0, 1], 4, 6.5)
    bounds = F.zone_intervals(short, 0, 2, flags=flags)
    assert bounds["f2"] == (0.0, 4.0)
    assert "region_overlap" in flags
    assert "region_clipped" in flags
    assert all(0 <= lo <= hi <= 4 for lo, hi in bounds.values())


def test_zone_missing_landmarks_and_invalid_plan():
    vol, phi, plan = _fixture()
    flags = []
    out = F.zone_features(vol, phi, plan, np.nan, np.nan, flags=flags)
    assert np.isnan(out["f1_entry_hu"]) and np.isnan(out["f2_transition_hu"])
    assert abs(out["f3_tip_hu"] - 200) < 5
    assert "entry_unavailable" in flags and "junction_unavailable" in flags
    for length, diameter in [(0, 6.5), (-1, 6.5), (40, 0), (np.nan, 6.5)]:
        invalid = Plan([0, 0, 0], [0, 0, 1], length, diameter)
        flags = []
        out = F.zone_features(vol, phi, invalid, 0, 15, flags=flags)
        assert all(np.isnan(out[key]) for key in ("f1_entry_hu", "f2_transition_hu", "f3_tip_hu"))
        assert "invalid_plan" in flags


def test_zone_outside_ct_and_minimum_points():
    vol, phi, plan = _fixture()
    moved = Plan([1000, 0, 0], plan.axis, plan.length, plan.outer_diameter)
    flags = []
    out = F.zone_features(vol, phi, moved, 0, 15, flags=flags)
    assert np.isnan(out["f3_tip_hu"]) and out["f3_n"] == 0
    assert "f3_ct_out_of_bounds" in flags
    params = load_params()
    params["qc"]["min_points"] = 1000000
    flags = []
    out = F.zone_features(vol, phi, plan, 0, 15, params=params, flags=flags)
    assert np.isnan(out["f1_entry_hu"]) and out["f1_n"] > 0
    assert "f1_few_points" in flags


def test_zone_parameters_change_bounds_and_bone_selection():
    vol, phi, plan = _fixture()
    params = load_params()
    params["zones"]["entry_length_mm"] = 1.0
    params["zones"]["transition_half_width_mm"] = 2.0
    params["zones"]["tip_start_fraction"] = 0.9
    bounds = F.zone_intervals(plan, 0, 15, params=params)
    assert bounds == {"f1": (0.0, 1.0), "f2": (13.0, 17.0), "f3": (36.0, 40.0)}
    out = F.zone_features(vol, phi, plan, 0, 15, params=params)
    assert abs(out["f1_entry_hu"] - 1200) < 1
    params["zones"]["interior_margin_mm"] = 100
    out = F.zone_features(vol, phi, plan, 0, 15, params=params)
    assert out["f2_n"] == 0 and out["f3_n"] == 0 and out["f1_n"] > 0


def test_zone_rotated_physical_coordinates():
    vol, phi, plan = _fixture(transition=True)
    baseline = F.zone_features(vol, phi, plan, 0, 15)
    angle = np.deg2rad(25)
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)],
                         [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    offset = np.array([17.0, -8.0, 4.0])

    def transformed(volume):
        geometry = volume.geom
        return Volume(volume.array, CTGeometry(
            rotation @ geometry.origin + offset, geometry.spacing,
            rotation @ geometry.direction, geometry.size))

    rotated = Plan(rotation @ plan.entry + offset, rotation @ plan.axis,
                   plan.length, plan.outer_diameter)
    actual = F.zone_features(transformed(vol), DistanceField(transformed(phi.volume)),
                             rotated, 0, 15)
    for column in ("f1_entry_hu", "f2_transition_hu", "f3_tip_hu"):
        assert abs(actual[column] - baseline[column]) < 0.01, (column, actual, baseline)


def test_zone_rejects_invalid_parameters():
    vol, phi, plan = _fixture()
    for key, value in [("entry_length_mm", 0), ("tip_start_fraction", 1),
                       ("radial_extra_mm", -1), ("interior_margin_mm", np.nan)]:
        params = load_params()
        params["zones"][key] = value
        try:
            F.zone_features(vol, phi, plan, 0, 15, params=params)
        except ValueError as error:
            assert key in str(error)
        else:
            raise AssertionError("invalid parameter accepted: " + key)
