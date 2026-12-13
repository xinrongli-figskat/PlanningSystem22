"""Phase 1, sub-task 1.3: geometric features F7 (length in bone), F8 (fill
ratio) and F9 (angle to the pedicle axis)."""

import math

import numpy as np

from planning.features import geometric_features, pedicle_min_width
from planning.landmarks import find_t_in
from planning.params import load_params
from planning.plan import Plan
from tests import phantoms
from tests.test_anatomy import _pedicles
from tests.test_landmarks import _phi_bone, _true_t_in

TRUE_WIDTH = 2 * phantoms.PEDICLE_RADIUS


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _sides():
    for name, side in _pedicles().sides.items():
        sign = 1 if side.isthmus_center[0] > 0 else -1
        yield name, side, sign, phantoms.pedicle_direction(sign)


def _deflect(d, deg, azimuth_deg):
    """Unit vector at ``deg`` from d, in the direction given by the azimuth."""
    u = _unit(np.cross(d, [0.0, 0.0, 1.0]))
    v = np.cross(d, u)
    az = math.radians(azimuth_deg)
    side = math.cos(az) * u + math.sin(az) * v
    return math.cos(math.radians(deg)) * d + math.sin(math.radians(deg)) * side


def test_f7_f8_f9_on_vertebra_phantom():
    phi = _phi_bone()
    for name, side, sign, d in _sides():
        width = pedicle_min_width(side)
        for outer in (4.5, 5.5, 6.5, 7.5):
            # screw along the true pedicle axis, starting in air behind the lamina
            plan = Plan(phantoms.ISTHMUS[sign] - 20.0 * d, d, 45.0, outer)
            f = geometric_features(plan, find_t_in(plan, phi), width, side.axis)
            want_f7 = plan.length - _true_t_in(plan)
            assert abs(f["f7_insert_len_mm"] - want_f7) <= 0.5, (name, f, want_f7)
            assert abs(f["f8_fill_ratio"] - outer / TRUE_WIDTH) <= 0.03, (name, outer, f)
            assert f["f9_offset_deg"] < 0.5, (name, f)


def test_f9_deflected_10_degrees():
    for name, side, sign, d in _sides():
        for az in (0.0, 90.0, 180.0, 270.0):
            a = _deflect(d, 10.0, az)
            assert abs(math.degrees(math.acos(a @ d)) - 10.0) < 1e-9
            plan = Plan(phantoms.ISTHMUS[sign] - 20.0 * a, a, 45.0, 6.5)
            f9 = geometric_features(plan, 0.0, 7.0, side.axis)["f9_offset_deg"]
            assert abs(f9 - 10.0) <= 0.5, (name, az, f9)


def test_geometry_exact_values_and_edge_cases():
    ped = np.array([0.0, -1.0, 0.0])
    plan = Plan([0.0, 0.0, 0.0], _deflect(ped, 25.0, 40.0), 45.0, 6.5)
    f = geometric_features(plan, 5.25, 8.0, ped)
    assert abs(f["f7_insert_len_mm"] - 39.75) < 1e-12
    assert abs(f["f8_fill_ratio"] - 6.5 / 8.0) < 1e-12
    assert abs(f["f9_offset_deg"] - 25.0) < 1e-9
    assert sorted(f) == ["f7_insert_len_mm", "f8_fill_ratio", "f9_offset_deg"]
    # the angle is between lines, 0..90 deg: a reversed pedicle axis changes nothing
    assert abs(geometric_features(plan, 5.25, 8.0, -ped)["f9_offset_deg"] - 25.0) < 1e-9
    perp = Plan([0, 0, 0], [1.0, 0.0, 0.0], 45.0, 6.5)
    assert abs(geometric_features(perp, 0.0, 8.0, ped)["f9_offset_deg"] - 90.0) < 1e-9
    same = Plan([0, 0, 0], ped, 45.0, 6.5)
    assert geometric_features(same, 0.0, 8.0, 3.0 * ped)["f9_offset_deg"] < 1e-6
    # missing inputs give NaN (empty value), never 0 and never an exception
    g = geometric_features(plan, float("nan"), float("nan"), None)
    assert all(math.isnan(v) for v in g.values())
    assert math.isnan(geometric_features(plan, 0.0, 0.0, ped)["f8_fill_ratio"])
    assert math.isnan(geometric_features(plan, 0.0, 8.0, [0, 0, 0])["f9_offset_deg"])
    # screw that never enters bone / zero length
    assert math.isnan(geometric_features(Plan([0, 0, 0], ped, 0.0, 6.5),
                                         float("nan"), 8.0, ped)["f7_insert_len_mm"])


def test_pedicle_min_width_choice():
    side = next(iter(_pedicles().sides.values()))
    assert load_params()["f8"]["width"] == "outer"
    assert pedicle_min_width(side) == side.width_inscribed_outer
    assert pedicle_min_width(side, "outer") == side.width_inscribed_outer
    assert pedicle_min_width(side, "inner") == side.width_inscribed_inner
    assert abs(pedicle_min_width(side) - TRUE_WIDTH) < 0.5
    try:
        pedicle_min_width(side, "diagonal")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown width choice must raise ValueError")
