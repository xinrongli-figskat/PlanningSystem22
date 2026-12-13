"""Phase 1, sub-task 1.2: bone entry t_in and pedicle/body junction t_pb."""

import math

import numpy as np

from planning.anatomy.distance_fields import DistanceField
from planning.landmarks import find_t_in, find_t_pb, junction_offset
from planning.params import load_params
from planning.plan import Plan
from tests import phantoms
from tests.test_anatomy import _pedicles

_CACHE = {}


def _phi_bone():
    if "phi" not in _CACHE:
        mask, _ = phantoms.vertebra_phantom()
        _CACHE["phi"] = DistanceField.from_mask(mask)
    return _CACHE["phi"]


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _true_t_in(plan, step=0.002):
    """First axial position inside the analytic phantom."""
    ts = np.arange(0.0, plan.length, step)
    inside = phantoms.vertebra_inside(plan.entry[None, :] + ts[:, None] * plan.axis[None, :])
    assert inside.any() and not inside[0]
    return float(ts[np.argmax(inside)])


def test_t_in_on_vertebra_phantom():
    phi = _phi_bone()
    z = np.array([0.0, 0.0, 1.0])
    worst = 0.0
    for sign in (+1, -1):
        d = phantoms.pedicle_direction(sign)
        start = phantoms.ISTHMUS[sign] - 20.0 * d            # in air, behind the lamina
        plans = [Plan(start, d, 45.0, 6.5),
                 Plan(start + 1.5 * z, _unit(d + 0.12 * z), 45.0, 6.5),
                 Plan(start - 2.0 * z - 3.0 * d, _unit(d - 0.10 * z), 45.0, 6.5)]
        for plan in plans:
            got = find_t_in(plan, phi)
            want = _true_t_in(plan)
            worst = max(worst, abs(got - want))
            assert abs(got - want) <= 0.5, (sign, got, want)
    assert worst > 0.0      # the comparison was not trivially exact


def test_t_in_special_cases():
    phi = _phi_bone()
    d = phantoms.pedicle_direction(+1)
    # entry point already inside bone: the bone path starts at the entry point
    assert find_t_in(Plan(phantoms.ISTHMUS[+1], d, 30.0, 6.5), phi) == 0.0
    # screw entirely in air
    air = Plan([0.0, 60.0, 0.0], [0.0, 1.0, 0.0], 30.0, 6.5)
    assert math.isnan(find_t_in(air, phi))
    # zero length
    assert math.isnan(find_t_in(Plan(phantoms.ISTHMUS[+1] - 20.0 * d, d, 0.0, 6.5), phi))
    # the step comes from features_params.json unless given
    plan = Plan(phantoms.ISTHMUS[+1] - 20.0 * d, d, 45.0, 6.5)
    step = load_params()["entry"]["step_mm"]
    assert find_t_in(plan, phi) == find_t_in(plan, phi, step=step)


def test_junction_profile_is_returned():
    res = _pedicles()
    for name, side in res.sides.items():
        prof = side.junction_profile
        assert prof is not None and prof.ndim == 2 and prof.shape[1] == 2, name
        s, area = prof[:, 0], prof[:, 1]
        assert s.min() <= -25.0 and s.max() >= 25.0
        assert np.all(np.diff(s) > 0)
        near = np.abs(s) <= 8.0
        j = np.nanargmin(np.where(near, area, np.nan))
        assert abs(s[j]) <= 1.0, (name, s[j])                       # isthmus sits at s = 0
        assert abs(area[j] - side.area) / side.area < 0.10, (name, area[j], side.area)
        # the older, shorter profile is still there
        assert side.area_profile is not None


def test_junction_offset_on_synthetic_curve():
    # area = 40 mm^2 for |s| <= 3, then rises 20 mm^2 per mm: twice the isthmus at |s| = 5
    s = np.arange(-30.0, 30.0 + 1e-9, 0.5)
    area = 40.0 + 20.0 * np.clip(np.abs(s) - 3.0, 0.0, None)
    prof = np.stack([s, area], 1)

    def by_factor(p, f):
        return junction_offset(p, method="area_factor", area_factor=f)

    assert abs(by_factor(prof, 2.0) - 5.0) < 0.05
    assert abs(by_factor(prof, 3.0) - 7.0) < 0.05
    # never reached -> NaN, not an exception
    assert math.isnan(by_factor(prof, 1000.0))
    flat = np.stack([s, np.full_like(s, 40.0)], 1)
    assert math.isnan(by_factor(flat, 2.0))
    # gaps (NaN areas) are tolerated
    holes = prof.copy()
    holes[::7, 1] = np.nan
    assert abs(by_factor(holes, 2.0) - 5.0) < 0.3
    # the factor defaults to features_params.json
    f = load_params()["junction"]["area_factor"]
    assert junction_offset(prof, method="area_factor") == by_factor(prof, f)


def test_junction_offset_max_slope_on_synthetic_curve():
    # a pedicle that widens four-fold on its own (40 -> 160 mm^2), then merges
    # into the body with a steep rise centred at s = 12 mm
    s = np.arange(-30.0, 30.0 + 1e-9, 0.5)
    flare = 40.0 + 120.0 * np.clip(np.abs(s) / 9.0, 0.0, 1.0) ** 2
    area = flare + 600.0 / (1.0 + np.exp(-(s - 12.0) / 0.8))
    prof = np.stack([s, area], 1)
    assert abs(junction_offset(prof, method="max_slope") - 12.0) <= 0.5
    # the area-factor rule fires inside the pedicle on the same curve
    assert junction_offset(prof, method="area_factor", area_factor=2.0) < 8.0
    # max_slope is the default in features_params.json
    assert load_params()["junction"]["method"] == "max_slope"
    assert junction_offset(prof) == junction_offset(prof, method="max_slope")
    # a rise outside the search range is not reported
    assert junction_offset(prof, method="max_slope", search_max_mm=6.0) < 6.5
    # no rise at all -> NaN; gaps are tolerated; bad method is reported
    flat = np.stack([s, np.full_like(s, 40.0)], 1)
    assert math.isnan(junction_offset(flat, method="max_slope"))
    holes = prof.copy()
    holes[::7, 1] = np.nan
    assert abs(junction_offset(holes, method="max_slope") - 12.0) <= 1.0
    try:
        junction_offset(prof, method="nonsense")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown method must raise ValueError")


def test_t_pb_on_vertebra_phantom():
    res = _pedicles()
    for name, side in res.sides.items():
        sign = 1 if side.isthmus_center[0] > 0 else -1
        d = phantoms.pedicle_direction(sign)
        want_s = phantoms.pedicle_body_junction_t(sign)          # designed junction
        s_pb = junction_offset(side.junction_profile)
        assert math.isfinite(s_pb), name
        # screw along the true pedicle axis, entry 20 mm behind the isthmus
        plan = Plan(phantoms.ISTHMUS[sign] - 20.0 * d, d, 45.0, 6.5)
        t_pb = find_t_pb(plan, side.isthmus_center, side.axis, s_pb)
        assert abs(t_pb - (20.0 + want_s)) <= 1.5, (name, t_pb, 20.0 + want_s)


def test_t_pb_is_projection_onto_screw_axis():
    centre = np.array([10.0, 0.0, 0.0])
    ped_axis = np.array([0.0, -1.0, 0.0])
    junction = centre + 6.0 * ped_axis
    a = _unit([0.2, -1.0, 0.1])
    plan = Plan([9.0, 15.0, 1.0], a, 40.0, 6.5)
    assert abs(find_t_pb(plan, centre, ped_axis, 6.0) - (junction - plan.entry) @ a) < 1e-12
    assert math.isnan(find_t_pb(plan, centre, ped_axis, float("nan")))
