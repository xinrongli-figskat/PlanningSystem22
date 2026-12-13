"""Tasks 3 and 4: pedicle localisation on a phantom, distance fields, safety."""

import math

import numpy as np

from planning.anatomy.distance_fields import DistanceField
from planning.anatomy.pedicle import _inscribed_diameter, localize_pedicles
from planning.anatomy.safety import check_safety
from planning.trajectory import Trajectory
from tests import phantoms

_CACHE = {}


def _pedicles():
    if "res" not in _CACHE:
        mask, ct = phantoms.vertebra_phantom()
        _CACHE["res"] = localize_pedicles(mask, ct)
    return _CACHE["res"]


def _angle(a, b):
    return math.degrees(math.acos(min(1.0, abs(float(np.dot(a, b))))))


def test_inscribed_diameter_on_digital_disk():
    sp = 0.25
    for r in (2.0, 3.5, 5.0):
        n = int(2 * r / sp) + 11
        c = (n - 1) / 2.0
        yy, xx = np.mgrid[0:n, 0:n]
        disk = ((xx - c) * sp) ** 2 + ((yy - c) * sp) ** 2 <= r * r
        assert abs(_inscribed_diameter(disk, sp) - 2 * r) <= sp, r


def test_pedicle_phantom_axis_center_width_angles():
    res = _pedicles()
    assert res.status == "ok", res.status
    fr = res.frame
    assert np.allclose(fr.ap, [0, -1, 0], atol=0.05)          # anterior = -y in the phantom
    for name, side in res.sides.items():
        assert side.status == "ok", (name, side.status)
        sign = 1 if side.isthmus_center[0] > 0 else -1
        d_true = phantoms.pedicle_direction(sign)
        assert _angle(side.axis, d_true) < 2.0, (name, _angle(side.axis, d_true))
        # isthmus centre must lie on the true axis, within 1 mm
        rel = side.isthmus_center - phantoms.ISTHMUS[sign]
        off_axis = np.linalg.norm(rel - (rel @ d_true) * d_true)
        assert off_axis < 1.0, (name, off_axis)
        assert abs(rel @ d_true) < 2.0, (name, rel @ d_true)       # along the axis
        assert abs(side.width_inscribed_outer - 2 * phantoms.PEDICLE_RADIUS) < 0.5, \
            (name, side.width_inscribed_outer)
        inner_true = 2 * (phantoms.PEDICLE_RADIUS - phantoms.CORTEX_MM)
        assert abs(side.width_inscribed_inner - inner_true) < 0.75, \
            (name, side.width_inscribed_inner)
        assert abs(side.medial_angle_deg - phantoms.MEDIAL_DEG) < 2.0, side.medial_angle_deg
        assert abs(side.cranial_angle_deg - phantoms.CRANIAL_DEG) < 2.0, side.cranial_angle_deg
        assert side.length_max > 20.0
        assert side.side_lps == ("left" if sign > 0 else "right")


def test_sphere_distance_field():
    df = DistanceField.from_mask(phantoms.sphere_mask(radius=10.0, spacing=0.5))
    P = np.array([[0, 0, 0], [15, 0, 0], [0, 7, 0], [0, 0, -12]], float)
    want = np.array([-10.0, 5.0, -3.0, 2.0])
    got = df.query(P)
    assert np.abs(got - want).max() < 0.5, got
    assert df.query(np.array([[500.0, 0, 0]]))[0] > 100     # outside the grid = far


def test_safety_on_phantom():
    res = _pedicles()
    phi_bone = DistanceField.from_mask(res.bone_mask)
    phi_canal = DistanceField.from_mask(res.canal_mask)
    side = res.sides["+u"]
    # along the pedicle axis, 4 mm screw, from the standard entry: safe
    good = Trajectory(side.entry_std, side.axis, 35.0, diameter=4.0)
    rep = check_safety(good, phi_bone, phi_canal, entry_zone=4.0)
    assert rep.ok, rep
    assert rep.min_dist_canal >= 1.0
    # rotate 20 deg medially (towards the canal): must be rejected
    th = math.radians(20.0)
    sign = 1 if side.isthmus_center[0] > 0 else -1
    Rz = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    if sign < 0:
        Rz = Rz.T
    bad_dir = Rz @ side.axis
    # make sure we actually turned towards the midline
    if abs((side.entry_std + 20 * bad_dir)[0]) > abs((side.entry_std + 20 * side.axis)[0]):
        bad_dir = Rz.T @ side.axis
    bad = Trajectory(side.entry_std, bad_dir, 35.0, diameter=4.0)
    rep_bad = check_safety(bad, phi_bone, phi_canal, entry_zone=4.0)
    assert not rep_bad.ok
    assert "canal" in rep_bad.violations or "wall" in rep_bad.violations
