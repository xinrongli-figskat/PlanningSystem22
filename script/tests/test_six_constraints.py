"""Analytic box in LPS with a posterior superior bony prominence."""
from types import SimpleNamespace as NS
import numpy as np
import SimpleITK as sitk

from planning.anatomy.distance_fields import DistanceField
from planning.anatomy.pedicle import PedicleSide, safety_regions
from planning.coords import Volume
from planning.feature_pipeline import geometry_checks
from planning.params import load_params, validate_params
from planning.plan import Plan


def _box():
    z, y, x = np.indices((41, 61, 41))
    bone = (abs(x-20) <= 10) & (y >= 6) & (y <= 50) & (abs(z-20) <= 10)
    image = sitk.GetImageFromArray(bone.astype("uint8"))
    vol = Volume.from_sitk(image)
    frame = NS(lr=np.array([1., 0, 0]), ap=np.array([0., -1, 0]),
               si=np.array([0., 0, 1]), canal_center=np.array([12., 36, 20]))
    side = PedicleSide("+u", "left", "ok", np.array([20., 40, 20]), frame.ap,
                       width_inscribed_inner=7., width_transverse=10., height=10.)
    anatomy = NS(side=None, bone_mask=image, phi_bone=DistanceField.from_mask(image),
                 phi_canal=DistanceField.from_mask(sitk.GetImageFromArray((x < 4).astype("uint8"))),
                 pedicles=NS(frame=frame, sides={"L": side}),
                 body_region=NS(plane_origin=np.array([20., 32, 20]), flags=[]))

    return vol, anatomy, side


def _prepared_box():
    vol, anatomy, _ = _box()
    anatomy.regions = safety_regions(anatomy.bone_mask, anatomy.pedicles, anatomy.body_region)
    plan = Plan([20, 50, 20], [0, -1, 0], 36., 6., side="L")
    return vol, anatomy, plan


def _assert_unavailable(points):
    vol, anatomy, plan = _prepared_box()
    anatomy.regions.facets["left"] = points
    flags = []
    out = geometry_checks(vol, anatomy, plan, 0., load_params(), flags)
    assert out["geometry_status"] == "indeterminate", (out, flags)
    assert "geometry_facet_unavailable" in flags
    assert "facet" not in out["violations"]


def test_facet_empty_array():
    _assert_unavailable(np.empty((0, 3)))


def test_facet_nan_coordinate():
    _assert_unavailable(np.array([[20., 50., 29.], [20., np.nan, 25.]]))


def test_facet_invalid_shape_or_type():
    for points in (np.zeros(3), np.zeros((2, 2)), np.zeros((1, 1, 3)),
                   np.array([[0., 0., np.inf]]), np.array([["x", "y", "z"]]), [[1, 2, 3]]):
        _assert_unavailable(points)


def test_configurable_endplate_margin():
    vol, anatomy, plan = _prepared_box()
    r = anatomy.regions
    # Set the upper surface exactly 1 mm above the highest point on the screw.
    top = r.grid.world_to_cindex(np.array([[20., 20., 23.]]))[0, 2]
    r.upper.fill(top + 1. / r.step)
    params = load_params()
    assert params["safety"]["endplate_margin_mm"] == 1.
    for margin, status in ((1., "pass"), (1.01, "flagged"), (0.99, "pass")):
        params["safety"]["endplate_margin_mm"] = margin
        out = geometry_checks(vol, anatomy, plan, 0., params, [])
        assert out["geometry_status"] == status, out
        assert ("endplate" in out["violations"]) == (status == "flagged")
    for bad in (-1., float("nan"), True):
        params["safety"]["endplate_margin_mm"] = bad
        try:
            validate_params(params)
        except ValueError as error:
            assert "endplate_margin_mm" in str(error)
        else:
            raise AssertionError("invalid margin accepted")


def test_six_constraints():
    vol, anatomy, side = _box()
    image = anatomy.bone_mask

    def check(height=20, tip=20, diameter=6, status="flagged", labels=()):
        delta = np.array([0., -36., tip-height])
        plan = Plan([20, 50, height], delta, np.linalg.norm(delta), diameter, side="L")
        flags = []
        out = geometry_checks(vol, anatomy, plan, 0., load_params(), flags)
        assert out["geometry_status"] == status, (out, flags)
        assert set(out["violations"]) == set(labels), (out, flags)
        assert all("geometry_" + label in flags for label in labels)

    check(status="pass")
    check(diameter=6.01, labels=["diameter"])
    check(tip=27, labels=["endplate"])
    check(tip=13, labels=["endplate"])
    check(tip=29, labels=["endplate", "wall"])
    check(height=24, labels=["facet"])
    check(height=24, diameter=6.01, labels=["facet", "diameter"])
    # Reverse slice storage without changing physical coordinates.
    anatomy.bone_mask = sitk.Flip(image, [False, False, True])
    check(status="pass")
    check(height=24, labels=["facet"])
    side.height = float("nan")
    check(status="indeterminate")
    side.height = 10.
    anatomy.body_region.plane_origin = None
    check(status="indeterminate")
    anatomy.body_region.plane_origin = np.array([20., 32, 20])
    side.width_inscribed_inner = float("nan")
    check(status="indeterminate")
