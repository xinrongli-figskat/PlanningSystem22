"""Analytic box in LPS with a posterior superior bony prominence."""
from types import SimpleNamespace as NS
import numpy as np
import SimpleITK as sitk

from planning.anatomy.distance_fields import DistanceField
from planning.anatomy.pedicle import PedicleSide
from planning.coords import Volume
from planning.feature_pipeline import geometry_checks
from planning.params import load_params
from planning.plan import Plan


def test_six_constraints():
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
