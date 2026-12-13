"""Tasks 0 and 1: pose equivalence with the GUI, legacy port, axial profile."""

import importlib
import math
import sys
import types

import numpy as np

from planning.trajectory import (Trajectory, angles_to_direction, axial_profile,
                                 direction_to_angles, legacy_profile, screw_pose,
                                 transform_points)


def _load_original_screw_controller():
    """Import funcs/screwController.py; use a stub pyvista if VTK is absent."""
    try:
        import pyvista  # noqa: F401
        pv_mod = pyvista
    except Exception:
        from tests import _stub_pyvista
        pv_mod = types.ModuleType("pyvista")
        pv_mod.PolyData = _stub_pyvista.PolyData
        sys.modules["pyvista"] = pv_mod
    mod = importlib.import_module("funcs.screwController")
    return mod.ScrewController, pv_mod


def test_pose_matches_original_screw_controller():
    ScrewController, pv = _load_original_screw_controller()
    rng = np.random.default_rng(0)
    template = rng.normal(size=(200, 3)) * [3, 20, 3]
    entry = [12.3, -24.8, 6.5]
    sc = ScrewController(pv.PolyData(template), entry, None)
    for tx, ty in [(0, 0), (-10, 9), (7.5, -3), (9, 9), (-10, -10)]:
        sc.screw_reset()
        sc.transform_x(tx)
        sc.transform_y(ty)
        sc.drive_screw(40)
        ours = transform_points(template, screw_pose(entry, tx, ty, 40))
        assert np.allclose(np.asarray(sc.screwModel.points), ours, atol=1e-9), (tx, ty)
        # insertion direction = displacement of the screw while driving
        a = angles_to_direction(tx, ty)
        ref = -np.asarray(sc.transform_matrix, float)[:3, 1]
        ang = math.degrees(math.acos(np.clip(a @ ref, -1, 1)))
        assert ang < 0.1


def test_direction_angles_roundtrip():
    for tx in (-25, -10, 0, 7, 30):
        for ty in (-20, -5, 0, 12):
            a = angles_to_direction(tx, ty)
            assert abs(np.linalg.norm(a) - 1) < 1e-12
            tx2, ty2 = direction_to_angles(a)
            assert abs(tx - tx2) < 1e-9 and abs(ty - ty2) < 1e-9


def test_legacy_profile_matches_original_jit():
    from tests.reference_legacy import calculateGraphJIT
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.uniform(-3, 3, 3000), rng.uniform(0, 45, 3000),
                           rng.uniform(-3, 3, 3000)])
    hu = rng.integers(-200, 1500, 3000).astype(np.float64)
    bounds = (pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max(),
              pts[:, 2].min(), pts[:, 2].max())
    ref = calculateGraphJIT(bounds, pts.shape[0], pts, hu, 40)
    ours = legacy_profile(pts, hu, 40)
    assert np.allclose(ref, ours.mean_hu, atol=1e-9)
    assert abs(ref.sum() - ours.sum_hu) < 1e-6


def test_axial_profile_recovers_oblique_gradient():
    """HU rises 10 HU/mm along a direction 25 deg off the y axis; points fill a
    screw-sized cylinder along that direction.  The axial profile must be a
    straight line of slope 10 HU/mm; the legacy (world-y) profile is not."""
    a = np.array([math.sin(math.radians(25)), -math.cos(math.radians(25)), 0.0])
    e = np.array([5.0, 10.0, 0.0])
    traj = Trajectory(e, a, 40.0, diameter=6.0)
    from planning.trajectory import cylinder_points
    P = cylinder_points(traj, radial_step=0.5, axial_step=0.2)
    hu = 10.0 * ((P - e) @ a)
    prof = axial_profile(P, hu, e, a, 40.0, n_bins=100)
    ok = np.isfinite(prof.mean_hu)
    slope = np.polyfit(prof.t_centers[ok], prof.mean_hu[ok], 1)[0]
    assert abs(slope - 10.0) < 0.05, slope
    resid = prof.mean_hu[ok] - 10.0 * prof.t_centers[ok]
    assert np.abs(resid).max() < 2.5          # within one bin (0.4 mm * 10 HU/mm) + ring effects

    leg = legacy_profile(P, hu, 40.0)
    # legacy bins mix depths: its per-bin spread is much larger
    k = np.floor((P[:, 1] - P[:, 1].min()) / 40.0 * 100).astype(int)
    spread = [np.ptp(hu[k == i]) for i in range(100) if np.any(k == i)]
    assert np.median(spread) > 15.0           # >1.5 mm of depth mixed in one 0.4 mm bin
    assert leg.mode == "legacy"


def test_axial_profile_empty_bins_are_nan_and_sum_comparable():
    a = np.array([0.0, -1.0, 0.0])
    P = np.array([[0.0, -1.0, 0.0], [0.0, -1.1, 0.0], [0.0, -30.0, 0.0]])
    hu = np.array([100.0, 300.0, 50.0])
    prof = axial_profile(P, hu, np.zeros(3), a, 40.0)
    assert np.isnan(prof.mean_hu).sum() == 98
    assert abs(prof.sum_hu - (200.0 + 50.0)) < 1e-9
