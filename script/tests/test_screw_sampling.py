"""Phase 1, sub-task 1.1: screw-coordinate sampler and trilinear interpolation."""

import math

import numpy as np

from planning.coords import Volume
from planning.plan import Plan
from planning.screw_sampling import interp_trilinear, sample_screw_grid
from tests.phantoms import analytic_ct, gradient_ct, uniform_ct


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _plan(length=40.0, outer=6.5, axis=(0.35, -0.85, 0.4), offset=(1.0, 2.0, -1.0)):
    """An oblique screw whose mid-point sits near the phantom centre."""
    a = _unit(axis)
    entry = np.asarray(offset, float) - 0.5 * length * a
    return Plan(entry=entry, axis=a, length=length, outer_diameter=outer,
                inner_diameter=outer - 2.0, level="L4", side="L")


def _rot(axis, deg):
    """Rodrigues rotation matrix."""
    k = _unit(axis)
    a = math.radians(deg)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


def test_uniform_phantom_samples_equal_300():
    vol = Volume.from_sitk(uniform_ct(300.0, spacing=1.0, half=30.0), dtype=np.float64)
    plan = _plan()
    grid = sample_screw_grid(plan, r_max=plan.outer_diameter / 2 + 1.0, dt=0.5, dr=0.5)
    hu = interp_trilinear(vol, grid.points)
    assert hu.size > 1000
    assert np.all(np.isfinite(hu))
    assert np.abs(hu - 300.0).max() < 0.01


def test_linear_gradient_matches_analytic():
    d = [0.3, -0.8, 0.5]
    slope = 10.0
    vol = Volume.from_sitk(gradient_ct(d, slope=slope, spacing=1.0, half=40.0),
                           dtype=np.float64)
    plan = _plan(length=45.0)
    grid = sample_screw_grid(plan, r_max=4.25, dt=0.5, dr=0.5)
    hu = interp_trilinear(vol, grid.points)
    expected = slope * (grid.points @ _unit(d))
    assert np.all(np.isfinite(hu))
    assert np.abs(hu - expected).max() < 0.5


def test_sample_volume_matches_cylinder():
    for r_max in (3.25, 4.25):
        for length in (40.0, 45.0):
            grid = sample_screw_grid(_plan(length=length), r_max=r_max, dt=0.5, dr=0.5)
            analytic = math.pi * r_max ** 2 * length
            nominal = grid.n_points * grid.dt * grid.dr ** 2
            assert abs(nominal - analytic) / analytic <= 0.02, (r_max, length, nominal, analytic)
            # the per-point volumes tile the cylinder exactly
            assert abs(grid.volume.sum() - analytic) / analytic < 1e-9
            # points represent nearly equal volumes, so plain means need no weights
            assert grid.volume.max() / grid.volume.min() < 1.10


def test_oblique_scan_gives_same_samples():
    sigma = 6.0

    def field(P):
        return 300.0 + 200.0 * np.exp(-np.sum(P ** 2, axis=-1) / (2 * sigma ** 2))

    D = _rot([1.0, 0.4, -0.2], 15.0)
    straight = Volume.from_sitk(analytic_ct(field, spacing=0.5, half=30.0), dtype=np.float64)
    tilted = Volume.from_sitk(analytic_ct(field, spacing=0.5, half=30.0, img_direction=D),
                              dtype=np.float64)
    plan = _plan()
    grid = sample_screw_grid(plan, r_max=4.25, dt=0.5, dr=0.5)
    a = interp_trilinear(straight, grid.points)
    b = interp_trilinear(tilted, grid.points)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    assert np.abs(a - b).max() / np.abs(a).min() < 0.01          # point by point
    assert abs(a.mean() - b.mean()) / abs(a.mean()) < 0.01       # region mean
    # both stay close to the analytic field, i.e. neither is merely self-consistent
    assert np.abs(a - field(grid.points)).max() < 1.0


def test_t_and_r_are_consistent_with_points():
    plan = _plan(length=42.3, outer=5.5)
    r_max = 3.75
    grid = sample_screw_grid(plan, r_max=r_max, dt=0.5, dr=0.5)
    rel = grid.points - plan.entry
    t = rel @ plan.axis
    r = np.linalg.norm(rel - t[:, None] * plan.axis, axis=1)
    assert np.abs(t - grid.t).max() < 1e-9
    assert np.abs(r - grid.r).max() < 1e-9
    assert grid.t.min() > 0.0 and grid.t.max() < plan.length
    assert grid.r.min() > 0.0 and grid.r.max() < r_max
    assert grid.points.shape == (grid.n_points, 3)
    assert grid.t.shape == grid.r.shape == grid.volume.shape == (grid.n_points,)
    # same input -> identical output (bit for bit)
    again = sample_screw_grid(plan, r_max=r_max, dt=0.5, dr=0.5)
    assert np.array_equal(grid.points, again.points)
    # steps default to features_params.json
    default = sample_screw_grid(plan, r_max=r_max)
    assert np.array_equal(grid.points, default.points)


def test_degenerate_inputs_do_not_crash():
    plan0 = _plan(length=0.0)
    grid = sample_screw_grid(plan0, r_max=4.25, dt=0.5, dr=0.5)
    assert grid.n_points == 0
    assert grid.points.shape == (0, 3)
    vol = Volume.from_sitk(uniform_ct(300.0, spacing=1.0, half=10.0), dtype=np.float64)
    assert interp_trilinear(vol, grid.points).shape == (0,)
    assert sample_screw_grid(_plan(), r_max=0.0, dt=0.5, dr=0.5).n_points == 0
    # points outside the image come back as NaN, not as an exception
    far = _plan(offset=(500.0, 0.0, 0.0))
    hu = interp_trilinear(vol, sample_screw_grid(far, r_max=4.25, dt=0.5, dr=0.5).points)
    assert hu.size > 0 and np.all(np.isnan(hu))
    # a zero axis is a caller error and is reported clearly
    try:
        Plan(entry=[0, 0, 0], axis=[0, 0, 0], length=40.0, outer_diameter=6.5)
    except ValueError:
        pass
    else:
        raise AssertionError("zero axis must raise ValueError")
