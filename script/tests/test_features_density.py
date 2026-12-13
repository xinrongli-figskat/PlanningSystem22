"""Phase 1, sub-task 1.4: thread shell F5 and segment variation F6."""

import copy
import math

import numpy as np

from planning import features as F
from planning.anatomy.distance_fields import DistanceField
from planning.coords import Volume
from planning.landmarks import find_t_in
from planning.params import load_params
from planning.plan import Plan
from planning.screw_sampling import interp_trilinear, sample_screw_grid
from tests import phantoms

_CACHE = {}
AXIS = np.array([0.35, -0.85, 0.4]) / np.linalg.norm([0.35, -0.85, 0.4])
CENTRE = np.array([1.0, 2.0, -1.0])


def _plan(length=40.0, outer=6.5, inner=4.5):
    """Oblique screw centred in the phantom."""
    return Plan(CENTRE - 0.5 * length * AXIS, AXIS, length, outer, inner, "L4", "L")


def _sphere_phi(radius=27.0, spacing=0.5, half=30.0):
    key = ("sphere", radius, spacing, half)
    if key not in _CACHE:
        _CACHE[key] = DistanceField.from_mask(phantoms.sphere_mask(radius, spacing, half))
    return _CACHE[key]


def _vol(func, spacing=0.5, half=30.0):
    return Volume.from_sitk(phantoms.analytic_ct(func, spacing, half), dtype=np.float64)


def _axial(P, plan):
    rel = P - plan.entry
    t = rel @ plan.axis
    r = np.linalg.norm(rel - t[..., None] * plan.axis, axis=-1)
    return t, r


def test_uniform_phantom_f5_f6():
    plan = _plan()
    phi = _sphere_phi()
    vol = _vol(lambda P: np.full(P.shape[:-1], 300.0))
    t_in = find_t_in(plan, phi)
    assert t_in == 0.0                                   # the whole screw is inside bone
    flags = []
    f5 = F.thread_shell_feature(vol, phi, plan, t_in, flags=flags)
    f6 = F.segment_variation_feature(vol, phi, plan, t_in, flags=flags)
    assert abs(f5["f5_thread_hu"] - 300.0) <= 1.0, f5
    assert f5["f5_coverage"] == 1.0, f5
    assert f6["f6_cv"] < 0.01, f6
    assert f6["f6_sd_hu"] < 1.0, f6
    assert f6["f6_n_segments"] == 20
    assert flags == []


def test_concentric_phantom_f5_is_the_shell():
    # core (r < d/2) 100 HU, everything outside it 500 HU; 0.25 mm voxels
    plan = _plan(length=26.0)
    spacing, half = 0.25, 17.0
    phi = _sphere_phi(16.0, spacing, half)

    def field(P):
        _, r = _axial(P, plan)
        return np.where(r < plan.inner_diameter / 2.0, 100.0, 500.0)

    vol = _vol(field, spacing, half)
    t_in = find_t_in(plan, phi)
    f5 = F.thread_shell_feature(vol, phi, plan, t_in)
    assert abs(f5["f5_thread_hu"] - 500.0) <= 10.0, f5
    assert f5["f5_coverage"] == 1.0
    # the whole cylinder r <= D/2 reads far lower: F5 is not the cylinder mean
    grid = sample_screw_grid(plan, plan.outer_diameter / 2.0)
    whole = interp_trilinear(vol, grid.points).mean()
    want_whole = 100.0 + 400.0 * (1 - (plan.inner_diameter / plan.outer_diameter) ** 2)
    assert abs(whole - want_whole) < 15.0, (whole, want_whole)
    assert f5["f5_thread_hu"] - whole > 150.0


def _two_part_cv(plan, t_in, boundary, seg=2.0, lo=200.0, hi=400.0):
    """Analytic F6 for density lo before ``boundary`` and hi after it."""
    edges = np.arange(t_in, plan.length + 1e-9, seg)
    means = []
    for a, b in zip(edges[:-1], edges[1:]):
        frac_lo = (min(b, boundary) - a) / (b - a) if boundary > a else 0.0
        frac_lo = min(1.0, max(0.0, frac_lo))
        means.append(lo * frac_lo + hi * (1 - frac_lo))
    means = np.array(means)
    return means.std() / means.mean()


def test_two_part_phantom_f6_matches_analytic():
    plan = _plan()
    phi = _sphere_phi()
    for boundary in (20.0, 19.0, 13.3):          # on a segment edge, mid-segment, off-centre
        vol = _vol(lambda P: np.where(_axial(P, plan)[0] < boundary, 200.0, 400.0))
        f6 = F.segment_variation_feature(vol, phi, plan, 0.0)
        want = _two_part_cv(plan, 0.0, boundary)
        assert abs(f6["f6_cv"] - want) <= 0.02, (boundary, f6, want)
        assert f6["f6_n_segments"] == 20
    assert abs(_two_part_cv(plan, 0.0, 20.0) - 1.0 / 3.0) < 1e-12


def test_half_exposed_screw_coverage():
    # bone = a slab across the screw: the axis enters at t = 5 and leaves it
    # half-way between there and the tip
    plan = _plan()
    t_exit = 5.0 + (plan.length - 5.0) / 2.0

    def slab(P):
        t, _ = _axial(P, plan)
        return (t >= 5.0) & (t <= t_exit) & (np.linalg.norm(P, axis=-1) <= 27.0)

    phi = DistanceField.from_mask(phantoms.analytic_mask(slab))
    vol = _vol(lambda P: np.full(P.shape[:-1], 300.0))
    t_in = find_t_in(plan, phi)
    assert abs(t_in - 5.0) <= 0.5
    flags = []
    f5 = F.thread_shell_feature(vol, phi, plan, t_in, flags=flags)
    assert abs(f5["f5_coverage"] - 0.5) <= 0.05, f5
    assert abs(f5["f5_thread_hu"] - 300.0) <= 1.0
    f6 = F.segment_variation_feature(vol, phi, plan, t_in, flags=flags)   # must not raise
    assert f6["f6_cv"] < 0.01
    assert 8 <= f6["f6_n_segments"] <= 10          # only the segments inside the slab


def test_density_edge_cases():
    plan = _plan()
    phi = _sphere_phi()
    vol = _vol(lambda P: np.full(P.shape[:-1], 300.0))
    # axis never enters bone: empty values and a flag, no exception
    flags = []
    f5 = F.thread_shell_feature(vol, phi, plan, float("nan"), flags=flags)
    f6 = F.segment_variation_feature(vol, phi, plan, float("nan"), flags=flags)
    assert math.isnan(f5["f5_thread_hu"]) and math.isnan(f5["f5_coverage"])
    assert math.isnan(f6["f6_cv"]) and math.isnan(f6["f6_sd_hu"])
    assert flags == [F.FLAG_NO_BONE_ENTRY]
    # unknown inner diameter: estimated as D - core_offset_mm, and flagged
    flags = []
    no_inner = Plan(plan.entry, plan.axis, plan.length, 6.5)
    assert F.core_diameter(no_inner, flags=flags) == 6.5 - load_params()["thread"]["core_offset_mm"]
    assert flags == [F.FLAG_INNER_DIAMETER_ESTIMATED]
    a = F.thread_shell_feature(vol, phi, no_inner, 0.0)
    b = F.thread_shell_feature(vol, phi, plan, 0.0)                # inner = 4.5 = 6.5 - 2
    assert a == b
    # segment mean below 50 HU: CV is meaningless -> NaN + flag, SD still reported
    flags = []
    low = _vol(lambda P: np.where(_axial(P, plan)[0] < 20.0, 10.0, 50.0))
    f6 = F.segment_variation_feature(low, phi, plan, 0.0, flags=flags)
    assert math.isnan(f6["f6_cv"]) and abs(f6["f6_sd_hu"] - 20.0) < 1.0
    assert flags == [F.FLAG_F6_LOW_MEAN]
    # very short screw: too few segments / points
    flags = []
    short = Plan(CENTRE, AXIS, 3.0, 6.5, 4.5)
    f6 = F.segment_variation_feature(vol, phi, short, 0.0, flags=flags)
    assert math.isnan(f6["f6_cv"]) and F.FLAG_F6_FEW_SEGMENTS in flags
    # fewer in-bone shell points than qc.min_points: empty value + flag, but
    # the coverage and the count are still reported
    flags = []
    tiny = Plan(CENTRE, AXIS, 0.2, 6.5, 4.5)
    n_tiny = F.thread_shell_feature(vol, phi, tiny, 0.0)["f5_n"]
    assert 0 < n_tiny < 200
    p = copy.deepcopy(load_params())
    p["qc"]["min_points"] = n_tiny + 1
    f5 = F.thread_shell_feature(vol, phi, tiny, 0.0, params=p, flags=flags)
    assert math.isnan(f5["f5_thread_hu"]) and flags == [F.FLAG_F5_FEW_POINTS]
    assert f5["f5_coverage"] == 1.0 and f5["f5_n"] == n_tiny
    p["qc"]["min_points"] = n_tiny
    assert abs(F.thread_shell_feature(vol, phi, tiny, 0.0, params=p)["f5_thread_hu"] - 300) < 1
    # parameters are taken from the params argument, not hard-coded
    p = copy.deepcopy(load_params())
    p["f6"]["segment_mm"] = 4.0
    assert F.segment_variation_feature(vol, phi, plan, 0.0, params=p)["f6_n_segments"] == 10


def test_segment_means_layout():
    plan = _plan(length=41.3)
    phi = _sphere_phi()
    vol = _vol(lambda P: 300.0 + 5.0 * _axial(P, plan)[0])       # ramp along the screw
    t0, t1, means, counts = F.segment_means(vol, phi, plan, 0.0)
    # 20 full 2 mm segments + a 1.3 mm last piece (>= half a segment, so kept)
    assert len(means) == 21 and abs(t1[-1] - 41.3) < 1e-9
    assert np.allclose(t1[:20] - t0[:20], 2.0)
    assert np.abs(means - (300.0 + 5.0 * (t0 + t1) / 2)).max() < 0.5
    assert counts[:20].min() == counts[:20].max()               # equal sampling per segment
    # a 0.6 mm remainder (< half a segment) is dropped
    assert len(F.segment_means(vol, phi, _plan(length=40.6), 0.0)[2]) == 20
