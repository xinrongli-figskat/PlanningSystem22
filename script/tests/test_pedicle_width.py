"""Phase 1: pedicle width (largest inscribed circle) with the voxel-size
correction.  F8 = screw diameter / this width, so its bias goes straight into
the feature."""

import numpy as np

from planning.anatomy.frames import orthonormal_frame
from planning.anatomy.pedicle import (WIDTH_BIAS_VOX, in_plane_voxel_size, inscribed_width,
                                      smoothed_mask_volume)
from tests import phantoms
from tests.test_anatomy import _pedicles


def _cylinder_errors(spacing, radius, n_trials, seed):
    """(raw - true, corrected - true) over random orientations and offsets."""
    rng = np.random.default_rng(seed)
    sp = np.broadcast_to(np.asarray(spacing, float), (3,))
    raw, cor = [], []
    for _ in range(n_trials):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        off = rng.uniform(-0.5, 0.5, 3) * sp
        img = phantoms.oblique_cylinder_mask(radius, sp, d, off)
        hint = np.cross(d, [1.0, 0, 0]) if abs(d[0]) < 0.9 else np.cross(d, [0, 1.0, 0])
        w = inscribed_width(smoothed_mask_volume(img), off, orthonormal_frame(d, hint), half=8.0)
        h = in_plane_voxel_size(sp, np.eye(3), d)
        raw.append(w - 2 * radius)
        cor.append(w + WIDTH_BIAS_VOX * h - 2 * radius)
    return np.array(raw), np.array(cor)


def test_width_on_oblique_cylinders_half_mm_voxels():
    for i, radius in enumerate((2.5, 3.5, 5.0)):
        raw, cor = _cylinder_errors(0.5, radius, 6, seed=10 + i)
        assert raw.max() < 0.0, (radius, raw)                 # uncorrected is always too small
        assert np.abs(cor).max() <= 0.2, (radius, cor)
        assert abs(cor.mean()) <= 0.08, (radius, cor.mean())


def test_width_on_oblique_cylinders_anisotropic_voxels():
    # typical CT: fine in-plane, thicker slices.  When the cylinder axis is
    # nearly horizontal the section contains the 1 mm slice direction, and an
    # unlucky slice position puts both the upper and the lower facet inside
    # the true surface; single results are then as uncertain as with 1 mm
    # isotropic voxels (same limit as in the test below).
    for i, radius in enumerate((2.5, 3.5, 5.0)):
        raw, cor = _cylinder_errors((0.4, 0.4, 1.0), radius, 6, seed=20 + i)
        assert np.abs(cor).max() <= 0.35, (radius, cor)
        assert abs(cor.mean()) <= 0.1, (radius, cor.mean())


def test_width_on_oblique_cylinders_one_mm_voxels():
    for i, radius in enumerate((2.5, 3.5, 5.0)):
        raw, cor = _cylinder_errors(1.0, radius, 6, seed=30 + i)
        assert np.abs(cor).max() <= 0.35, (radius, cor)
        assert abs(cor.mean()) <= 0.2, (radius, cor.mean())


def test_in_plane_voxel_size():
    assert abs(in_plane_voxel_size((0.5, 0.5, 0.5), np.eye(3), [0.3, -0.8, 0.5]) - 0.5) < 1e-12
    # plane perpendicular to z contains only x and y
    assert abs(in_plane_voxel_size((0.4, 0.4, 1.0), np.eye(3), [0, 0, 1]) - 0.4) < 1e-12
    # plane perpendicular to y contains x (0.4) and z (1.0): RMS
    want = np.sqrt((0.4 ** 2 + 1.0 ** 2) / 2)
    assert abs(in_plane_voxel_size((0.4, 0.4, 1.0), np.eye(3), [0, 1, 0]) - want) < 1e-12


def test_pedicle_width_on_vertebra_phantom():
    true = 2 * phantoms.PEDICLE_RADIUS
    for name, side in _pedicles().sides.items():
        assert abs(side.width_inscribed_outer - true) <= 0.15, (name, side.width_inscribed_outer)
        # the correction is exactly the documented one
        assert abs(side.width_inscribed_outer - side.width_inscribed_outer_raw
                   - WIDTH_BIAS_VOX * 0.5) < 1e-9
        # the phase-0 value is kept for comparison
        assert abs(side.width_inscribed_outer_v0 - true) < 0.5
