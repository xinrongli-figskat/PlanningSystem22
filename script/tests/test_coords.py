"""Task 2: direction-aware conversion and sampling."""

import numpy as np
import SimpleITK as sitk

from planning.coords import CTGeometry, Volume, world_to_voxel_compat
from tests.phantoms import gradient_ct


def _random_rotation(seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def test_world_to_index_matches_simpleitk():
    img = sitk.Image([40, 50, 30], sitk.sitkInt16)
    img.SetOrigin((-12.5, 33.0, 101.2))
    img.SetSpacing((0.7, 0.9, 1.25))
    img.SetDirection(tuple(_random_rotation(3).ravel()))
    g = CTGeometry.from_sitk(img)
    rng = np.random.default_rng(4)
    I = rng.uniform(-2, 45, size=(1000, 3))
    P = g.index_to_world(I)
    ours = g.world_to_index(P)
    ref = np.array([img.TransformPhysicalPointToIndex(tuple(p)) for p in P])
    assert np.array_equal(ours, ref)
    back = g.world_to_cindex(P)
    assert np.allclose(back, I, atol=1e-9)
    assert world_to_voxel_compat(P[0], img) == tuple(ref[0])


def test_same_hu_under_any_direction_matrix():
    d = [0.3, -0.8, 0.5]
    flip = np.diag([-1.0, 1.0, -1.0])
    perm = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
    imgs = [gradient_ct(d, spacing=1.0, half=20.0),
            gradient_ct(d, spacing=1.0, half=20.0, img_direction=flip),
            gradient_ct(d, spacing=1.0, half=20.0, img_direction=perm)]
    rng = np.random.default_rng(5)
    P = rng.uniform(-15, 15, size=(500, 3))
    dn = np.asarray(d) / np.linalg.norm(d)
    expected = 10.0 * (P @ dn)
    for img in imgs:
        vol = Volume.from_sitk(img, dtype=np.float64)
        lin = vol.sample_linear(P)
        assert np.allclose(lin, expected, atol=1e-3), "trilinear is exact on a ramp"
        near = vol.sample_nearest(P)
        assert np.abs(near - expected).max() < 10.0 * np.sqrt(3) / 2 + 1e-6


def test_sample_outside_returns_fill():
    img = gradient_ct([1, 0, 0], spacing=1.0, half=5.0)
    vol = Volume.from_sitk(img)
    out = vol.sample_linear(np.array([[100.0, 0, 0]]), fill=-1.0)
    assert out[0] == -1.0
