"""Synthetic test objects (no patient data)."""

from __future__ import annotations

import math

import numpy as np
import SimpleITK as sitk


def _grid(lo, hi, spacing):
    xs = np.arange(lo[0], hi[0] + 1e-9, spacing)
    ys = np.arange(lo[1], hi[1] + 1e-9, spacing)
    zs = np.arange(lo[2], hi[2] + 1e-9, spacing)
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    return X, Y, Z, (xs[0], ys[0], zs[0])


def _img(arr, origin, spacing, direction=None):
    img = sitk.GetImageFromArray(arr)
    img.SetOrigin(tuple(float(v) for v in origin))
    img.SetSpacing((spacing,) * 3)
    if direction is not None:
        img.SetDirection(tuple(np.asarray(direction, float).ravel()))
    return img


# ---------------------------------------------------------------------------
# vertebra phantom
# ---------------------------------------------------------------------------
PEDICLE_RADIUS = 3.5          # mm at the isthmus
MEDIAL_DEG = 15.0
CRANIAL_DEG = 5.0
ISTHMUS = {+1: np.array([13.0, 2.0, 0.0]), -1: np.array([-13.0, 2.0, 0.0])}
CORTEX_MM = 1.0


def pedicle_direction(sign: int) -> np.ndarray:
    """Pedicle axis pointing anteriorly (anterior = -y, as in LPS)."""
    m, c = math.radians(MEDIAL_DEG), math.radians(CRANIAL_DEG)
    return np.array([-sign * math.sin(m) * math.cos(c), -math.cos(m) * math.cos(c), math.sin(c)])


BODY_CENTER_Y = -25.0
BODY_RADIUS = 18.0


def vertebra_inside(P) -> np.ndarray:
    """Analytic definition of the vertebra phantom: True where P (..., 3) is bone."""
    P = np.asarray(P, dtype=np.float64)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    body = (X ** 2 + (Y - BODY_CENTER_Y) ** 2 <= BODY_RADIUS ** 2) & (np.abs(Z) <= 14)
    lamina = (np.abs(X) <= 20) & (Y >= 10) & (Y <= 16) & (np.abs(Z) <= 8)
    spinous = (np.abs(X) <= 3) & (Y >= 16) & (Y <= 25) & (np.abs(Z) <= 6)
    mask = body | lamina | spinous
    for sign in (+1, -1):
        d = pedicle_direction(sign)
        rel = P - ISTHMUS[sign]
        t = rel @ d
        radial = np.linalg.norm(rel - t[..., None] * d, axis=-1)
        r = np.minimum(PEDICLE_RADIUS + 0.06 * t ** 2, 7.0)
        mask |= (t >= -12) & (t <= 16) & (radial <= r)
    return mask


def pedicle_body_junction_t(sign: int) -> float:
    """Designed pedicle/body junction: distance (mm) from the isthmus, along
    the pedicle axis, at which the axis crosses the posterior wall of the
    vertebral body (the cylinder of radius BODY_RADIUS)."""
    d = pedicle_direction(sign)
    p = ISTHMUS[sign] - np.array([0.0, BODY_CENTER_Y, 0.0])
    a = d[0] ** 2 + d[1] ** 2
    b = 2 * (p[0] * d[0] + p[1] * d[1])
    c = p[0] ** 2 + p[1] ** 2 - BODY_RADIUS ** 2
    return float((-b - math.sqrt(b * b - 4 * a * c)) / (2 * a))


def vertebra_phantom(spacing: float = 0.5):
    """Body + two waisted pedicles + lamina + spinous process.

    Returns (mask_img uint8, ct_img int16).  CT: background -100 HU,
    cancellous 250 HU, a 1 mm cortical shell of 1000 HU.
    """
    X, Y, Z, origin = _grid((-35, -50, -20), (35, 26, 20), spacing)
    mask = vertebra_inside(np.stack([X, Y, Z], axis=-1))
    mask_img = _img(mask.astype(np.uint8), origin, spacing)
    # cortical shell: voxels whose depth below the surface is < CORTEX_MM
    from planning.anatomy.distance_fields import DistanceField
    depth = -DistanceField.from_mask(mask_img).volume.array
    ct = np.full(mask.shape, -100, np.int16)
    ct[mask] = 250
    ct[mask & (depth < CORTEX_MM + spacing / 2.0)] = 1000
    return mask_img, _img(ct, origin, spacing)


def sphere_mask(radius=10.0, spacing=0.5, half=20.0):
    X, Y, Z, origin = _grid((-half,) * 3, (half,) * 3, spacing)
    m = (X ** 2 + Y ** 2 + Z ** 2) <= radius ** 2
    return _img(m.astype(np.uint8), origin, spacing)


def gradient_ct(direction, slope=10.0, spacing=1.0, half=40.0, img_direction=None):
    """HU = slope * (p . direction): a linear ramp along an oblique axis."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    n = int(round(2 * half / spacing)) + 1
    if img_direction is None:
        X, Y, Z, origin = _grid((-half,) * 3, (half,) * 3, spacing)
        hu = slope * (X * d[0] + Y * d[1] + Z * d[2])
        return _img(hu.astype(np.float32), origin, spacing)
    D = np.asarray(img_direction, float).reshape(3, 3)
    idx = np.arange(n)
    K, J, I = np.meshgrid(idx, idx, idx, indexing="ij")
    origin = -D @ np.full(3, half)          # keeps the same physical box centred at 0
    W = origin[None, None, None, :] + np.stack([I, J, K], -1) * spacing @ D.T
    hu = slope * (W @ d)
    return _img(hu.astype(np.float32), origin, spacing, D)


# ---------------------------------------------------------------------------
# phase 1 phantoms
# ---------------------------------------------------------------------------
def analytic_ct(func, spacing=1.0, half=30.0, img_direction=None):
    """HU = func(world points (..., 3)) on a cube of half-width ``half``.

    With ``img_direction`` the voxel grid is rotated about the cube centre, so
    the same physical field is stored under a different scan orientation.
    """
    n = int(round(2 * half / spacing)) + 1
    D = np.eye(3) if img_direction is None else np.asarray(img_direction, float).reshape(3, 3)
    idx = np.arange(n)
    K, J, I = np.meshgrid(idx, idx, idx, indexing="ij")
    origin = -D @ np.full(3, half)
    W = origin[None, None, None, :] + np.stack([I, J, K], -1) * spacing @ D.T
    hu = np.asarray(func(W), dtype=np.float32)
    return _img(hu, origin, spacing, None if img_direction is None else D)


def oblique_cylinder_mask(radius, spacing, axis, offset=(0.0, 0.0, 0.0), half=14.0):
    """Binary mask of an infinite cylinder of ``radius`` around the line
    through ``offset`` along ``axis``.  ``spacing`` may be anisotropic (x, y, z)."""
    sp = np.broadcast_to(np.asarray(spacing, float), (3,))
    d = np.asarray(axis, float)
    d = d / np.linalg.norm(d)
    xs = [np.arange(-half, half + 1e-9, s) for s in sp]
    Z, Y, X = np.meshgrid(xs[2], xs[1], xs[0], indexing="ij")
    P = np.stack([X, Y, Z], axis=-1) - np.asarray(offset, float)
    t = P @ d
    radial = np.linalg.norm(P - t[..., None] * d, axis=-1)
    img = sitk.GetImageFromArray((radial <= radius).astype(np.uint8))
    img.SetOrigin((-half,) * 3)
    img.SetSpacing(tuple(float(s) for s in sp))
    return img


def analytic_mask(func, spacing=0.5, half=30.0):
    """uint8 mask, 1 where func(world points (..., 3)) is True; same grid as
    ``analytic_ct`` without a direction matrix."""
    n = int(round(2 * half / spacing)) + 1
    idx = np.arange(n)
    K, J, I = np.meshgrid(idx, idx, idx, indexing="ij")
    W = -half + np.stack([I, J, K], -1) * spacing
    return _img(np.asarray(func(W)).astype(np.uint8), (-half,) * 3, spacing)


def uniform_ct(value=300.0, spacing=1.0, half=30.0, img_direction=None):
    """The same HU everywhere."""
    return analytic_ct(lambda P: np.full(P.shape[:-1], float(value)), spacing, half,
                       img_direction)
