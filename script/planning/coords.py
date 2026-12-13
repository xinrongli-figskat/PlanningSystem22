"""Physical <-> voxel-index conversion and volume sampling (Task 2).

Convention (same as SimpleITK / ITK):

    world = origin + D @ (index * spacing)
    index = D^-1 @ (world - origin) / spacing

``index`` is ordered (i, j, k) = (x, y, z), while the numpy array returned by
``sitk.GetArrayFromImage`` is ordered (z, y, x); always read ``arr[k, j, i]``.

This module is the single place where that conversion happens.  It replaces
``funcs/ai/utils.world_to_voxel`` (which ignored the direction matrix and used
``int()`` truncation) and the private helpers in
``funcs/biomechanics/hu_mechanical_score.py``.
"""

from __future__ import annotations

import numpy as np

try:  # SimpleITK is optional for the pure-numpy parts
    import SimpleITK as sitk
except Exception:  # pragma: no cover
    sitk = None


def _as_points(P) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64)
    if P.ndim == 1:
        P = P.reshape(1, 3)
    if P.shape[-1] != 3:
        raise ValueError("points must have shape (n, 3)")
    return P


class CTGeometry:
    """Image geometry: origin, spacing, 3x3 direction and size (x, y, z)."""

    def __init__(self, origin, spacing, direction=None, size=None):
        self.origin = np.asarray(origin, dtype=np.float64).reshape(3)
        self.spacing = np.asarray(spacing, dtype=np.float64).reshape(3)
        if direction is None:
            direction = np.eye(3)
        self.direction = np.asarray(direction, dtype=np.float64).reshape(3, 3)
        self.size = None if size is None else np.asarray(size, dtype=int).reshape(3)
        # M maps (world - origin) to continuous index in one matrix product.
        self._M = np.linalg.inv(self.direction) / self.spacing[:, None]
        self._A = self.direction * self.spacing[None, :]  # index -> world offset

    # -- constructors -----------------------------------------------------
    @classmethod
    def from_sitk(cls, img) -> "CTGeometry":
        return cls(img.GetOrigin(), img.GetSpacing(), img.GetDirection(), img.GetSize())

    # -- conversions --------------------------------------------------------
    def world_to_cindex(self, P) -> np.ndarray:
        """Continuous index (i, j, k); use for interpolation."""
        P = _as_points(P)
        return (P - self.origin) @ self._M.T

    def world_to_index(self, P) -> np.ndarray:
        """Nearest-voxel integer index (i, j, k); matches
        ``TransformPhysicalPointToIndex`` (ITK rounds half up: floor(c+0.5))."""
        c = self.world_to_cindex(P)
        return np.floor(c + 0.5).astype(np.int64)

    def index_to_world(self, I) -> np.ndarray:
        I = _as_points(I)
        return self.origin + I @ self._A.T

    def in_bounds(self, I) -> np.ndarray:
        if self.size is None:
            raise ValueError("size unknown")
        I = np.asarray(I)
        return np.all((I >= 0) & (I < self.size[None, :]), axis=1)


class Volume:
    """A numpy array (z, y, x) plus its geometry, with vectorised sampling."""

    def __init__(self, array: np.ndarray, geometry: CTGeometry):
        array = np.asarray(array)
        if array.ndim != 3:
            raise ValueError("array must be 3-D (z, y, x)")
        self.array = array
        self.geom = geometry
        if geometry.size is None:
            geometry.size = np.array(array.shape[::-1])
        elif tuple(geometry.size) != tuple(array.shape[::-1]):
            raise ValueError("geometry size does not match array shape")

    @classmethod
    def from_sitk(cls, img, dtype=None) -> "Volume":
        arr = sitk.GetArrayFromImage(img)
        if dtype is not None:
            arr = arr.astype(dtype)
        return cls(arr, CTGeometry.from_sitk(img))

    def to_sitk(self):
        img = sitk.GetImageFromArray(self.array)
        img.SetOrigin(tuple(self.geom.origin))
        img.SetSpacing(tuple(self.geom.spacing))
        img.SetDirection(tuple(self.geom.direction.ravel()))
        return img

    # -- sampling -----------------------------------------------------------
    def sample_nearest(self, P, fill=np.nan) -> np.ndarray:
        I = self.geom.world_to_index(P)
        ok = self.geom.in_bounds(I)
        out = np.full(I.shape[0], fill, dtype=np.float64)
        if np.any(ok):
            Ii = I[ok]
            out[ok] = self.array[Ii[:, 2], Ii[:, 1], Ii[:, 0]]
        return out

    def sample_linear(self, P, fill=np.nan) -> np.ndarray:
        """Trilinear interpolation; points outside the volume get ``fill``."""
        c = self.geom.world_to_cindex(P)
        n = self.geom.size
        i0 = np.floor(c).astype(np.int64)
        f = c - i0
        ok = np.all((i0 >= 0) & (i0 + 1 < n[None, :]), axis=1)
        # points lying exactly on the last voxel plane are still valid
        edge = np.all((c >= 0) & (c <= (n - 1)[None, :]), axis=1) & ~ok
        out = np.full(c.shape[0], fill, dtype=np.float64)
        if np.any(edge):
            out[edge] = self.sample_nearest(_as_points(P)[edge], fill)
        if not np.any(ok):
            return out
        i0 = i0[ok]
        f = f[ok]
        a = self.array
        x0, y0, z0 = i0[:, 0], i0[:, 1], i0[:, 2]
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        c000 = a[z0, y0, x0]
        c100 = a[z0, y0, x0 + 1]
        c010 = a[z0, y0 + 1, x0]
        c110 = a[z0, y0 + 1, x0 + 1]
        c001 = a[z0 + 1, y0, x0]
        c101 = a[z0 + 1, y0, x0 + 1]
        c011 = a[z0 + 1, y0 + 1, x0]
        c111 = a[z0 + 1, y0 + 1, x0 + 1]
        c00 = c000 * (1 - fx) + c100 * fx
        c10 = c010 * (1 - fx) + c110 * fx
        c01 = c001 * (1 - fx) + c101 * fx
        c11 = c011 * (1 - fx) + c111 * fx
        c0 = c00 * (1 - fy) + c10 * fy
        c1 = c01 * (1 - fy) + c11 * fy
        out[ok] = c0 * (1 - fz) + c1 * fz
        return out


def world_to_voxel_compat(point, sitk_image):
    """Drop-in replacement for ``funcs/ai/utils.world_to_voxel``.

    Returns the nearest voxel index (i, j, k) as a tuple of ints, now taking
    the direction matrix into account and rounding instead of truncating.
    """
    g = CTGeometry.from_sitk(sitk_image)
    return tuple(int(v) for v in g.world_to_index(point)[0])
