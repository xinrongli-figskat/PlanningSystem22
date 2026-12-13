"""Resampling an image into an arbitrary orthonormal frame.

A frame is (center, axes) where ``axes`` is a 3x3 matrix whose COLUMNS are
the unit vectors (e1, e2, e3) in world coordinates.  The resampled numpy
array is indexed [k, j, i] = [e3, e2, e1], i.e. slicing ``arr[:, j, :]``
gives the plane perpendicular to e2 at position j.  This is what turns
"cut the vertebra perpendicular to the AP axis / the pedicle axis" into plain
array slicing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk

from ..coords import CTGeometry


@dataclass
class FrameImage:
    array: np.ndarray          # [k(e3), j(e2), i(e1)]
    geom: CTGeometry           # geometry of the resampled image
    center: np.ndarray
    axes: np.ndarray           # columns e1, e2, e3
    spacing: float

    def local_to_world(self, ijk) -> np.ndarray:
        return self.geom.index_to_world(np.asarray(ijk, dtype=np.float64))

    def coord(self, axis: int) -> np.ndarray:
        """Signed distance (mm) of each index along ``axis`` from the center."""
        n = self.array.shape[2 - axis]
        return (np.arange(n) - (n - 1) / 2.0) * self.spacing


def orthonormal_frame(e2, hint_e1) -> np.ndarray:
    """Right-handed frame with e2 given and e1 as close as possible to hint."""
    e2 = np.asarray(e2, dtype=np.float64)
    e2 = e2 / np.linalg.norm(e2)
    h = np.asarray(hint_e1, dtype=np.float64)
    e1 = h - (h @ e2) * e2
    if np.linalg.norm(e1) < 1e-6:
        raise ValueError("hint_e1 is parallel to e2")
    e1 = e1 / np.linalg.norm(e1)
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3], axis=1)


def resample_to_frame(img, center, axes, extent_mm, spacing=0.5,
                      interpolator=sitk.sitkNearestNeighbor, default=0) -> FrameImage:
    """Resample ``img`` on a grid centred at ``center`` aligned with ``axes``.

    extent_mm: full side lengths (L1, L2, L3) along e1, e2, e3.
    """
    axes = np.asarray(axes, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    ext = np.asarray(extent_mm, dtype=np.float64).reshape(3)
    size = np.maximum(np.round(ext / spacing).astype(int) + 1, 1)
    origin = center - axes @ ((size - 1) / 2.0 * spacing)
    ref = sitk.Image([int(s) for s in size], img.GetPixelID())
    ref.SetOrigin(tuple(origin))
    ref.SetSpacing((spacing,) * 3)
    ref.SetDirection(tuple(axes.ravel()))
    out = sitk.Resample(img, ref, sitk.Transform(), interpolator, default, img.GetPixelID())
    return FrameImage(sitk.GetArrayFromImage(out), CTGeometry.from_sitk(out),
                      center, axes, float(spacing))
