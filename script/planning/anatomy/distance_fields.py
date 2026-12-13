"""Signed distance fields (Task 4).

phi(x) < 0 inside the structure, > 0 outside, |phi| = distance (mm) to its
surface.  Built once per vertebra from a binary mask with SimpleITK's
Maurer transform, then queried with trilinear interpolation, so checking a
thousand screw-surface points costs milliseconds.

Typical use::

    ped = localize_pedicles(mask_img, ct_img)
    phi_bone = DistanceField.from_mask(ped.bone_mask)
    phi_canal = DistanceField.from_mask(ped.canal_mask)
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk

from ..coords import CTGeometry, Volume

FAR = 1.0e3   # value returned outside the grid: "far outside"


class DistanceField:
    def __init__(self, volume: Volume):
        self.volume = volume

    @classmethod
    def from_mask(cls, mask_img) -> "DistanceField":
        """phi = -(distance to nearest background voxel centre) inside,
        +(distance to nearest object voxel centre) outside.

        With this convention the zero crossing of the trilinear interpolant
        lies half-way between the last object and first background voxel,
        i.e. on the voxel faces; error vs. the true surface <= ~half a voxel.
        (A plain SignedMaurerDistanceMap measures inside distances to the
        boundary voxels and underestimates depth by up to ~1 voxel.)
        """
        binm = sitk.Cast(mask_img > 0, sitk.sitkUInt8)
        obj = sitk.GetArrayFromImage(binm).astype(bool)
        if not obj.any():
            raise ValueError("empty mask")
        kw = dict(squaredDistance=False, useImageSpacing=True)
        to_obj = sitk.GetArrayFromImage(
            sitk.SignedMaurerDistanceMap(binm, insideIsPositive=False, **kw))
        bg = sitk.Cast(binm == 0, sitk.sitkUInt8)
        bg.CopyInformation(binm)
        to_bg = sitk.GetArrayFromImage(
            sitk.SignedMaurerDistanceMap(bg, insideIsPositive=True, **kw))
        phi = np.where(obj, to_bg, to_obj).astype(np.float32)   # to_bg < 0 on obj
        return cls(Volume(phi, CTGeometry.from_sitk(binm)))

    def query(self, P) -> np.ndarray:
        """Signed distance at points P (n, 3); FAR outside the grid."""
        return self.volume.sample_linear(P, fill=FAR)

    def inside(self, P) -> np.ndarray:
        return self.query(P) < 0
