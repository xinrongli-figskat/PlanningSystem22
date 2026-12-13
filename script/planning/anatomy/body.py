"""F4 body region preparation on the reference CT's physical grid.

Boundary checks follow the architecture review in docs/github_architecture_review.md.
Implementation uses this project's geometry and signed-distance convention.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import SimpleITK as sitk

from ..landmarks import junction_offset
from ..params import load_params
from .distance_fields import DistanceField


@dataclass
class BodyRegion:
    mask: object                         # sitk uint8, same physical grid as CT
    source: str
    cortical_margin_mm: float
    plane_origin: Optional[np.ndarray] = None
    anterior_axis: Optional[np.ndarray] = None
    flags: List[str] = field(default_factory=list)
    junction_points: dict = field(default_factory=dict)
    junction_status: dict = field(default_factory=dict)


def same_image_geometry(first, second) -> bool:
    return (first.GetSize() == second.GetSize()
            and all(np.allclose(getattr(first, key)(), getattr(second, key)(),
                                atol=1e-6, rtol=0)
                    for key in ("GetOrigin", "GetSpacing", "GetDirection")))


def _aligned_binary(mask, reference, name, flags):
    """Nearest-neighbour alignment of a known physical-space binary region."""
    if mask is None or mask.GetDimension() != 3 or mask.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(name + " must be a scalar 3D image")
    if not np.isfinite(sitk.GetArrayViewFromImage(mask)).all():
        raise ValueError(name + " contains nonfinite values")
    binary = sitk.Cast(mask > 0, sitk.sitkUInt8)
    if same_image_geometry(binary, reference):
        return binary
    aligned = sitk.Resample(binary, reference, sitk.Transform(3, sitk.sitkIdentity),
                           sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    if np.any(sitk.GetArrayViewFromImage(binary)) and not np.any(sitk.GetArrayViewFromImage(aligned)):
        raise ValueError(name + " has no foreground overlap with the CT grid")
    flags.append(name + "_resampled")
    return aligned


def prepare_body_region(volume, bone_mask, junction_points=None, anterior_axis=None,
                        body_roi=None, params=None) -> BodyRegion:
    """Prepare F4 once per vertebra; no screw pose is required.

    Plane rule: normal is the anterior axis, origin is the mean of the two
    junction points. Keep the anterior half-space. A supplied manual body ROI
    replaces this plane selection and is intersected with bone. In both cases
    remove voxels whose depth in the ORIGINAL bone is <= cortical_margin_mm.
    The manual ROI describes the body extent, before cortical removal.
    """
    params = load_params() if params is None else params
    margin = float(params["f4"]["cortical_margin_mm"])
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("f4.cortical_margin_mm must be finite and nonnegative")
    reference = volume.to_sitk()
    flags = []
    bone = _aligned_binary(bone_mask, reference, "bone_mask", flags)
    data = sitk.GetArrayFromImage(bone) > 0
    output = sitk.Image(reference.GetSize(), sitk.sitkUInt8)
    output.CopyInformation(reference)
    source = "manual_body_roi" if body_roi is not None else "junction_plane"
    result = BodyRegion(output, source, margin, flags=flags)
    if not data.any():
        flags.append("empty_bone_mask")
        return result
    if (data[0].any() or data[-1].any() or data[:, 0].any() or data[:, -1].any()
            or data[:, :, 0].any() or data[:, :, -1].any()):
        flags.append("bone_touches_image_boundary")

    if body_roi is not None:
        selected = sitk.GetArrayFromImage(
            _aligned_binary(body_roi, reference, "body_roi", flags)) > 0
        selected &= data
    else:
        points = np.asarray(junction_points, dtype=float)
        axis = np.asarray(anterior_axis, dtype=float)
        if points.shape != (2, 3) or not np.isfinite(points).all():
            flags.append("body_junction_unavailable")
            return result
        if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-12:
            flags.append("body_axis_unavailable")
            return result
        result.plane_origin = points.mean(axis=0)
        result.anterior_axis = axis / np.linalg.norm(axis)
        k, j, i = np.nonzero(data)
        world = volume.geom.index_to_world(np.column_stack((i, j, k)))
        anterior = (world - result.plane_origin) @ result.anterior_axis >= 0
        selected = np.zeros(data.shape, dtype=bool)
        selected[k[anterior], j[anterior], i[anterior]] = True

    # Padding defines the image-edge surface even for a full foreground image.
    # The boundary flag above exposes possible truncation of patient anatomy.
    padded = sitk.ConstantPad(bone, [1, 1, 1], [1, 1, 1], 0)
    phi = DistanceField.from_mask(padded).volume.array[1:-1, 1:-1, 1:-1]
    selected &= phi < -margin
    result.mask = sitk.GetImageFromArray(selected.astype(np.uint8))
    result.mask.CopyInformation(reference)
    if not selected.any():
        flags.append("empty_body_region")
    return result


def body_region_from_pedicles(volume, pedicles, params=None, body_roi=None) -> BodyRegion:
    """Adapter from the existing PedicleResult, retaining its physical frame."""
    params = load_params() if params is None else params
    points = {}
    status = {"left": "missing_side", "right": "missing_side"}
    axis = None if pedicles.frame is None else pedicles.frame.ap
    for side in pedicles.sides.values():
        name = side.side_lps
        if name not in status:
            continue
        if status[name] != "missing_side":
            points.pop(name, None)
            status[name] = "ambiguous_side"
            continue
        status[name] = side.exit_reason if side.status != "ok" else "junction_unavailable"
        if (side.status != "ok" or side.junction_profile is None
                or side.isthmus_center is None or side.axis is None):
            continue
        offset = junction_offset(side.junction_profile, **params["junction"])
        direction = np.asarray(side.axis, dtype=float)
        norm = np.linalg.norm(direction)
        if not np.isfinite(offset) or not np.isfinite(norm) or norm < 1e-12:
            continue
        point = np.asarray(side.isthmus_center) + offset * direction / norm
        if np.isfinite(point).all():
            points[name] = point.tolist()
            status[name] = "ok"
    region = prepare_body_region(volume, pedicles.bone_mask, list(points.values()), axis, body_roi, params)
    region.junction_points = points
    region.junction_status = status
    return region
