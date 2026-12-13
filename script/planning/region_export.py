"""Physical CT-grid label export with overlapping regions preserved."""
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import SimpleITK as sitk

from . import features as F
from .params import load_params
from .image_io import write_mha
from .feature_pipeline import (FEATURE_VERSION, validate_context, valid_plan,
                               plan_landmarks, geometry_record)


def export_region_labels(volume, anatomy, plan, path, params=None):
    """Write a NEW directory, publishing it only after all files succeed.

    f1.mha..f6.mha are independent binary masks; regions.mha is a bit set
    (1,2,4,8,16,32), not a categorical label. f6_segments.mha numbers accepted
    F6 axial segments. Labels describe voxel-centre geometry, not the polar
    quadrature sample locations used to estimate feature means.
    """
    p = load_params() if params is None else params
    validate_context(volume, anatomy, p)
    if not valid_plan(plan):
        raise ValueError("invalid_plan cannot be exported")
    target = Path(path).resolve()
    if target.exists():
        raise FileExistsError("output directory already exists: " + str(target))
    flags = list(anatomy.flags)
    axial, t_pb, _ = plan_landmarks(anatomy, plan, p, flags)
    t_in = axial["t_in_mm"]
    bounds = F.zone_intervals(plan, t_in, t_pb, p, flags)
    edges = F.segment_bounds(plan, t_in, p)
    if len(edges) > 65536:
        raise ValueError("too many F6 segments for uint16 labels")
    d = F.core_diameter(plan, p, flags)
    packed = np.zeros(volume.array.shape, dtype=np.uint8)
    segments = np.zeros(volume.array.shape, dtype=np.uint16)
    body = sitk.GetArrayViewFromImage(anatomy.body_region.mask) > 0
    packed[body] |= 8
    radius = plan.outer_diameter/2.
    # Slice blocks bound working memory for whole CTs.
    for z0 in range(0, packed.shape[0], 4):
        z1 = min(z0+4, packed.shape[0])
        k, j, i = np.indices((z1-z0, packed.shape[1], packed.shape[2]))
        world = volume.geom.index_to_world(np.column_stack((i.ravel(), j.ravel(), k.ravel()+z0)))
        rel = world-plan.entry
        t = rel @ plan.axis
        r = np.linalg.norm(rel-t[:, None]*plan.axis, axis=1)
        phi = anatomy.phi_bone.query(world)
        block = packed[z0:z1].reshape(-1)
        bone = np.isfinite(phi) & (phi < 0)
        for index, key in enumerate(("f1", "f2", "f3")):
            if key not in bounds:
                continue
            start, end = bounds[key]
            margin = 0. if key == "f1" else p["zones"]["interior_margin_mm"]
            inside = (t >= start-1e-8) & (t <= end+1e-8) & (r <= radius+p["zones"]["radial_extra_mm"]+1e-8)
            inside &= np.isfinite(phi) & (phi < -margin)
            block[inside] |= 1 << index
        if np.isfinite(t_in):
            shell = (t >= t_in-1e-8) & (t <= plan.length+1e-8) & (r >= d/2.-1e-8) & (r <= radius+1e-8)
            block[shell & bone] |= 16
        if len(edges) > 1:
            cylinder = (t >= edges[0]-1e-8) & (t <= edges[-1]+1e-8) & (r <= radius+1e-8) & bone
            ids = np.minimum(np.searchsorted(edges, t[cylinder], side="right"), len(edges)-1)
            # Start tolerance must not create segment zero.
            ids = np.maximum(ids, 1)
            block[cylinder] |= 32
            segments[z0:z1].reshape(-1)[cylinder] = ids.astype(np.uint16)
    roi = anatomy.body_region
    info = {
        "schema_version": 1, "feature_version": FEATURE_VERSION,
        "params_fingerprint": anatomy.params_fingerprint, "parameters": p,
        "reference_ct_fingerprint": anatomy.reference_ct_fingerprint,
        "bone_fingerprint": anatomy.bone_fingerprint, "geometry": geometry_record(volume),
        "coordinate_system": "SimpleITK physical LPS, mm", "array_order": "zyx",
        "encoding": "independent_binary_and_bitmask",
        "bits": {"f1": 1, "f2": 2, "f3": 4, "f4": 8, "f5": 16, "f6": 32},
        "plan": {"entry_world": plan.entry.tolist(), "axis": plan.axis.tolist(),
                 "length_mm": plan.length, "outer_diameter_mm": plan.outer_diameter,
                 "effective_inner_diameter_mm": d, "side": plan.side or anatomy.side,
                 "level": plan.level},
        "landmarks": {"t_in_mm": float(t_in) if np.isfinite(t_in) else None,
                      "t_pb_mm": float(t_pb) if np.isfinite(t_pb) else None},
        "zone_intervals_mm": {key: list(value) for key, value in bounds.items()},
        "f6_segment_edges_mm": edges.tolist(),
        "f4": {"source": roi.source, "cortical_margin_mm": roi.cortical_margin_mm,
               "junction_points_lps_mm": roi.junction_points, "junction_status": roi.junction_status,
               "plane_origin": None if roi.plane_origin is None else roi.plane_origin.tolist(),
               "anterior_axis": None if roi.anterior_axis is None else roi.anterior_axis.tolist()},
        "qc_flags": flags,
        "note": "Voxel-centre geometric masks; numerical HU uses independent quadrature and excludes nonfinite HU."
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".regions-", dir=str(target.parent))).resolve()
    try:
        def write(array, name):
            image = sitk.GetImageFromArray(array)
            image.SetOrigin(tuple(volume.geom.origin))
            image.SetSpacing(tuple(volume.geom.spacing))
            image.SetDirection(tuple(volume.geom.direction.ravel()))
            write_mha(image, stage/name)
        write(packed, "regions.mha")
        for n in range(1, 7):
            write(((packed & (1 << (n-1))) > 0).astype(np.uint8), "f%d.mha" % n)
        write(segments, "f6_segments.mha")
        (stage/"regions.json").write_text(
            json.dumps(info, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")
        stage.rename(target)
    finally:
        if stage.exists():
            # Only remove the generated temporary sibling, never the target.
            if stage.parent != target.parent or not stage.name.startswith(".regions-"):
                raise RuntimeError("unexpected export staging path")
            shutil.rmtree(str(stage))
    return info

