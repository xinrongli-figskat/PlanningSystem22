"""Per-vertebra preparation and shared extraction entry for planning and export."""
from dataclasses import dataclass, replace
import hashlib
import json
import numpy as np
import SimpleITK as sitk

from . import features as F
from .params import load_params, parameter_fingerprint
from .calibration import LinearCalibration
from .anatomy.body import _aligned_binary, body_region_from_pedicles
from .anatomy.pedicle import localize_pedicles, safety_regions
from .anatomy.distance_fields import DistanceField
from .anatomy.safety import check_safety, screw_surface_points
from .landmarks import junction_offset, find_t_pb
from .trajectory import Trajectory

FEATURE_VERSION = "1.8.0"
FEATURE_COLUMNS = ("f1_entry_hu", "f2_transition_hu", "f3_tip_hu", "f4_body_hu",
                   "f5_thread_hu", "f6_cv", "f7_insert_len_mm",
                   "f8_fill_ratio", "f9_offset_deg", "f10_age")


def geometry_record(volume):
    g = volume.geom
    return {"size": g.size.tolist(), "origin": g.origin.tolist(),
            "spacing": g.spacing.tolist(), "direction": g.direction.ravel().tolist()}


def volume_fingerprint(volume):
    digest = hashlib.sha256(json.dumps(geometry_record(volume), sort_keys=True).encode())
    digest.update(str(volume.array.dtype).encode())
    for plane in volume.array:
        digest.update(np.ascontiguousarray(plane).tobytes())
    return digest.hexdigest()


@dataclass
class Anatomy:
    volume: object
    geometry: dict
    params_fingerprint: str
    reference_ct_fingerprint: str
    bone_mask: object
    bone_fingerprint: str
    phi_bone: object
    phi_canal: object
    pedicles: object
    body_region: object
    body_features: dict
    flags: list
    side: str = None
    feature_version: str = FEATURE_VERSION
    regions: object = None


def prepare_anatomy(volume, bone_mask, side=None, params=None, body_roi=None, trace=None, *, diagnostic_initial=None):
    """Prepare once per immutable CT/mask/parameter set; no global cache.

    Keep Volume, geometry, masks and Anatomy unchanged during candidate reuse.
    For changed images or masks call this again. 'side' optionally fixes L/R;
    otherwise each Plan selects its side using the localizer's LPS labels.
    """
    p = load_params() if params is None else params
    fingerprint = parameter_fingerprint(p)
    if side not in (None, "L", "R"):
        raise ValueError("side must be L or R")
    flags = []
    bone = _aligned_binary(bone_mask, volume.to_sitk(), "bone_mask", flags)
    if not np.any(sitk.GetArrayViewFromImage(bone)):
        raise ValueError("empty bone_mask")
    options = dict(p["localization"])
    if diagnostic_initial is not None:
        options["diagnostic_initial"] = diagnostic_initial
    ped = localize_pedicles(bone, volume.to_sitk(), trace=trace, **options)
    if ped.status != "ok":
        F._flag(flags, "pedicle_localization_" + ped.status.split(":")[0])
    for located in ped.sides.values():
        if located.status != "ok":
            F._flag(flags, "pedicle_%s_%s_%s" % (
                located.side_lps, located.status, located.exit_reason))
    # Use original CT-aligned bone for features, not the localizer's working grid.
    ped = replace(ped, bone_mask=bone)
    region = body_region_from_pedicles(volume, ped, p, body_roi)
    body_values = F.body_feature(volume, region, p, flags)
    padded = sitk.ConstantPad(bone, [1]*3, [1]*3, 0)
    phi_bone = DistanceField.from_mask(padded)
    phi_canal = None
    if ped.canal_mask is not None and np.any(sitk.GetArrayViewFromImage(ped.canal_mask)):
        phi_canal = DistanceField.from_mask(ped.canal_mask)
    if phi_canal is None:
        F._flag(flags, "canal_unavailable")
    from .coords import Volume
    return Anatomy(volume, geometry_record(volume), fingerprint, volume_fingerprint(volume),
                   bone, volume_fingerprint(Volume.from_sitk(bone)), phi_bone, phi_canal,
                   ped, region, body_values, flags, side,
                   regions=safety_regions(bone, ped, region))


def validate_context(volume, anatomy, params):
    if (vars(anatomy).get("feature_version") != FEATURE_VERSION
            or volume is not anatomy.volume or geometry_record(volume) != anatomy.geometry
            or parameter_fingerprint(params) != anatomy.params_fingerprint):
        raise ValueError("CT or parameters changed; call prepare_anatomy again")


def valid_plan(plan):
    return bool(np.isfinite(plan.entry).all() and np.isfinite(plan.axis).all()
                and abs(np.linalg.norm(plan.axis)-1) < 1e-6
                and np.isfinite(plan.length) and plan.length > 0
                and np.isfinite(plan.outer_diameter) and plan.outer_diameter > 0
                and (plan.inner_diameter is None or
                     (np.isfinite(plan.inner_diameter) and 0 <= plan.inner_diameter < plan.outer_diameter)))


def plan_landmarks(anatomy, plan, params, flags):
    axial = F.axis_bone_features(plan, anatomy.phi_bone, params["entry"]["step_mm"])
    if not np.isfinite(axial["t_in_mm"]):
        F._flag(flags, F.FLAG_NO_BONE_ENTRY)
    for key in ("axis_exit", "axis_reentry"):
        if axial[key]:
            F._flag(flags, key)
    side = _plan_side(anatomy, plan)
    t_pb = float("nan")
    if side is None:
        F._flag(flags, "pedicle_side_unavailable")
    elif side.junction_profile is not None and side.isthmus_center is not None and side.axis is not None:
        offset = junction_offset(side.junction_profile, **params["junction"])
        t_pb = find_t_pb(plan, side.isthmus_center, side.axis, offset)
    if side is not None and side.axis is not None and np.dot(plan.axis, side.axis) < 0:
        F._flag(flags, "axis_reversed")
    return axial, t_pb, side


def _plan_side(anatomy, plan):
    requested = plan.side or anatomy.side
    if anatomy.side is not None and plan.side and plan.side != anatomy.side:
        raise ValueError("Plan.side differs from prepared anatomy side")
    choices = [s for s in anatomy.pedicles.sides.values()
               if s.side_lps == {"L": "left", "R": "right"}.get(requested)]
    side = choices[0] if len(choices) == 1 and choices[0].status == "ok" else None
    return side


def _supported(volume, points):
    idx = volume.geom.world_to_cindex(points)
    return bool(np.all((idx >= -1e-8) & (idx <= volume.geom.size-1+1e-8)))


def geometry_checks(volume, anatomy, plan, t_in, params, flags, *, head_envelope=None):
    out = {"violations": [], "geometry_status": "indeterminate", "wall_min_clearance_mm": float("nan"),
           "canal_min_distance_mm": float("nan"), "tip_probe_phi_mm": float("nan")}
    if anatomy.phi_bone is None or anatomy.pedicles is None or not valid_plan(plan):
        F._flag(flags, "geometry_incomplete")
        return out
    if not np.isfinite(t_in):
        F._flag(flags, "geometry_no_entry")
        return out
    traj = Trajectory(plan.entry, plan.axis, plan.length, plan.outer_diameter)
    cfg = dict(params["safety"])
    cfg["entry_zone"] += t_in
    points, t = screw_surface_points(traj, cfg["axial_step"], cfg["n_ring"])
    probe = plan.entry + (plan.length+cfg["tip_margin"])*plan.axis
    if not _supported(volume, np.vstack((points, probe))):
        F._flag(flags, "geometry_out_of_bounds")
        return out
    if anatomy.phi_canal is not None and not _supported(anatomy.phi_canal.volume, points):
        F._flag(flags, "canal_out_of_bounds")
        return out
    side = _plan_side(anatomy, plan)
    width = (F.pedicle_min_width(side, "inner")
             if side and side.width_inscribed_inner is not None else float("nan"))
    regions = getattr(anatomy, "regions", None)
    if not hasattr(anatomy, "regions") and side is not None:
        regions = safety_regions(anatomy.bone_mask, anatomy.pedicles, anatomy.body_region)
    report = check_safety(traj, anatomy.phi_bone, anatomy.phi_canal, **cfg,
                          pedicle_min_width_mm=width, regions=regions,
                          side_lps=side.side_lps if side else None, head_envelope=head_envelope)
    out["wall_min_clearance_mm"] = -report.max_phi_bone_shaft
    out["tip_probe_phi_mm"] = report.tip_phi_bone
    if report.min_dist_canal is not None:
        out["canal_min_distance_mm"] = report.min_dist_canal
    out["violations"] = report.violations
    for reason in report.violations:
        F._flag(flags, "geometry_" + ("tip_probe" if reason == "tip" else reason))
    for reason in report.missing:
        F._flag(flags, "geometry_" + reason + "_unavailable")
    if report.missing or not np.isfinite([out["canal_min_distance_mm"],
                                          report.max_phi_bone_shaft, report.tip_phi_bone]).all():
        F._flag(flags, "geometry_incomplete")
    else:
        out["geometry_status"] = "pass" if report.ok else "flagged"
    return out


def extract_features(volume, anatomy, plan, params=None, calib=None, *, age=None):
    """F1-F10 and QC. F10 is optional metadata; no risk prediction is made."""
    p = load_params() if params is None else params
    validate_context(volume, anatomy, p)
    if calib is not None and not isinstance(calib, LinearCalibration):
        raise ValueError("calib must be an explicit LinearCalibration")
    flags = list(anatomy.flags)
    out = {name: float("nan") for name in FEATURE_COLUMNS}
    for key in ("t_in_mm", "t_pb_mm", "f7_first_contiguous_mm", "f6_sd_hu", "f6_mean_hu",
                "f5_coverage", "f5_bone_coverage", "f5_valid_coverage", "wall_min_clearance_mm",
                "canal_min_distance_mm", "tip_probe_phi_mm"):
        out[key] = float("nan")
    for prefix in ("f1", "f2", "f3", "f5"):
        out[prefix + "_n"] = 0
        out[prefix + "_valid_volume_mm3"] = 0.0
    out.update(f6_n_segments=0, axis_exit=False, axis_reentry=False)
    out.update(feature_version=FEATURE_VERSION, params_fingerprint=anatomy.params_fingerprint,
               calibration_fingerprint="", spacing_x_mm=float(volume.geom.spacing[0]),
               spacing_y_mm=float(volume.geom.spacing[1]), spacing_z_mm=float(volume.geom.spacing[2]),
               geometry_status="indeterminate")
    out.update(anatomy.body_features)
    if age is not None:
        if not np.isfinite(age) or age < 0:
            raise ValueError("age must be finite and nonnegative")
        out["f10_age"] = float(age)
    if not valid_plan(plan):
        F._flag(flags, "invalid_plan")
    else:
        axial, t_pb, side = plan_landmarks(anatomy, plan, p, flags)
        t_in = axial["t_in_mm"]
        out.update(F.zone_features(volume, anatomy.phi_bone, plan, t_in, t_pb, p, flags))
        out.update(F.thread_shell_feature(volume, anatomy.phi_bone, plan, t_in, p, flags))
        out.update(F.segment_variation_feature(volume, anatomy.phi_bone, plan, t_in, p, flags))
        out.update(F.geometric_features(plan, t_in, F.pedicle_min_width(side, p["f8"]["width"])
                                       if side else None, side.axis if side else None))
        out.update(axial)
        out["t_pb_mm"] = float(t_pb)
        geometry = geometry_checks(volume, anatomy, plan, t_in, p, flags)
        # The fixed CSV schema records individual violations through qc_flags.
        geometry.pop("violations")
        out.update(geometry)
    if calib is not None:
        for key in FEATURE_COLUMNS[:5]:
            out[key[:-3] + "_bmd"] = float(calib.apply(out[key]))
        out["f6_sd_bmd"] = float(calib.slope * out.get("f6_sd_hu", float("nan")))
        out["calibration_fingerprint"] = calib.fingerprint
        out["calibration"] = calib.to_dict()
        if not calib.reference_validated:
            F._flag(flags, "calibration_reference_unvalidated")
    out["qc_flags"] = ";".join(flags)
    return out


def export_region_labels(volume, anatomy, plan, path, params=None):
    from .region_export import export_region_labels as implementation
    return implementation(volume, anatomy, plan, path, params)

