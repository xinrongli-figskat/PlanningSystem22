"""Feature extraction F1-F10 (phase 1, step 1).

The same code is used to build the training table and, later, inside the
optimiser.  This file is filled in sub-task by sub-task:

    1.3  geometric features F7, F8, F9          (here)
    1.4  thread shell F5, segment variation F6
    1.5  zone features F1, F2, F3
    1.6  vertebral body F4
    1.7  calibration, parameter fingerprint, label export, extract_features

Missing or undefined values are NaN (written as empty cells), never 0.
"""

from __future__ import annotations

import math

import numpy as np

from .params import load_params
from .screw_sampling import interp_trilinear, sample_screw_grid

NAN = float("nan")

_WIDTH_FIELDS = {"outer": "width_inscribed_outer", "inner": "width_inscribed_inner"}


def pedicle_min_width(side, which=None) -> float:
    """Minimum pedicle width (mm) used by F8, from a ``PedicleSide``.

    ``which``: "outer" = largest disk inside the bone section at the isthmus,
    "inner" = largest disk inside its cancellous part.  Defaults to
    ``f8.width`` of features_params.json.
    """
    if which is None:
        which = load_params()["f8"]["width"]
    if which not in _WIDTH_FIELDS:
        raise ValueError("f8.width must be one of %s" % sorted(_WIDTH_FIELDS))
    return float(getattr(side, _WIDTH_FIELDS[which]))


def geometric_features(plan, t_in, pedicle_width, pedicle_axis) -> dict:
    """F7, F8 and F9.

    f7_insert_len_mm  L - t_in: length of the screw axis inside bone
    f8_fill_ratio     outer diameter D / minimum pedicle width
    f9_offset_deg     angle between the screw axis and the pedicle axis,
                      taken between lines, 0..90 degrees

    ``t_in`` comes from ``landmarks.find_t_in``; ``pedicle_width`` from
    :func:`pedicle_min_width`; ``pedicle_axis`` is ``PedicleSide.axis``.
    """
    f7 = NAN
    if t_in is not None and np.isfinite(t_in) and plan.length > 0:
        f7 = float(plan.length - t_in)

    f8 = NAN
    if pedicle_width is not None and np.isfinite(pedicle_width) and pedicle_width > 0:
        f8 = float(plan.outer_diameter / pedicle_width)

    f9 = NAN
    if pedicle_axis is not None:
        d = np.asarray(pedicle_axis, dtype=np.float64).reshape(3)
        n = float(np.linalg.norm(d))
        if np.isfinite(n) and n > 1e-12:
            d = d / n
            # atan2 of |cross| and |dot| stays accurate near 0 and 90 degrees
            f9 = math.degrees(math.atan2(float(np.linalg.norm(np.cross(plan.axis, d))),
                                         abs(float(plan.axis @ d))))

    return {"f7_insert_len_mm": f7, "f8_fill_ratio": f8, "f9_offset_deg": f9}


# ---------------------------------------------------------------------------
# QC messages (written to the qc_flags column as text)
# ---------------------------------------------------------------------------
FLAG_NO_BONE_ENTRY = "螺钉轴线未进入骨内"
FLAG_INNER_DIAMETER_ESTIMATED = "内径为估算值"
FLAG_F5_FEW_POINTS = "螺纹壳骨内采样点不足"
FLAG_F6_FEW_SEGMENTS = "有效分段不足"
FLAG_F6_LOW_MEAN = "分段均值过低，F6 无意义"


def _flag(flags, text):
    if flags is not None and text not in flags:
        flags.append(text)


def core_diameter(plan, params=None, flags=None) -> float:
    """Screw core (inner) diameter d.  When the plan has none it is estimated
    as D - ``thread.core_offset_mm`` and flagged."""
    if plan.inner_diameter is not None and np.isfinite(plan.inner_diameter):
        return float(plan.inner_diameter)
    params = load_params() if params is None else params
    _flag(flags, FLAG_INNER_DIAMETER_ESTIMATED)
    return max(0.0, float(plan.outer_diameter) - float(params["thread"]["core_offset_mm"]))


def _in_bone_values(volume, phi_bone, grid):
    """HU at the grid points and the mask of points inside bone with a valid HU."""
    if grid.n_points == 0:
        return np.zeros(0), np.zeros(0, dtype=bool)
    hu = interp_trilinear(volume, grid.points)
    inside = (phi_bone.query(grid.points) < 0) & np.isfinite(hu)
    return hu, inside


# ---------------------------------------------------------------------------
# 1.4  thread shell F5 and segment variation F6
# ---------------------------------------------------------------------------
def thread_shell_feature(volume, phi_bone, plan, t_in, params=None, flags=None) -> dict:
    """F5: mean density in the thread shell d/2 <= r <= D/2, t_in <= t <= L,
    using sample-volume weights and only finite-HU sample points inside bone.

    f5_thread_hu   mean HU (NaN with fewer than ``qc.min_points`` points)
    f5_coverage    compatibility alias of f5_valid_coverage (volume fraction)
    f5_bone_coverage / f5_valid_coverage  geometric / finite-HU volume fractions
    f5_n           number of in-bone sample points
    """
    params = load_params() if params is None else params
    out = {"f5_thread_hu": NAN, "f5_coverage": NAN, "f5_n": 0,
           "f5_bone_coverage": NAN, "f5_valid_coverage": NAN,
           "f5_valid_volume_mm3": 0.0}
    if t_in is None or not np.isfinite(t_in):
        _flag(flags, FLAG_NO_BONE_ENTRY)
        return out
    d = core_diameter(plan, params, flags)
    s = params["sampling"]
    grid = sample_screw_grid(plan, plan.outer_diameter / 2.0, s["dt_mm"], s["dr_mm"],
                             r_min=d / 2.0, t_min=float(t_in))
    if grid.n_points == 0:
        _flag(flags, FLAG_F5_FEW_POINTS)
        return out
    hu = interp_trilinear(volume, grid.points)
    distance = phi_bone.query(grid.points)
    bone = np.isfinite(distance) & (distance < 0)
    inside = bone & np.isfinite(hu)
    if np.any(bone & ~np.isfinite(hu)):
        _flag(flags, "f5_invalid_or_unsupported_hu")
    n = int(inside.sum())
    out["f5_n"] = n
    total = float(grid.volume.sum())
    out["f5_bone_coverage"] = float(grid.volume[bone].sum()) / total
    out["f5_valid_volume_mm3"] = float(grid.volume[inside].sum())
    out["f5_valid_coverage"] = out["f5_valid_volume_mm3"] / total
    out["f5_coverage"] = out["f5_valid_coverage"]
    if n < int(params["qc"]["min_points"]):
        _flag(flags, FLAG_F5_FEW_POINTS)
        return out
    out["f5_thread_hu"] = float(np.average(hu[inside], weights=grid.volume[inside]))
    return out


def segment_means(volume, phi_bone, plan, t_in, params=None):
    """Mean in-bone HU of consecutive segments of ``f6.segment_mm`` along the
    screw (r <= D/2), starting at t_in.

    A shorter last piece is kept only if it is at least
    ``f6.min_last_fraction`` of a segment.  Segments with fewer than
    ``f6.min_segment_points`` in-bone points are NaN.
    Returns (t_start, t_end, mean, count) arrays, one entry per segment.
    """
    params = load_params() if params is None else params
    p6, s = params["f6"], params["sampling"]
    seg = float(p6["segment_mm"])
    empty = (np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=int))
    if t_in is None or not np.isfinite(t_in) or not seg > 0:
        return empty
    span = float(plan.length) - float(t_in)
    if not span > 0:
        return empty
    n_full = int(math.floor(span / seg + 1e-9))
    edges = segment_bounds(plan, t_in, params)
    n_seg = len(edges) - 1
    if n_seg < 1:
        return empty
    means = np.full(n_seg, np.nan)
    counts = np.zeros(n_seg, dtype=int)
    r_max = plan.outer_diameter / 2.0

    def fill(k0, k1):
        """Sample segments k0..k1-1 (equal length) with one grid."""
        grid = sample_screw_grid(plan, r_max, s["dt_mm"], s["dr_mm"],
                                 t_min=edges[k0], t_max=edges[k1])
        if grid.n_points == 0:
            return
        hu, inside = _in_bone_values(volume, phi_bone, grid)
        width = (edges[k1] - edges[k0]) / (k1 - k0)
        k = np.minimum(((grid.t - edges[k0]) / width).astype(np.int64), k1 - k0 - 1)
        cnt = np.bincount(k[inside], minlength=k1 - k0)
        tot = np.bincount(k[inside], weights=hu[inside] * grid.volume[inside], minlength=k1 - k0)
        weight = np.bincount(k[inside], weights=grid.volume[inside], minlength=k1 - k0)
        counts[k0:k1] = cnt
        ok = cnt >= int(p6["min_segment_points"])
        means[k0:k1] = np.where(ok, tot / np.maximum(weight, 1e-30), np.nan)

    if n_full > 0:
        fill(0, n_full)
    if n_seg > n_full:
        fill(n_full, n_seg)
    return np.array(edges[:-1]), np.array(edges[1:]), means, counts


def segment_variation_feature(volume, phi_bone, plan, t_in, params=None, flags=None) -> dict:
    """F6: variation of the segment means along the screw.

    f6_sd_hu       standard deviation of the segment means (population SD)
    f6_cv          f6_sd_hu / mean of the segment means; NaN (and flagged)
                   when that mean is below ``f6.min_mean_hu``
    f6_n_segments  number of segments used

    Needs at least ``f6.min_segments`` valid segments.
    """
    params = load_params() if params is None else params
    p6 = params["f6"]
    out = {"f6_cv": NAN, "f6_sd_hu": NAN, "f6_mean_hu": NAN, "f6_n_segments": 0}
    if t_in is None or not np.isfinite(t_in):
        _flag(flags, FLAG_NO_BONE_ENTRY)
        return out
    _, _, means, _ = segment_means(volume, phi_bone, plan, t_in, params)
    m = means[np.isfinite(means)]
    out["f6_n_segments"] = int(m.size)
    if m.size < int(p6["min_segments"]):
        _flag(flags, FLAG_F6_FEW_SEGMENTS)
        return out
    sd = float(m.std())
    mean = float(m.mean())
    out["f6_mean_hu"] = mean
    out["f6_sd_hu"] = sd
    if mean < float(p6["min_mean_hu"]):
        _flag(flags, FLAG_F6_LOW_MEAN)
        return out
    out["f6_cv"] = sd / mean
    return out


def axis_bone_features(plan, phi_bone, step=0.25):
    """F7: total in-bone axis length from piecewise-linear signed distances.

    Includes L explicitly even when L/step is not an integer. Sampling can miss
    gaps smaller than step; callers must retain that resolution in provenance.
    """
    empty = {"f7_insert_len_mm": NAN, "f7_first_contiguous_mm": NAN,
             "axis_exit": False, "axis_reentry": False, "t_in_mm": NAN}
    if not np.isfinite(step) or step <= 0:
        raise ValueError("axis step must be finite and positive")
    if not np.isfinite(plan.length) or plan.length <= 0:
        return empty
    t = np.append(np.arange(0., plan.length, step), plan.length)
    phi = np.asarray(phi_bone.query(plan.entry + t[:, None] * plan.axis))
    if not np.isfinite(phi).all():
        return empty
    intervals = []
    for i in range(len(t)-1):
        a, b, pa, pb = t[i], t[i+1], phi[i], phi[i+1]
        if pa >= 0 and pb >= 0:
            continue
        if pa >= 0:
            a = a + (b-a) * pa / (pa-pb)
        elif pb >= 0:
            b = a + (b-a) * pa / (pa-pb)
        if b > a:
            if intervals and abs(intervals[-1][1]-a) < 1e-9:
                intervals[-1][1] = b
            else:
                intervals.append([a, b])
    if not intervals:
        return empty
    return {"f7_insert_len_mm": float(sum(b-a for a, b in intervals)),
            "f7_first_contiguous_mm": float(intervals[0][1]-intervals[0][0]),
            "axis_exit": any(b < plan.length-1e-9 for _, b in intervals),
            "axis_reentry": len(intervals) > 1, "t_in_mm": float(intervals[0][0])}


def segment_bounds(plan, t_in, params):
    """Shared F6 segment boundaries for numerical sampling and CT label export."""
    p = params["f6"]
    seg = float(p["segment_mm"])
    if t_in is None or not np.isfinite(t_in) or not seg > 0 or plan.length <= t_in:
        return np.zeros(0)
    span = plan.length - t_in
    n = int(math.floor(span / seg + 1e-9))
    edges = [float(t_in) + k*seg for k in range(n+1)]
    remaining = span-n*seg
    if remaining > 1e-9 and remaining >= p["min_last_fraction"]*seg-1e-9:
        edges.append(float(plan.length))
    return np.array(edges)


# Lazy public facades keep the component API stable and avoid import cycles.
def prepare_anatomy(*args, **kwargs):
    from .feature_pipeline import prepare_anatomy as implementation
    return implementation(*args, **kwargs)


def extract_features(*args, **kwargs):
    from .feature_pipeline import extract_features as implementation
    return implementation(*args, **kwargs)


def export_region_labels(*args, **kwargs):
    from .feature_pipeline import export_region_labels as implementation
    return implementation(*args, **kwargs)



def body_feature(volume, region, params=None, flags=None) -> dict:
    """F4 mean HU on a prepared body mask, once per vertebra.

    Empty/undersampled regions return NaN. Voxel counts and physical volumes
    distinguish the anatomical ROI from its finite-HU subset.
    """
    import SimpleITK as sitk
    from .anatomy.body import same_image_geometry

    params = load_params() if params is None else params
    minimum = params["qc"]["min_points"]
    if not np.isfinite(minimum) or minimum < 1 or int(minimum) != minimum:
        raise ValueError("qc.min_points must be a positive integer")
    if not same_image_geometry(region.mask, volume.to_sitk()):
        raise ValueError("body region and CT geometry differ")
    for flag in region.flags:
        _flag(flags, flag)
    mask = sitk.GetArrayFromImage(region.mask) > 0
    values = volume.array[mask]
    valid = np.isfinite(values)
    if not valid.all():
        _flag(flags, "f4_invalid_hu")
    count = int(valid.sum())
    voxel_volume = float(abs(np.linalg.det(volume.geom.direction))
                         * np.prod(volume.geom.spacing))
    out = {"f4_body_hu": NAN, "f4_n": count,
           "f4_volume_mm3": float(mask.sum()) * voxel_volume,
           "f4_valid_volume_mm3": count * voxel_volume,
           "f4_source": region.source}
    if count < minimum:
        _flag(flags, "f4_few_points")
        return out
    out["f4_body_hu"] = float(values[valid].mean())
    return out


def zone_intervals(plan, t_in, t_pb, params=None, flags=None) -> dict:
    """Clipped axial intervals for F1-F3, shared by extraction and label export.

    Invalid landmarks omit only their dependent regions. Overlapping intervals
    retain their original definitions and are explicitly flagged.
    """
    params = load_params() if params is None else params
    zones = params["zones"]
    for key in ("entry_length_mm", "transition_half_width_mm"):
        if not np.isfinite(zones[key]) or zones[key] <= 0:
            raise ValueError("zones.%s must be finite and positive" % key)
    fraction = zones["tip_start_fraction"]
    if not np.isfinite(fraction) or not 0 <= fraction < 1:
        raise ValueError("zones.tip_start_fraction must be in [0, 1)")
    if (not np.isfinite(plan.length) or plan.length <= 0
            or not np.isfinite(plan.outer_diameter) or plan.outer_diameter <= 0
            or not np.isfinite(plan.entry).all()):
        _flag(flags, "invalid_plan")
        return {}

    bounds = {}
    if t_in is not None and np.isfinite(t_in) and 0 <= t_in < plan.length:
        bounds["f1"] = (float(t_in), float(t_in) + zones["entry_length_mm"])
    else:
        _flag(flags, "entry_unavailable")
    if t_pb is not None and np.isfinite(t_pb) and 0 <= t_pb <= plan.length:
        half = zones["transition_half_width_mm"]
        bounds["f2"] = (float(t_pb) - half, float(t_pb) + half)
    else:
        _flag(flags, "junction_unavailable")
    bounds["f3"] = (fraction * plan.length, plan.length)
    for name, (start, end) in bounds.items():
        clipped = (max(0.0, start), min(plan.length, end))
        if clipped != (start, end):
            _flag(flags, "region_clipped")
        bounds[name] = clipped
    intervals = sorted(bounds.values())
    for previous, current in zip(intervals, intervals[1:]):
        if current[0] < previous[1]:
            _flag(flags, "region_overlap")
    return bounds


def zone_features(volume, phi_bone, plan, t_in, t_pb, params=None, flags=None) -> dict:
    """F1 entry, F2 transition, F3 tip HU means weighted by sample volume.

    Each region reports its valid sample count and sampled valid volume in mm3.
    F2/F3 use a configurable inward bone margin. Nonfinite HU/field values are
    excluded and flagged. No safety judgement is inferred from a density mean.
    """
    params = load_params() if params is None else params
    zones, sampling = params["zones"], params["sampling"]
    for key in ("radial_extra_mm", "interior_margin_mm"):
        if not np.isfinite(zones[key]) or zones[key] < 0:
            raise ValueError("zones.%s must be finite and nonnegative" % key)
    minimum = params["qc"]["min_points"]
    if not np.isfinite(minimum) or minimum < 1 or int(minimum) != minimum:
        raise ValueError("qc.min_points must be a positive integer")
    names = {"f1": "f1_entry_hu", "f2": "f2_transition_hu", "f3": "f3_tip_hu"}
    out = {}
    for prefix, column in names.items():
        out[column] = NAN
        out[prefix + "_n"] = 0
        out[prefix + "_valid_volume_mm3"] = 0.0

    bounds = zone_intervals(plan, t_in, t_pb, params, flags)
    for prefix, (start, end) in bounds.items():
        grid = sample_screw_grid(
            plan, plan.outer_diameter / 2.0 + zones["radial_extra_mm"],
            sampling["dt_mm"], sampling["dr_mm"], t_min=start, t_max=end)
        hu = interp_trilinear(volume, grid.points)
        distance = phi_bone.query(grid.points)
        # Check spatial support separately from NaN intensities.
        indices = volume.geom.world_to_cindex(grid.points)
        supported = np.all((indices >= 0) & (indices <= volume.geom.size - 1), axis=1)
        if not supported.all():
            _flag(flags, prefix + "_ct_out_of_bounds")
        if np.any(supported & ~np.isfinite(hu)):
            _flag(flags, prefix + "_invalid_hu")
        if not np.isfinite(distance).all():
            _flag(flags, prefix + "_invalid_bone_distance")
        margin = 0.0 if prefix == "f1" else zones["interior_margin_mm"]
        valid = supported & np.isfinite(hu) & np.isfinite(distance) & (distance < -margin)
        count = int(valid.sum())
        weights = grid.volume[valid]
        out[prefix + "_n"] = count
        out[prefix + "_valid_volume_mm3"] = float(weights.sum())
        if count < minimum:
            _flag(flags, prefix + "_few_points")
            continue
        out[names[prefix]] = float(np.average(hu[valid], weights=weights))
    return out
