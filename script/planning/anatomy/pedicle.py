"""Pedicle localisation on a single-vertebra mask (Task 3).

Idea: the pedicle is the bone bridge between the vertebral body and the
posterior elements; its cross-section is smallest at the isthmus.  Sweep
planes along the antero-posterior direction, record the cross-sectional area
on each side, take the minimum (isthmus), fit a line through the section
centroids (pedicle axis), then re-sweep perpendicular to that axis until the
axis stops moving.

Input : binary mask of ONE vertebra (SimpleITK image, any geometry), and
        optionally the CT for the cancellous (inner) width.
Output: per side -> isthmus centre, axis, widths, angles, a rule-based
        standard entry point and the maximum screw length; plus the canal
        mask, which anatomy.distance_fields turns into phi_canal.

Assumptions: the image z axis is roughly cranio-caudal (axial CT); the
vertebral foramen is closed on at least 3 axial slices; the mask contains a
single vertebra.  Failures are reported in ``status`` instead of raising.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import SimpleITK as sitk

from ..coords import CTGeometry, Volume
from .distance_fields import DistanceField
from .frames import FrameImage, orthonormal_frame, resample_to_frame


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------
@dataclass
class VertebraFrame:
    canal_center: np.ndarray
    body_center: np.ndarray
    lr: np.ndarray            # e1, points to +u
    ap: np.ndarray            # e2, points ANTERIOR (towards the body)
    si: np.ndarray            # e3, cranial
    canal_u_edges: tuple      # (u at -side edge, u at +side edge), mm
    canal_s_range: tuple      # (posterior s, anterior s), mm
    n_canal_slices: int


@dataclass
class PedicleSide:
    side: str                                  # "+u" or "-u"
    side_lps: str                              # "left"/"right" if the CT is LPS
    status: str = "not_run"
    isthmus_center: Optional[np.ndarray] = None
    axis: Optional[np.ndarray] = None          # unit, pointing into the body
    width_inscribed_outer: float = float("nan")    # mm, largest disk in bone section
    # phase 1: width_inscribed_outer = _raw + voxel-size correction;
    # _v0 is the phase-0 value (2 x largest depth in the distance field)
    width_inscribed_outer_raw: float = float("nan")
    width_inscribed_outer_v0: float = float("nan")
    width_inscribed_inner: float = float("nan")    # mm, largest disk in cancellous section
    width_transverse: float = float("nan")         # mm, along e1 (medio-lateral)
    height: float = float("nan")                   # mm, along e3 (cranio-caudal)
    area: float = float("nan")                     # mm^2 at the isthmus
    medial_angle_deg: float = float("nan")         # >0: converges towards midline
    cranial_angle_deg: float = float("nan")        # >0: tilts cranially going anterior
    entry_std: Optional[np.ndarray] = None
    length_max: float = float("nan")               # mm, to anterior cortex minus margin
    iterations: int = 0
    area_profile: Optional[np.ndarray] = None      # (n, 2): s (mm), area (mm^2)
    # phase 1: section area perpendicular to the final axis, over a longer
    # range; s is measured from isthmus_center along axis (+ = towards the body)
    junction_profile: Optional[np.ndarray] = None  # (n, 2): s (mm), area (mm^2)
    last_angle_change_deg: Optional[float] = None  # last completed axis update
    exit_reason: str = "not_run"

    def to_dict(self) -> dict:
        out = {}
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                out[k] = v.tolist()
            elif isinstance(v, float) and math.isnan(v):
                out[k] = None
            else:
                out[k] = v
        return out


@dataclass
class PedicleResult:
    status: str
    frame: Optional[VertebraFrame] = None
    sides: Dict[str, PedicleSide] = field(default_factory=dict)
    canal_mask: Optional[object] = None        # sitk.Image, world-aligned
    bone_mask: Optional[object] = None         # sitk.Image, world-aligned

    def to_dict(self) -> dict:
        fr = None
        if self.frame is not None:
            fr = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                  for k, v in self.frame.__dict__.items()}
        return {"status": self.status, "frame": fr,
                "sides": {k: s.to_dict() for k, s in self.sides.items()}}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _label2d(mask2d: np.ndarray):
    img = sitk.GetImageFromArray(mask2d.astype(np.uint8))
    lab = sitk.ConnectedComponent(img, False)          # 4-connectivity
    arr = sitk.GetArrayFromImage(lab)
    return arr, int(arr.max())


def _component_nearest(mask2d: np.ndarray, seed_rc) -> Optional[np.ndarray]:
    """Boolean mask of the connected component closest to ``seed_rc``."""
    if not mask2d.any():
        return None
    lab, n = _label2d(mask2d)
    rr, cc = np.nonzero(lab)
    d2 = (rr - seed_rc[0]) ** 2 + (cc - seed_rc[1]) ** 2
    best = lab[rr[np.argmin(d2)], cc[np.argmin(d2)]]
    return lab == best


def _largest_component(mask2d: np.ndarray) -> Optional[np.ndarray]:
    if not mask2d.any():
        return None
    lab, n = _label2d(mask2d)
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    return lab == int(np.argmax(counts))


def _inscribed_diameter(mask2d: np.ndarray, spacing: float) -> float:
    """Diameter of the largest disk inside ``mask2d`` (mm).

    For every object pixel, the distance to the nearest BACKGROUND pixel
    centre is computed; the largest such distance minus half a pixel is the
    radius of the largest inscribed disk (calibrated on digital disks,
    error <= one pixel).
    """
    if mask2d is None or not mask2d.any():
        return float("nan")
    padded = np.pad(mask2d.astype(np.uint8), 2)
    bg = sitk.GetImageFromArray((padded == 0).astype(np.uint8))
    bg.SetSpacing((spacing, spacing))
    dist = sitk.GetArrayFromImage(sitk.SignedMaurerDistanceMap(
        bg, insideIsPositive=True, squaredDistance=False, useImageSpacing=True))
    r = float(-dist[padded > 0].min()) - spacing / 2.0
    return 2.0 * r


def _median3(x: np.ndarray) -> np.ndarray:
    y = x.copy()
    for i in range(1, len(x) - 1):
        w = x[i - 1:i + 2]
        w = w[np.isfinite(w)]
        if w.size:
            y[i] = np.median(w)
    return y


def _fit_axis(points: np.ndarray, orient: np.ndarray) -> np.ndarray:
    c = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c, full_matrices=False)
    d = vt[0]
    return d if d @ orient >= 0 else -d


def _angle_deg(a, b) -> float:
    c = abs(float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))
    return math.degrees(math.acos(c))


def _mask_world_points(fimg: FrameImage) -> np.ndarray:
    kk, jj, ii = np.nonzero(fimg.array)
    return fimg.geom.index_to_world(np.stack([ii, jj, kk], axis=1).astype(np.float64))


# ---------------------------------------------------------------------------
# inscribed width on a smoothed mask (phase 1)
# ---------------------------------------------------------------------------
# A binary mask puts the bone surface on voxel faces.  Over the arcs where the
# surface is nearly parallel to a grid plane the whole facet can sit up to half
# a voxel inside the true surface, and the largest inscribed circle is stopped
# by the innermost facets.  Its diameter is therefore too small by a nearly
# constant fraction of the voxel size.  WIDTH_BIAS_VOX was measured on oblique
# cylinders (diameters 5/7/10 mm, 0.5 and 1.0 mm voxels, random orientations
# and sub-voxel offsets) with a 1-voxel Gaussian smoothing of the mask; it is
# only valid together with WIDTH_SMOOTH_SIGMA_VOX.
WIDTH_SMOOTH_SIGMA_VOX = 1.0
WIDTH_BIAS_VOX = 0.47


def smoothed_mask_volume(mask_img, sigma_vox: float = WIDTH_SMOOTH_SIGMA_VOX,
                         margin_vox: int = 8) -> Volume:
    """The mask as a float volume in [0, 1], cropped to the object and blurred
    with a Gaussian of ``sigma_vox`` voxels per axis.  Its 0.5 level is a
    smooth estimate of the bone surface."""
    arr = sitk.GetArrayFromImage(mask_img) > 0
    kk, jj, ii = np.nonzero(arr)
    if kk.size == 0:
        raise ValueError("empty mask")
    size = np.array(mask_img.GetSize())
    lo = np.maximum(np.array([ii.min(), jj.min(), kk.min()]) - margin_vox, 0)
    hi = np.minimum(np.array([ii.max(), jj.max(), kk.max()]) + margin_vox, size - 1)
    roi = sitk.RegionOfInterest(sitk.Cast(mask_img > 0, sitk.sitkFloat32),
                                [int(v) for v in hi - lo + 1], [int(v) for v in lo])
    if sigma_vox > 0:
        var = [(sigma_vox * s) ** 2 for s in roi.GetSpacing()]
        roi = sitk.DiscreteGaussian(roi, variance=var, maximumKernelWidth=33,
                                    maximumError=0.001, useImageSpacing=True)
    return Volume.from_sitk(roi)


def _level_crossings(F: np.ndarray, U: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Points (u, w) where F changes sign along the grid lines (sub-pixel)."""
    pts = []
    for A, UU, WW in ((F, U, W), (F.T, U.T, W.T)):
        a0, a1 = A[:, :-1], A[:, 1:]
        m = (a0 < 0) != (a1 < 0)
        t = a0[m] / (a0[m] - a1[m])
        pts.append(np.stack([UU[:, :-1][m] + t * (UU[:, 1:][m] - UU[:, :-1][m]),
                             WW[:, :-1][m] + t * (WW[:, 1:][m] - WW[:, :-1][m])], axis=1))
    return np.concatenate(pts, axis=0)


def _clearance(Q: np.ndarray, B: np.ndarray, chunk: int = 2000) -> np.ndarray:
    """Distance from every point of Q to the nearest point of B (2-D)."""
    out = np.empty(len(Q))
    for i in range(0, len(Q), chunk):
        q = Q[i:i + chunk]
        out[i:i + chunk] = np.sqrt(((q[:, None, :] - B[None, :, :]) ** 2).sum(-1).min(axis=1))
    return out


def inscribed_width(smooth_vol: Volume, center, axes, half: float = 12.0,
                    h: float = 0.25, diagnostics=None) -> float:
    """Diameter (mm) of the largest circle inside the bone section through
    ``center``, in the plane spanned by axes[:, 0] and axes[:, 2].

    ``smooth_vol`` comes from :func:`smoothed_mask_volume`; the section is the
    region where it exceeds 0.5 and that lies closest to ``center``.  No bias
    correction is applied here.
    """
    center = np.asarray(center, dtype=np.float64)
    e1, e3 = axes[:, 0], axes[:, 2]
    c = np.arange(-half, half + 1e-9, h)
    U, W = np.meshgrid(c, c, indexing="xy")
    P = center + U[..., None] * e1 + W[..., None] * e3
    F = 0.5 - smooth_vol.sample_linear(P.reshape(-1, 3), fill=0.0).reshape(U.shape)
    n = len(c)
    comp = _component_nearest(F < 0, (n // 2, n // 2))
    if comp is None or _touches_edge(comp):
        return float("nan")
    B = _level_crossings(F, U, W)
    if B.shape[0] < 3:
        return float("nan")
    Q = np.stack([U[comp], W[comp]], axis=1)
    cl = _clearance(Q, B)
    q0, best = Q[int(np.argmax(cl))], float(cl.max())
    for step in (h / 4.0, h / 16.0):            # refine the circle centre
        g = np.arange(-4, 5) * step
        GU, GW = np.meshgrid(g, g)
        Q2 = q0 + np.stack([GU.ravel(), GW.ravel()], axis=1)
        cl2 = _clearance(Q2, B)
        q0, best = Q2[int(np.argmax(cl2))], float(cl2.max())
    if diagnostics is not None:
        diagnostics.update(center_lps_mm=(center+q0[0]*e1+q0[1]*e3).tolist(),
                           radius_mm=best, normal=axes[:,1].tolist())
    return 2.0 * best


def in_plane_voxel_size(spacing, direction, normal) -> float:
    """RMS voxel size (mm) in the plane perpendicular to ``normal``; equals
    the voxel size for isotropic images."""
    s = np.asarray(spacing, dtype=np.float64).reshape(3)
    D = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    n = np.asarray(normal, dtype=np.float64)
    n_idx = D.T @ (n / np.linalg.norm(n))
    return float(math.sqrt(np.sum(s ** 2 * (1.0 - n_idx ** 2)) / 2.0))


# ---------------------------------------------------------------------------
# main steps
# ---------------------------------------------------------------------------
def _world_aligned(mask_img, spacing: float, margin: float = 5.0) -> FrameImage:
    """Step 1: resample the mask onto a world-aligned isotropic grid."""
    arr = sitk.GetArrayFromImage(mask_img)
    g = CTGeometry.from_sitk(mask_img)
    kk, jj, ii = np.nonzero(arr)
    if kk.size == 0:
        raise ValueError("empty mask")
    corners = g.index_to_world(np.array([[ii.min(), jj.min(), kk.min()],
                                         [ii.max(), jj.max(), kk.max()]], float))
    # all 8 corners for rotated images
    lo_i = np.array([ii.min(), jj.min(), kk.min()], float)
    hi_i = np.array([ii.max(), jj.max(), kk.max()], float)
    cube = np.array([[x, y, z] for x in (lo_i[0], hi_i[0]) for y in (lo_i[1], hi_i[1])
                     for z in (lo_i[2], hi_i[2])])
    W = g.index_to_world(cube)
    lo, hi = W.min(axis=0) - margin, W.max(axis=0) + margin
    del corners
    binm = sitk.Cast(mask_img > 0, sitk.sitkUInt8)
    return resample_to_frame(binm, (lo + hi) / 2.0, np.eye(3), hi - lo, spacing)


def _find_canal(w0: FrameImage, min_area_mm2: float):
    """Step 2: per axial slice, holes enclosed by bone; keep the largest."""
    arr = w0.array.astype(bool)
    canal = np.zeros_like(arr)
    px = w0.spacing ** 2
    n_slices = 0
    for k in range(arr.shape[0]):
        s2 = arr[k]
        if not s2.any():
            continue
        filled = sitk.GetArrayFromImage(
            sitk.BinaryFillhole(sitk.GetImageFromArray(s2.astype(np.uint8)))).astype(bool)
        holes = filled & ~s2
        if not holes.any():
            continue
        comp = _largest_component(holes)
        if comp is not None and comp.sum() * px >= min_area_mm2:
            canal[k] = comp
            n_slices += 1
    return canal, n_slices


def _vertebra_frame(w0: FrameImage, canal: np.ndarray, n_slices: int) -> VertebraFrame:
    """Step 3: canal centre, body centre, AP / LR / SI axes."""
    kk, jj, ii = np.nonzero(canal)
    Pc = w0.geom.index_to_world(np.stack([ii, jj, kk], 1).astype(float))
    c_canal = Pc.mean(axis=0)
    Pb = _mask_world_points(w0)
    c_mass = Pb.mean(axis=0)
    si = np.array([0.0, 0.0, 1.0])
    v = c_mass - c_canal
    v[2] = 0.0
    if np.linalg.norm(v) < 1e-6:
        raise ValueError("cannot determine AP direction")
    ap = v / np.linalg.norm(v)
    lr = np.cross(ap, si)
    lr /= np.linalg.norm(lr)
    du = (Pc - c_canal) @ lr
    ds = (Pc - c_canal) @ ap
    s_post, s_ant = np.percentile(ds, 2), np.percentile(ds, 98)
    # body = bone anterior to the canal
    sb = (Pb - c_canal) @ ap
    body = Pb[sb > s_ant + 2.0]
    c_body = body.mean(axis=0) if body.size else c_mass
    return VertebraFrame(c_canal, c_body, lr, ap, si,
                         (float(np.percentile(du, 2)), float(np.percentile(du, 98))),
                         (float(s_post), float(s_ant)), n_slices)


def _sweep(fimg: FrameImage, side_sign: float, seed_u: float, seed_w: float,
           u_restrict: bool, w_lim: float):
    """Areas and centroids of the seed-nearest component on every e2 plane."""
    sp = fimg.spacing
    u = fimg.coord(0)
    w = fimg.coord(2)
    s = fimg.coord(1)
    col_ok = (side_sign * u > 0) if u_restrict else np.ones_like(u, bool)
    row_ok = np.abs(w) <= w_lim
    keep = row_ok[:, None] & col_ok[None, :]
    seed_rc = (np.argmin(np.abs(w - seed_w)), np.argmin(np.abs(u - seed_u)))
    areas = np.full(len(s), np.nan)
    cents = np.full((len(s), 3), np.nan)
    comps = [None] * len(s)
    for j in range(len(s)):
        plane = fimg.array[:, j, :].astype(bool) & keep
        comp = _component_nearest(plane, seed_rc)
        if comp is None:
            continue
        rr, cc = np.nonzero(comp)
        areas[j] = comp.sum() * sp * sp
        cents[j] = fimg.geom.index_to_world(
            np.array([[cc.mean(), j, rr.mean()]], dtype=float))[0]
        comps[j] = comp
    return s, areas, cents, comps


def _isthmus_index(s, areas, s_window):
    """Return the interior minimum index or the reason no index is usable."""
    sm = _median3(areas)
    valid = np.isfinite(sm) & (s >= s_window[0]) & (s <= s_window[1])
    if valid.sum() < 5:
        return None, "insufficient_sections"
    idx = np.nonzero(valid)[0]
    j = idx[np.argmin(sm[idx])]
    if j == idx[0] or j == idx[-1]:
        return None, "minimum_at_window_edge"
    return int(j), None


def _touches_edge(mask):
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def _two_cycle(history, spacing, tol_deg):
    """Require two recurrences of distinct A/B states, in physical space."""
    def near(a, b):
        return (np.linalg.norm(a[0]-b[0]) <= spacing/2 and
                np.dot(a[1],b[1]) >= np.cos(np.deg2rad(tol_deg)))
    return (len(history) == 6 and not near(history[-1], history[-2])
            and all(near(history[k], history[k-2]) for k in range(2,6)))


def _trace(trace, side, it, frame, s, areas, comps, j, center, axis, reason):
    if trace is None:
        return
    record = dict(side=side.side_lps, iteration=it, center=center.tolist(),
                  axis=axis.tolist(), reason=reason, offsets_mm=s.tolist(),
                  areas_mm2=[float(v) if np.isfinite(v) else None for v in areas])
    if j is not None and comps[j] is not None:
        mask = comps[j]
        boundary = mask.copy()
        boundary[1:-1,1:-1] &= ~(mask[:-2,1:-1] & mask[2:,1:-1] &
                                  mask[1:-1,:-2] & mask[1:-1,2:])
        rr, cc = np.nonzero(boundary)
        record["contour"] = frame.geom.index_to_world(
            np.column_stack((cc, np.full_like(rr,j), rr))).tolist()
        record["clipped"] = _touches_edge(mask)
    trace(record)


def _axis_from_centroids(s, cents, j, half_window, orient):
    sel = np.isfinite(cents[:, 0]) & (np.abs(s - s[j]) <= half_window)
    if sel.sum() < 3:
        return None
    return _fit_axis(cents[sel], orient)


def _march(vol: Volume, p0, d, t_max, step=0.25, n_out=2):
    """Distance along d from p0 until the mask is left for n_out samples."""
    ts = np.arange(0.0, t_max, step)
    vals = vol.sample_nearest(p0[None, :] + ts[:, None] * d[None, :], fill=0) > 0
    run = 0
    last_in = 0.0
    for t, v in zip(ts, vals):
        if v:
            run = 0
            last_in = t
        else:
            run += 1
            if run >= n_out:
                break
    return last_in


def localize_pedicles(mask_img, ct_img=None, spacing: float = 0.5,
                      min_canal_area_mm2: float = 30.0, cortical_hu: float = 800.0,
                      tip_margin_mm: float = 2.0, max_iter: int = 25,
                      tol_deg: float = 0.2,
                      junction_reach_mm: float = 30.0,
                      width_smooth_sigma_vox: float = WIDTH_SMOOTH_SIGMA_VOX,
                      width_bias_vox: float = WIDTH_BIAS_VOX,
                      trace=None, *, diagnostic_initial=None, initial_support="original",
                      refinement_half_window_mm=5.0) -> PedicleResult:
    """Locate both pedicles of a single vertebra.  See module docstring."""
    if initial_support not in ("original", "area", "continuous"):
        raise ValueError("invalid initial_support")
    if not np.isfinite(refinement_half_window_mm) or refinement_half_window_mm <= 0:
        raise ValueError("invalid refinement_half_window_mm")
    try:
        w0 = _world_aligned(mask_img, spacing)
    except ValueError as exc:
        return PedicleResult(status="empty_mask:" + str(exc))
    canal, n_sl = _find_canal(w0, min_canal_area_mm2)
    bone_img = sitk.GetImageFromArray(w0.array.astype(np.uint8))
    bone_img.SetOrigin(tuple(w0.geom.origin))
    bone_img.SetSpacing(tuple(w0.geom.spacing))
    bone_img.SetDirection(tuple(w0.geom.direction.ravel()))
    canal_img = sitk.GetImageFromArray(canal.astype(np.uint8))
    canal_img.CopyInformation(bone_img)
    if n_sl < 3:
        return PedicleResult("canal_not_found", None, {}, canal_img, bone_img)
    try:
        fr = _vertebra_frame(w0, canal, n_sl)
    except ValueError as exc:
        return PedicleResult("frame_failed:" + str(exc), None, {}, canal_img, bone_img)

    bone_vol = Volume(w0.array, w0.geom)
    phi_bone = DistanceField.from_mask(bone_img)     # sub-voxel width measurement
    ct_bin = sitk.Cast(mask_img > 0, sitk.sitkUInt8)
    smooth_vol = smoothed_mask_volume(mask_img, width_smooth_sigma_vox)
    mask_spacing = mask_img.GetSpacing()
    mask_direction = mask_img.GetDirection()
    axes0 =np.stack([fr.lr, fr.ap, fr.si], axis=1)
    radius = np.linalg.norm(_mask_world_points(w0) - fr.canal_center, axis=1).max() + 2.0
    f1 = resample_to_frame(ct_bin, fr.canal_center, axes0, (2 * radius,) * 3, spacing)

    result = PedicleResult("ok", fr, {}, canal_img, bone_img)
    for sign, name in ((1.0, "+u"), (-1.0, "-u")):
        lat = sign * fr.lr
        side_lps = "left" if lat[0] > 0 else "right"
        side = PedicleSide(side=name, side_lps=side_lps)
        result.sides[name] = side

        # Diagnostic paired experiment: replace only the initial centre and axis.
        seed = (diagnostic_initial or {}).get(side_lps)
        if seed is not None:
            p = np.asarray(seed["center"], dtype=float)
            d = np.asarray(seed["axis"], dtype=float)
            if (p.shape != (3,) or d.shape != (3,) or not np.isfinite(p).all()
                    or not np.isfinite(d).all() or np.linalg.norm(d) < 1e-8):
                raise ValueError("invalid diagnostic initial geometry")
            d = d / np.linalg.norm(d)
            if trace is not None:
                trace(dict(side=side_lps, iteration=0, center=p.tolist(), axis=d.tolist(),
                           reason="reference_initial_before_refinement"))
        else:
            edge = fr.canal_u_edges[1] if sign > 0 else fr.canal_u_edges[0]
            s_win = (fr.canal_s_range[0] - 2.0, fr.canal_s_range[1] + 2.0)
            s, areas, cents, initial_comps = _sweep(f1, sign, edge + sign * 2.0, 0.0, True, 20.0)
            j, reason = _isthmus_index(s, areas, s_win)
            if j is None:
                side.status = "no_minimum_ap_sweep"
                side.exit_reason = reason
                side.area_profile = np.stack([s, areas], 1)
                continue
            if initial_support == "original":
                d = _axis_from_centroids(s, cents, j, 5.0, fr.ap)
            else:
                from .initial_support import select_support
                indices, support = select_support(s, areas, cents, j, fr.ap, initial_support == "continuous")
                if getattr(trace, "record_support", False):
                    trace(dict(side=side_lps, iteration=0, reason="initial_support", **support))
                d = _fit_axis(cents[indices], fr.ap) if indices else None
            p = cents[j].copy()
            _trace(trace, side, 0, f1, s, areas, initial_comps, j, p, fr.ap, "initial")
            if d is None:
                side.status = "axis_fit_failed"
                side.exit_reason = "initial_axis_fit_failed" if initial_support == "original" else "insufficient_initial_support"
                continue
            if getattr(trace, "record_refit", False):
                trace(dict(side=side_lps, iteration=0, reason="automatic_initial_before_refinement",
                           center=p.tolist(), axis=d.tolist()))

        # Step 6: re-sweep perpendicular to the current axis until stable.
        # Each pass removes only part of the tilt error (an oblique cut through
        # a waisted pedicle biases the centroids), so convergence is slow:
        # tight tolerance, up to 25 passes (about 0.1 s each).  Over-relaxing
        # the update was tried and diverges.
        status = "axis_not_converged"
        side.exit_reason = "iteration_limit"
        previous_turn = None
        history = []
        it = 0
        for it in range(1, max_iter + 1):
            axes = orthonormal_frame(d, fr.lr)
            f2 = resample_to_frame(ct_bin, p, axes, (30.0, 24.0, 30.0), spacing)
            s2, a2, c2, comps = _sweep(f2, 1.0, 0.0, 0.0, False, 15.0)
            j2, reason = _isthmus_index(s2, a2, (-8.0, 8.0))
            _trace(trace, side, it, f2, s2, a2, comps, j2,
                   p if j2 is None else c2[j2], d, reason or "candidate")
            if j2 is None:
                status = "no_minimum_axis_sweep"
                side.exit_reason = reason
                break
            if comps[j2] is None or _touches_edge(comps[j2]):
                status = "incomplete_section"
                side.exit_reason = "isthmus_contour_truncated"
                break
            centers = c2.copy()
            for k in np.flatnonzero(np.abs(s2 - s2[j2]) <= refinement_half_window_mm):
                if comps[k] is None or _touches_edge(comps[k]):
                    centers[k] = np.nan
            d_new = _axis_from_centroids(s2, centers, j2, refinement_half_window_mm, fr.ap)
            if d_new is None:
                status = "axis_fit_failed"
                side.exit_reason = "refined_axis_fit_failed"
                break
            change = _angle_deg(d, d_new)
            displacement = float(np.linalg.norm(c2[j2] - p))
            if getattr(trace, "record_refit", False):
                trace(dict(side=side_lps, iteration=it, reason="refit_before_damping",
                           center=c2[j2].tolist(), axis=d_new.tolist(),
                           residual_deg=change, displacement_mm=displacement))
            side.last_angle_change_deg = float(change)
            turn = d_new - d
            # A reversing correction is evidence of oscillation. Under-relax
            # the update, but test the original residual for convergence.
            reversing = previous_turn is not None and np.dot(turn, previous_turn) < 0
            if reversing:
                candidate = d + 0.5 * turn
                if np.linalg.norm(candidate) < 1e-8:
                    status = "axis_fit_failed"
                    side.exit_reason = "opposite_axis_update"
                    break
                d = candidate / np.linalg.norm(candidate)
                p = 0.5 * (p + c2[j2])
            else:
                d, p = d_new, c2[j2].copy()
            previous_turn = turn
            side.area_profile = np.stack([s2, a2], 1)
            if change < tol_deg and displacement <= spacing:
                status = "ok"
                side.exit_reason = "angle_converged"
                break
            history = (history + [(p.copy(), d.copy())])[-6:]
            if _two_cycle(history, spacing, tol_deg):
                side.exit_reason = "repeated_two_cycle"
                break
        side.iterations = it
        side.status = status
        side.axis = d
        side.isthmus_center = p
        if status != "ok":
            continue

        # Phase 1: one more sweep along the final axis over a longer range, so
        # that the pedicle/body junction can be read from the area curve.
        axes = orthonormal_frame(d, fr.lr)
        fj = resample_to_frame(ct_bin, p, axes, (30.0, 2.0 * junction_reach_mm, 30.0), spacing)
        sj, aj, _, _ = _sweep(fj, 1.0, 0.0, 0.0, False, 15.0)
        side.junction_profile = np.stack([sj, aj], 1)

        # Step 7: widths on a fine plane through the isthmus.
        fp = resample_to_frame(ct_bin, p, axes, (24.0, 0.0, 24.0), 0.25)
        plane = fp.array[:, 0, :].astype(bool)
        n = plane.shape[0]
        comp = _component_nearest(plane, (n // 2, plane.shape[1] // 2))
        if comp is None or _touches_edge(comp):
            side.status = "incomplete_section"
            side.exit_reason = "measurement_contour_truncated"
            continue
        if comp is not None:
            rr, cc = np.nonzero(comp)
            side.area = float(comp.sum() * 0.0625)
            # largest inscribed disk = 2 * max depth below the bone surface,
            # read from the interpolated distance field (less staircase bias
            # than measuring on the resampled binary plane)
            Pw = fp.geom.index_to_world(np.stack([cc, np.zeros_like(cc), rr], 1).astype(float))
            side.width_inscribed_outer_v0 = float(2.0 * max(0.0, -phi_bone.query(Pw).min()))
            # phase 1: largest circle inside the smoothed section, plus the
            # voxel-size correction (see WIDTH_BIAS_VOX)
            circle = {}
            raw = inscribed_width(smooth_vol, p, axes, diagnostics=circle)
            if not np.isfinite(raw):
                side.status = "incomplete_section"
                side.exit_reason = "smoothed_width_unavailable"
                continue
            if trace is not None:
                trace(dict(side=side.side_lps, iteration=it, reason="measured_circle",
                           center=p.tolist(), axis=d.tolist(), circle=circle))
            side.width_inscribed_outer_raw = raw
            side.width_inscribed_outer = float(
                raw + width_bias_vox * in_plane_voxel_size(mask_spacing, mask_direction, d))
            side.width_transverse = float((cc.max() - cc.min() + 1) * 0.25)
            side.height = float((rr.max() - rr.min() + 1) * 0.25)
            if ct_img is not None:
                ctf = sitk.Cast(ct_img, sitk.sitkFloat32)
                fc = resample_to_frame(ctf, p, axes, (24.0, 0.0, 24.0), 0.25,
                                       sitk.sitkLinear, -1000.0)
                canc = comp & (fc.array[:, 0, :] < cortical_hu)
                side.width_inscribed_inner = _inscribed_diameter(
                    _largest_component(canc) if canc.any() else None, 0.25)

        # Step 8: rule-based standard entry and maximum length.
        t_back = _march(bone_vol, p, -d, 60.0)
        t_fwd = _march(bone_vol, p, d, 80.0)
        side.entry_std = p - t_back * d
        side.length_max = float(t_back + t_fwd - tip_margin_mm)

        dp = d - (d @ fr.si) * fr.si
        lateral = float(dp @ lat)                       # >0 moving away from midline
        side.medial_angle_deg = float(math.degrees(math.atan2(-lateral, dp @ fr.ap)))
        side.cranial_angle_deg = float(math.degrees(math.asin(np.clip(d @ fr.si, -1, 1))))

    if all(s.status != "ok" for s in result.sides.values()):
        result.status = "no_pedicle_found"
    elif any(s.status != "ok" for s in result.sides.values()):
        result.status = "partial"
    return result


@dataclass
class SafetyRegions:
    grid: CTGeometry
    lower: np.ndarray
    upper: np.ndarray
    posterior_limit: float
    facets: dict
    step: float


def safety_regions(bone, pedicles, body):
    """Local SI column limits and per-side superior posterior bone proxies."""
    frame = pedicles.frame
    if frame is None or body is None or bone is None:
        return None
    if "bone_touches_image_boundary" in body.flags or "empty_body_region" in body.flags:
        return None
    axes = np.column_stack((frame.lr, frame.ap, frame.si))
    center = frame.canal_center
    world = _mask_world_points(Volume.from_sitk(bone))
    if not len(world):
        return None
    local = (world - center) @ axes
    step = 0.5
    extent = 2 * (np.ceil(np.max(np.abs(local), axis=0)) + 2)
    grid = resample_to_frame(bone, center, axes, extent, step)
    mask = grid.array > 0
    # Use the junction plane, not the eroded F4 ROI surface.
    if body.plane_origin is not None:
        boundary = (body.plane_origin - center) @ frame.ap
    elif getattr(body, "mask", None) is not None:
        roi = _mask_world_points(Volume.from_sitk(body.mask))
        if not len(roi):
            return None
        boundary = ((roi - center) @ frame.ap).min()
    else:
        return None
    if not np.isfinite(boundary):
        return None
    limit = (boundary - grid.coord(1)[0]) / step
    lower = mask.argmax(axis=0) - 0.5
    upper = len(mask) - 0.5 - mask[::-1].argmax(axis=0)
    lower[~mask.any(axis=0)] = np.nan
    facets = {}
    for side in pedicles.sides.values():
        if side.status != "ok" or side.isthmus_center is None:
            continue
        width, height = side.width_transverse, side.height
        if not (np.isfinite([width, height]).all() and min(width, height) > 0):
            continue
        u, v, w = (side.isthmus_center - center) @ axes
        # Heuristic only: within one transverse width of the isthmus,
        # posterior to it and above its superior rim, on the same side.
        lateral = grid.coord(0)
        ii = np.flatnonzero((abs(lateral-u) <= width) & (lateral*u > 0))
        jj = np.flatnonzero(grid.coord(1) <= v)
        kk = np.flatnonzero(grid.coord(2) >= w + height/2)
        k, j, i = np.nonzero(mask[np.ix_(kk, jj, ii)])
        if len(i):
            facets[side.side_lps] = grid.local_to_world(np.column_stack((ii[i], jj[j], kk[k])))
    return SafetyRegions(grid.geom, lower, upper, limit, facets, step)
