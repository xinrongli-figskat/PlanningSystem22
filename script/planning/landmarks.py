"""Axial landmarks of a screw path (phase 1, sub-task 1.2).

t_in  bone entry: first position along the screw axis where the axis is
      inside bone (phi_bone < 0).
t_pb  pedicle/body junction: the place anterior to the isthmus where the
      pedicle cross-section area rises fastest (``junction.method`` =
      "max_slope"; the original "area_factor" rule is kept as an option),
      projected onto the screw axis.

All tunable numbers come from features_params.json.
"""

from __future__ import annotations

import numpy as np

from .anatomy.distance_fields import FAR
from .params import load_params

NAN = float("nan")


def find_t_in(plan, phi_bone, step=None) -> float:
    """Axial position (mm from the entry point) where the screw axis enters bone.

    The axis is sampled every ``step`` mm (default ``entry.step_mm``); the
    crossing of phi_bone from >= 0 to < 0 is refined by linear interpolation.

    Returns 0.0 if the entry point is already inside bone, NaN if the axis
    never enters bone within the screw length.
    """
    if step is None:
        step = load_params()["entry"]["step_mm"]
    step = float(step)
    if step <= 0:
        raise ValueError("step must be positive")
    L = float(plan.length)
    if not L > 0:
        return NAN
    ts = np.arange(0.0, L + 1e-9, step)
    phi = np.asarray(phi_bone.query(plan.entry[None, :] + ts[:, None] * plan.axis[None, :]),
                     dtype=np.float64)
    if phi[0] < 0:
        return 0.0
    neg = np.nonzero(phi < 0)[0]
    if neg.size == 0:
        return NAN
    i = int(neg[0])
    p0, p1 = phi[i - 1], phi[i]
    if p0 >= FAR / 2.0:                 # previous sample was outside the grid
        return float(ts[i])
    return float(ts[i - 1] + (ts[i] - ts[i - 1]) * p0 / (p0 - p1))


def _median3(x: np.ndarray) -> np.ndarray:
    y = x.copy()
    for i in range(1, len(x) - 1):
        w = x[i - 1:i + 2]
        w = w[np.isfinite(w)]
        if w.size:
            y[i] = np.median(w)
    return y


JUNCTION_METHODS = ("max_slope", "area_factor")


def junction_offset(profile, method=None, area_factor=None, isthmus_window_mm=None,
                    search_max_mm=None, slope_window_mm=None) -> float:
    """Distance (mm) from the isthmus centre, along the pedicle axis towards
    the body, of the pedicle/body junction.

    ``profile`` is ``PedicleSide.junction_profile``: columns s (mm, 0 at the
    isthmus centre, + towards the body) and area (mm^2).  The isthmus is the
    smallest (3-point median) area within ``isthmus_window_mm`` of s = 0; the
    junction is searched from there up to ``search_max_mm`` further anterior.

    method "max_slope" (default, decided 2026-11-16): where the area rises
        fastest (slope measured over ``slope_window_mm``), i.e. where the
        pedicle merges into the body.  Independent of how much the pedicle
        itself widens.
    method "area_factor" (the original rule): where the area first reaches
        ``area_factor`` times the isthmus area.

    Unset arguments come from the ``junction`` section of features_params.json.
    Returns NaN when no junction is found.
    """
    j = load_params()["junction"]
    method = j["method"] if method is None else method
    area_factor = j["area_factor"] if area_factor is None else area_factor
    isthmus_window_mm = j["isthmus_window_mm"] if isthmus_window_mm is None else isthmus_window_mm
    search_max_mm = j["search_max_mm"] if search_max_mm is None else search_max_mm
    slope_window_mm = j["slope_window_mm"] if slope_window_mm is None else slope_window_mm
    if method not in JUNCTION_METHODS:
        raise ValueError("junction method must be one of %s" % (JUNCTION_METHODS,))
    if profile is None:
        return NAN
    prof = np.asarray(profile, dtype=np.float64)
    if prof.ndim != 2 or prof.shape[0] < 3:
        return NAN
    s = prof[:, 0]
    area = _median3(prof[:, 1])
    ok = np.isfinite(area)
    s, area = s[ok], area[ok]
    near = np.abs(s) <= float(isthmus_window_mm)
    if not near.any():
        return NAN
    j0 = int(np.nonzero(near)[0][np.argmin(area[near])])
    end = int(np.searchsorted(s, s[j0] + float(search_max_mm), side="right"))   # exclusive
    if end - j0 < 2:
        return NAN

    if method == "max_slope":
        # Slope over a baseline of slope_window_mm, not between neighbouring
        # samples: when the section first touches the body the connected
        # component jumps in a single step, which is not the junction itself.
        seg_s, seg_a = s[j0:end], area[j0:end]
        ds = float(np.median(np.diff(seg_s)))
        k = max(1, int(round(float(slope_window_mm) / ds)))
        if len(seg_s) <= k:
            return NAN
        slope = (seg_a[k:] - seg_a[:-k]) / (seg_s[k:] - seg_s[:-k])
        i = int(np.argmax(slope))
        if not slope[i] > 0:
            return NAN
        return float(0.5 * (seg_s[i] + seg_s[i + k]))

    target = float(area_factor) * area[j0]
    for i in range(j0 + 1, end):
        if area[i] >= target:
            a0, a1 = area[i - 1], area[i]
            if a1 <= a0:
                return float(s[i])
            return float(s[i - 1] + (s[i] - s[i - 1]) * (target - a0) / (a1 - a0))
    return NAN


def find_t_pb(plan, isthmus_center, pedicle_axis, s_pb) -> float:
    """Junction position on the screw axis: the junction point
    ``isthmus_center + s_pb * pedicle_axis`` projected onto the screw axis.

    May lie outside [0, L]; the caller flags that case.
    """
    if s_pb is None or not np.isfinite(s_pb):
        return NAN
    d = np.asarray(pedicle_axis, dtype=np.float64)
    d = d / np.linalg.norm(d)
    junction = np.asarray(isthmus_center, dtype=np.float64) + float(s_pb) * d
    return float((junction - plan.entry) @ plan.axis)
