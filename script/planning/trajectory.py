"""Screw pose, trajectory description and HU profiles (Tasks 0 and 1).

Pose convention -- reproduces ``funcs/screwController.ScrewController``
exactly, so results can be compared one-to-one with the GUI:

* the screw template is first normalised (bounding-box centre x, y -> 0,
  minimum z -> 0), see :func:`normalise_screw_points`;
* ``screw_reset``     : R = I, t = entry point
* ``transform_x(a)``  : R <- R @ Rx(a)
* ``transform_y(b)``  : R <- R @ Rz(-b)
* ``drive_screw(d)``  : t <- t - d * R[:, 1]

Hence for the GUI sequence reset -> transform_x(tx) -> transform_y(ty) ->
drive_screw(L):

    R = Rx(tx) @ Rz(-ty),   t = entry - L * R[:, 1],   insertion direction a = -R[:, 1]

Profiles
--------
``legacy_profile`` is a numpy port of ``imageView_page.calculateGraphJIT``
(bins along the world y axis, starting at the smallest y of the in-bone
points).  ``axial_profile`` bins along the screw axis, ``t = (p - e) . a``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# rotations and pose
# ---------------------------------------------------------------------------
def rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def screw_rotation(theta_x: float, theta_y: float) -> np.ndarray:
    """Rotation produced by transform_x(theta_x) then transform_y(theta_y)."""
    return rot_x(theta_x) @ rot_z(-theta_y)


def screw_pose(entry, theta_x: float, theta_y: float, depth: float) -> np.ndarray:
    """4x4 matrix equal to ScrewController.transform_matrix after
    reset -> transform_x -> transform_y -> drive_screw(depth)."""
    R = screw_rotation(theta_x, theta_y)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(entry, dtype=np.float64) - depth * R[:, 1]
    return T


def angles_to_direction(theta_x: float, theta_y: float) -> np.ndarray:
    """Unit insertion direction a = -R[:, 1].

    Closed form: a = (-sin ty, -cos ty cos tx, -cos ty sin tx).
    """
    return -screw_rotation(theta_x, theta_y)[:, 1]


def direction_to_angles(a) -> Tuple[float, float]:
    """Inverse of :func:`angles_to_direction` (degrees).

    Lets later phases centre the angle grid on the pedicle axis instead of the
    world y axis.
    """
    a = np.asarray(a, dtype=np.float64)
    a = a / np.linalg.norm(a)
    ty = math.degrees(math.asin(max(-1.0, min(1.0, -a[0]))))
    tx = math.degrees(math.atan2(-a[2], -a[1]))
    return tx, ty


def normalise_screw_points(points: np.ndarray) -> np.ndarray:
    """Same shift as imageView_page.transform_screw_to_insert_point."""
    P = np.asarray(points, dtype=np.float64)
    lo, hi = P.min(axis=0), P.max(axis=0)
    shift = np.array([-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, -lo[2]])
    return P + shift


def transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    P = np.asarray(points, dtype=np.float64)
    return P @ T[:3, :3].T + T[:3, 3]


# ---------------------------------------------------------------------------
# trajectory description
# ---------------------------------------------------------------------------
@dataclass
class Trajectory:
    entry: np.ndarray            # entry point e (mm, world)
    direction: np.ndarray        # unit vector a, pointing into bone
    length: float                # effective length L (mm)
    diameter: float = 6.5        # screw diameter d (mm), used from phase 1 on
    theta_x: Optional[float] = None
    theta_y: Optional[float] = None

    def __post_init__(self):
        self.entry = np.asarray(self.entry, dtype=np.float64).reshape(3)
        a = np.asarray(self.direction, dtype=np.float64).reshape(3)
        self.direction = a / np.linalg.norm(a)

    @classmethod
    def from_angles(cls, entry, theta_x, theta_y, length, diameter=6.5):
        return cls(entry, angles_to_direction(theta_x, theta_y), length,
                   diameter, theta_x, theta_y)

    @property
    def tip(self) -> np.ndarray:
        return self.entry + self.length * self.direction

    def frame(self, up=(0.0, 0.0, 1.0)):
        return axial_frame(self.direction, up)


def axial_frame(a, up=(0.0, 0.0, 1.0)):
    """Orthonormal (c, b) perpendicular to a.

    c is the world 'up' (cranial, +z) projected onto the plane normal to a,
    b = a x c.  Falls back to world x if a is (almost) parallel to up.
    """
    a = np.asarray(a, dtype=np.float64)
    a = a / np.linalg.norm(a)
    up = np.asarray(up, dtype=np.float64)
    c = up - (up @ a) * a
    if np.linalg.norm(c) < 1e-6:
        up = np.array([1.0, 0.0, 0.0])
        c = up - (up @ a) * a
    c = c / np.linalg.norm(c)
    b = np.cross(a, c)
    return c, b


# ---------------------------------------------------------------------------
# profiles
# ---------------------------------------------------------------------------
@dataclass
class Profile:
    t_centers: np.ndarray        # bin centres along the binning axis (mm)
    mean_hu: np.ndarray          # mean HU per bin (NaN for empty bins in axial mode)
    counts: np.ndarray           # number of samples per bin
    sum_hu: float                # objective S = sum of bin means (empty bins count 0)
    quadrant_mean: Optional[np.ndarray] = None   # (4, n_bins)
    mode: str = "axial"
    meta: dict = field(default_factory=dict)


def legacy_profile(points, values, screw_length, n_bins: int = 100) -> Profile:
    """numpy port of imageView_page.calculateGraphJIT.

    Bins along world y from the smallest y of ``points``; bin width =
    screw_length / n_bins.  Empty bins are 0 (as in the original).  Values are
    accumulated in int32 in the original; for integer HU (the usual case) the
    result is identical.
    """
    P = np.asarray(points, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if P.shape[0] == 0:
        z = np.zeros(n_bins)
        return Profile(z.copy(), z, np.zeros(n_bins, int), 0.0, mode="legacy")
    lower = P[:, 1].min()
    k = np.floor((P[:, 1] - lower) / float(screw_length) * n_bins).astype(np.int64)
    ok = (k >= 0) & (k < n_bins)
    v_int = np.trunc(v[ok])                      # int32 accumulation in the JIT code
    sums = np.bincount(k[ok], weights=v_int, minlength=n_bins)
    cnts = np.bincount(k[ok], minlength=n_bins)
    mean = np.where(cnts > 0, sums / np.maximum(cnts, 1), 0.0)
    width = float(screw_length) / n_bins
    centres = lower + (np.arange(n_bins) + 0.5) * width
    return Profile(centres, mean, cnts, float(mean.sum()), mode="legacy",
                   meta={"lower_y": float(lower), "bin_width": width})


def axial_profile(points, values, entry, direction, length, n_bins: int = 100,
                  t_origin: str = "entry", up=(0.0, 0.0, 1.0)) -> Profile:
    """HU profile along the screw axis (Task 1).

    t = (p - e) . a.  ``t_origin="entry"`` bins [0, L] from the entry point;
    ``"first_inside"`` bins [t_min, t_min + L] (mirrors the legacy choice of
    starting at the first in-bone point, but along the axis).
    Empty bins are NaN in ``mean_hu``; ``sum_hu`` treats them as 0 so that it
    stays comparable with the legacy objective.

    Quadrants (u = cranial component, v = a x cranial):
        0: u>=0, v<0   1: u>=0, v>=0   2: u<0, v<0   3: u<0, v>=0
    """
    P = np.asarray(points, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    e = np.asarray(entry, dtype=np.float64)
    a = np.asarray(direction, dtype=np.float64)
    a = a / np.linalg.norm(a)
    width = float(length) / n_bins
    if P.shape[0] == 0:
        nan = np.full(n_bins, np.nan)
        return Profile((np.arange(n_bins) + 0.5) * width, nan, np.zeros(n_bins, int),
                       0.0, np.full((4, n_bins), np.nan), "axial")
    d = P - e
    t = d @ a
    c, b = axial_frame(a, up)
    u = d @ c
    w = d @ b
    t0 = 0.0 if t_origin == "entry" else float(t.min())
    k = np.floor((t - t0) / width).astype(np.int64)
    ok = (k >= 0) & (k < n_bins) & np.isfinite(v)
    sums = np.bincount(k[ok], weights=v[ok], minlength=n_bins)
    cnts = np.bincount(k[ok], minlength=n_bins)
    mean = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)
    q = np.where(u >= 0, 0, 2) + np.where(w >= 0, 1, 0)
    qmean = np.full((4, n_bins), np.nan)
    for qi in range(4):
        m = ok & (q == qi)
        s = np.bincount(k[m], weights=v[m], minlength=n_bins)
        n = np.bincount(k[m], minlength=n_bins)
        qmean[qi] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    centres = t0 + (np.arange(n_bins) + 0.5) * width
    return Profile(centres, mean, cnts, float(np.nansum(mean)), qmean, "axial",
                   meta={"t_origin": t0, "bin_width": width})


def cylinder_points(traj: Trajectory, radial_step: float = 0.5,
                    axial_step: float = 0.5, n_ring_min: int = 8,
                    up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Points filling the screw cylinder (radius d/2) from the entry to the tip.

    Used by the fast 'voxel' evaluation; independent of any screw mesh.
    """
    c, b = axial_frame(traj.direction, up)
    R = traj.diameter / 2.0
    ts = np.arange(0.0, traj.length + 1e-9, axial_step)
    pts = [np.zeros((1, 2))]
    for r in np.arange(radial_step, R + 1e-9, radial_step):
        n = max(n_ring_min, int(math.ceil(2 * math.pi * r / radial_step)))
        ang = np.arange(n) * 2 * math.pi / n
        pts.append(np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1))
    disk = np.concatenate(pts, axis=0)                          # (m, 2)
    P = (traj.entry[None, None, :]
         + ts[:, None, None] * traj.direction[None, None, :]
         + disk[None, :, 0:1] * c[None, None, :]
         + disk[None, :, 1:2] * b[None, None, :])
    return P.reshape(-1, 3)


def evaluate_trajectory_voxel(traj: Trajectory, ct_volume, bone_sdf, n_bins: int = 100,
                              sampling: str = "linear") -> dict:
    """Mesh-free evaluation: fill the screw cylinder with sample points, keep
    those inside bone (phi_bone < 0), read HU and build the axial profile.

    ``ct_volume``: coords.Volume of HU; ``bone_sdf``: anatomy.distance_fields
    .DistanceField.  This is the seed of the phase-1 fast mode.
    """
    P = cylinder_points(traj)
    phi = bone_sdf.query(P)
    inside = phi < 0
    Pin = P[inside]
    hu = (ct_volume.sample_linear(Pin) if sampling == "linear"
          else ct_volume.sample_nearest(Pin))
    prof = axial_profile(Pin, hu, traj.entry, traj.direction, traj.length, n_bins)
    return {"profile": prof, "sum_hu": prof.sum_hu,
            "inside_fraction": float(inside.mean()) if inside.size else 0.0,
            "n_points": int(P.shape[0])}
