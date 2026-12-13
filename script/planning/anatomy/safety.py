"""Distance-based safety constraints for one trajectory (Task 4).

The pipeline adds SI endplates, superior facet proxy and inner width.
Legacy callers without regional inputs only evaluate the original checks.

  wall  : max over shaft surface of phi_bone <= -wall_margin   (stays in bone)
  canal : min over screw surface of phi_canal >= canal_margin  (>= 1 mm from canal)
  tip   : phi_bone(e + (L + tip_margin) a) < 0                  (>= 2 mm to anterior cortex)

The shaft excludes the first ``entry_zone`` mm, where the screw has to cross
the posterior cortex anyway.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..trajectory import Trajectory, axial_frame


def screw_surface_points(traj: Trajectory, axial_step: float = 0.5, n_ring: int = 16,
                         up=(0.0, 0.0, 1.0)):
    """Points on the cylinder of radius d/2 from entry to tip; returns (P, t)."""
    c, b = axial_frame(traj.direction, up)
    r = traj.diameter / 2.0
    ts = np.arange(0.0, traj.length + 1e-9, axial_step)
    if ts[-1] < traj.length:
        ts = np.append(ts, traj.length)
    ang = np.arange(n_ring) * 2.0 * math.pi / n_ring
    ring = r * (np.cos(ang)[:, None] * c[None, :] + np.sin(ang)[:, None] * b[None, :])
    P = traj.entry[None, None, :] + ts[:, None, None] * traj.direction[None, None, :] \
        + ring[None, :, :]
    t = np.repeat(ts, n_ring)
    return P.reshape(-1, 3), t


@dataclass
class SafetyReport:
    ok: bool
    max_phi_bone_shaft: float          # mm; <= 0 means the shaft stays in bone
    min_dist_canal: Optional[float]    # mm; None if no canal field given
    tip_phi_bone: float                # mm at e + (L + tip_margin) a
    violations: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)


def check_safety(traj: Trajectory, phi_bone, phi_canal=None, entry_zone: float = 3.0,
                 wall_margin: float = 0.0, canal_margin: float = 1.0,
                 tip_margin: float = 2.0, axial_step: float = 0.5,
                 n_ring: int = 16, *, pedicle_min_width_mm=None, regions=None,
                 side_lps=None, head_envelope=None,
                 endplate_margin_mm: float = 1.0) -> SafetyReport:
    if (isinstance(endplate_margin_mm, bool) or not math.isfinite(endplate_margin_mm)
            or endplate_margin_mm < 0):
        raise ValueError("endplate_margin_mm must be finite and nonnegative")
    P, t = screw_surface_points(traj, axial_step, n_ring)
    shaft = t > entry_zone
    pb = phi_bone.query(P[shaft])
    max_pb = float(pb.max()) if pb.size else float("nan")
    violations = []
    if not (max_pb <= -wall_margin):
        violations.append("wall")
    min_c = None
    if phi_canal is not None:
        min_c = float(phi_canal.query(P).min())
        if min_c < canal_margin:
            violations.append("canal")
    tip = traj.entry + (traj.length + tip_margin) * traj.direction
    tip_phi = float(phi_bone.query(tip[None, :])[0])
    if not tip_phi < 0:
        violations.append("tip")
    missing = []
    if pedicle_min_width_mm is not None:
        if not np.isfinite(pedicle_min_width_mm) or pedicle_min_width_mm <= 0:
            missing.append("diameter")
        elif traj.diameter > pedicle_min_width_mm - 1.0:
            violations.append("diameter")
    if regions is not None:
        # Include the axis and intermediate rings across both caps and shaft.
        axis = traj.entry + t[:, None] * traj.direction
        radii = np.linspace(0, 1, int(np.ceil(traj.diameter)) + 1)
        samples = (axis[:, None] + radii[None, :, None] * (P-axis)[:, None]).reshape(-1, 3)
        xyz = regions.grid.world_to_cindex(samples)
        body = xyz[xyz[:, 1] >= regions.posterior_limit]
        i, j = np.rint(body[:, :2]).astype(int).T
        rows, cols = regions.lower.shape
        valid = (i >= 0) & (j >= 0) & (i < cols) & (j < rows)
        i, j, z = i[valid], j[valid], body[valid, 2]
        gap = np.minimum(z-regions.lower[j, i], regions.upper[j, i]-z) * regions.step
        if np.any(gap < endplate_margin_mm - 1e-8):
            violations.append("endplate")
        elif not len(gap) or not valid.all() or not np.isfinite(gap).all():
            missing.append("endplate")
        facet = regions.facets.get(side_lps)
        if (not isinstance(facet, np.ndarray) or facet.ndim != 2
                or facet.shape[1] != 3 or facet.shape[0] == 0
                or facet.dtype.kind not in "iuf" or not np.isfinite(facet).all()):
            missing.append("facet")
        else:
            # Distance from proxy voxel centres to the solid entry cylinder.
            delta = facet - traj.entry
            depth = delta @ traj.direction
            radial = np.linalg.norm(delta-depth[:, None]*traj.direction, axis=1)
            axial_gap = depth - np.clip(depth, 0, min(entry_zone, traj.length))
            distance = np.hypot(axial_gap, np.maximum(0, radial-traj.diameter/2))
            pad = math.sqrt(3)*regions.step/2
            if np.any(distance <= pad) or (head_envelope is not None and
                                           head_envelope(traj, facet, pad)):
                violations.append("facet")
    elif pedicle_min_width_mm is not None:
        missing.extend(["endplate", "facet"])
    return SafetyReport(not violations and not missing, max_pb, min_c, tip_phi, violations, missing)
