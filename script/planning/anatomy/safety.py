"""Distance-based safety constraints for one trajectory (Task 4).

Three constraints are implemented now; endplate and facet constraints need a
vertebra part segmentation and are left for phase 1.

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


def check_safety(traj: Trajectory, phi_bone, phi_canal=None, entry_zone: float = 3.0,
                 wall_margin: float = 0.0, canal_margin: float = 1.0,
                 tip_margin: float = 2.0, axial_step: float = 0.5,
                 n_ring: int = 16) -> SafetyReport:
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
    return SafetyReport(len(violations) == 0, max_pb, min_c, tip_phi, violations)
