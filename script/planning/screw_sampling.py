"""Regular sampling in screw coordinates (phase 1, sub-task 1.1).

Sample points fill the cylinder 0 <= t <= L, r <= r_max around the screw axis.
They sit at cell centres:

* axial layers at   t = (j + 0.5) * dt
* radial rings at   r = (i + 0.5) * dr, with a number of points proportional
  to the circumference, round(2 pi r / dr)

``dt`` and ``dr`` are adjusted slightly so that they divide L and r_max
exactly.  Every point then stands for nearly the same volume (dt * dr^2), so
region means need no weights and do not depend on the CT slice thickness or
scan orientation.  The exact volume of each point is returned as well.

``planning.trajectory.cylinder_points`` (phase 0) puts points on cell borders
instead; it is kept unchanged for the phase-0 comparisons.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .params import load_params
from .trajectory import axial_frame


@dataclass
class ScrewGrid:
    points: np.ndarray     # (n, 3) world coordinates, mm
    t: np.ndarray          # (n,) axial position, 0..L
    r: np.ndarray          # (n,) radial distance from the axis
    volume: np.ndarray     # (n,) exact volume represented by each point, mm^3
    dt: float              # axial step actually used
    dr: float              # radial step actually used

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])


def _empty(dt, dr) -> ScrewGrid:
    z = np.zeros(0)
    return ScrewGrid(np.zeros((0, 3)), z, z.copy(), z.copy(), float(dt), float(dr))


def _count(extent: float, step: float) -> int:
    return max(1, int(math.floor(extent / step + 0.5)))


def sample_screw_grid(plan, r_max, dt=None, dr=None, up=(0.0, 0.0, 1.0),
                      r_min=0.0, t_min=0.0, t_max=None) -> ScrewGrid:
    """Sample points of the cylinder r <= r_max, 0 <= t <= plan.length.

    ``dt`` / ``dr`` default to ``sampling.dt_mm`` / ``sampling.dr_mm`` of
    features_params.json.  A zero length or radius gives an empty grid.

    ``r_min``, ``t_min`` and ``t_max`` restrict the region to the tube
    r_min <= r <= r_max, t_min <= t <= t_max (``t_max`` defaults to the screw
    length); the cells then divide that region exactly.
    """
    if dt is None or dr is None:
        s = load_params()["sampling"]
        dt = s["dt_mm"] if dt is None else dt
        dr = s["dr_mm"] if dr is None else dr
    dt, dr = float(dt), float(dr)
    if dt <= 0 or dr <= 0:
        raise ValueError("dt and dr must be positive")
    R, r0 = float(r_max), max(0.0, float(r_min))
    t0 = float(t_min)
    t1 = float(plan.length) if t_max is None else float(t_max)
    if not (t1 - t0 > 0 and R - r0 > 0):       # also false for NaN bounds
        return _empty(dt, dr)

    n_t = _count(t1 - t0, dt)
    n_r = _count(R - r0, dr)
    dt = (t1 - t0) / n_t
    dr = (R - r0) / n_r
    ts = t0 + (np.arange(n_t) + 0.5) * dt

    # one cross-section: rings at cell-centre radii
    us, ws, rs, areas = [], [], [], []
    for i in range(n_r):
        r = r0 + (i + 0.5) * dr
        n = max(3, int(math.floor(2 * math.pi * r / dr + 0.5)))
        ang = (np.arange(n) + (0.5 if i % 2 else 0.0)) * (2 * math.pi / n)
        us.append(r * np.cos(ang))
        ws.append(r * np.sin(ang))
        rs.append(np.full(n, r))
        areas.append(np.full(n, 2 * math.pi * r * dr / n))
    u = np.concatenate(us)
    w = np.concatenate(ws)
    r_disk = np.concatenate(rs)
    area = np.concatenate(areas)

    c, b = axial_frame(plan.axis, up)
    P = (plan.entry[None, None, :]
         + ts[:, None, None] * plan.axis[None, None, :]
         + u[None, :, None] * c[None, None, :]
         + w[None, :, None] * b[None, None, :])
    m = u.size
    return ScrewGrid(points=P.reshape(-1, 3),
                     t=np.repeat(ts, m),
                     r=np.tile(r_disk, n_t),
                     volume=np.tile(area * dt, n_t),
                     dt=dt, dr=dr)


def interp_trilinear(volume, points, fill=np.nan) -> np.ndarray:
    """Trilinear interpolation of ``volume`` (coords.Volume) at world points.

    Points outside the image get ``fill``.  Thin wrapper around
    ``Volume.sample_linear`` so that there is a single interpolation routine.
    """
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if P.shape[0] == 0:
        return np.zeros(0)
    return volume.sample_linear(P, fill)
