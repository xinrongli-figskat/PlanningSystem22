"""Plan: one screw placement (phase 1).

The lightweight object shared by the optimiser (which creates thousands of
them) and the pose-entry tool of step 3.  All lengths are in mm, in the world
(SimpleITK physical) coordinates of the pre-operative CT.

Screw coordinates: origin at the entry point ``e``, unit axis ``a`` pointing to
the tip.  For any point p:  t = (p - e) . a,   r = |p - e - t a|.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Plan:
    entry: np.ndarray                        # entry point e
    axis: np.ndarray                         # unit vector a, towards the tip
    length: float                            # L
    outer_diameter: float                    # D (thread major diameter)
    inner_diameter: Optional[float] = None   # d (core diameter); None = unknown
    level: str = ""                          # e.g. "L4"
    side: str = ""                           # "L" or "R"

    def __post_init__(self):
        self.entry = np.asarray(self.entry, dtype=np.float64).reshape(3)
        a = np.asarray(self.axis, dtype=np.float64).reshape(3)
        n = float(np.linalg.norm(a))
        if not np.isfinite(n) or n < 1e-12:
            raise ValueError("Plan.axis must be a non-zero vector")
        self.axis = a / n
        self.length = float(self.length)
        self.outer_diameter = float(self.outer_diameter)
        if self.inner_diameter is not None:
            self.inner_diameter = float(self.inner_diameter)

    @classmethod
    def from_trajectory(cls, traj, inner_diameter=None, level="", side="") -> "Plan":
        """Build from a ``planning.trajectory.Trajectory``."""
        return cls(traj.entry, traj.direction, traj.length, traj.diameter,
                   inner_diameter, level, side)

    @property
    def tip(self) -> np.ndarray:
        return self.entry + self.length * self.axis
