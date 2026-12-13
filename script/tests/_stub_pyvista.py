"""Minimal stand-in for pyvista.PolyData so the ORIGINAL ScrewController can be
executed in environments without VTK.  Only what ScrewController uses."""

import numpy as np


class PolyData:
    def __init__(self, points=None):
        self.points = np.zeros((0, 3)) if points is None else np.asarray(points, float).copy()

    def copy_from(self, other):
        self.points = np.asarray(other.points, float).copy()

    def transform(self, T, inplace=False):
        T = np.asarray(T, float)
        P = self.points @ T[:3, :3].T + T[:3, 3]
        if inplace:
            self.points = P
            return self
        return PolyData(P)
