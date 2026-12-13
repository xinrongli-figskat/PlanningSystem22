"""Mesh-based trajectory evaluation without the GUI (Task 0).

``evaluate_mesh`` reproduces ``imageView_page.computeResult`` +
``calculateGraph`` step by step, using the same pyvista calls, but takes all
inputs as arguments and draws nothing.  ``mode="legacy"`` must give the same
S as the GUI (equivalence check); ``mode="axial"`` changes only the binning.

Requires pyvista / VTK (the GUI runtime has both); imported lazily.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .trajectory import (Profile, angles_to_direction, axial_profile,
                         legacy_profile, normalise_screw_points, screw_pose)


def _pv():
    import pyvista as pv  # noqa: WPS433
    return pv


def make_image_grid(sitk_image):
    """Same object the GUI keeps in ``self.image_grid``."""
    pv = _pv()
    try:
        from funcs.sitk2vtk import sitk2vtk  # GUI helper
    except Exception:  # pragma: no cover - running outside script/
        from ._sitk2vtk import sitk2vtk
    grid = pv.ImageData(sitk2vtk(sitk_image)) if hasattr(pv, "ImageData") \
        else pv.UniformGrid(sitk2vtk(sitk_image))
    grid.rename_array(grid.array_names[0], "values")
    return grid


def prepare_screw_template(screw_mesh):
    """Copy + normalise like transform_screw_to_insert_point."""
    m = screw_mesh.copy()
    m.points = normalise_screw_points(np.asarray(m.points))
    return m


@dataclass
class MeshEvaluation:
    theta_x: float
    theta_y: float
    breached: bool
    n_outside_regions: int
    n_inside_points: int
    profile: Optional[Profile]

    @property
    def sum_hu(self) -> float:
        return float("nan") if self.profile is None else self.profile.sum_hu


def screw_inside_samples(screw_template, bone_mesh, image_grid, entry, theta_x,
                         theta_y, depth, border_detection: bool = True):
    """Steps shared by all modes: pose the screw, test breach by connectivity of
    the outside part, sample HU at the in-bone screw points (nearest voxel).

    Returns (n_outside_regions, breached, points (n,3), values (n,)).
    """
    import vtk  # noqa: WPS433

    T = screw_pose(entry, theta_x, theta_y, depth)
    screw = screw_template.transform(T, inplace=False)

    sel = screw.select_enclosed_points(bone_mesh, inside_out=True, tolerance=0.001)
    outside_mask = np.asarray(sel["SelectedPoints"]).view(bool)
    outside = screw.extract_points(outside_mask, adjacent_cells=False)

    cf = vtk.vtkConnectivityFilter()
    cf.SetInputData(outside)
    cf.SetExtractionModeToAllRegions()
    cf.Update()
    n_regions = int(cf.GetNumberOfExtractedRegions())
    if n_regions > 1 and border_detection:
        return n_regions, True, np.zeros((0, 3)), np.zeros(0)

    inside = screw.extract_points(~outside_mask, adjacent_cells=False)
    result = inside.sample(image_grid, categorical=True)
    pts = np.asarray(result.points, dtype=np.float64)
    vals = np.asarray(result.point_data["values"], dtype=np.float64)
    return n_regions, False, pts, vals


def profile_from_samples(pts, vals, entry, theta_x, theta_y, depth, mode, n_bins=100):
    if mode == "legacy":
        return legacy_profile(pts, vals, depth, n_bins)
    if mode == "axial":
        a = angles_to_direction(theta_x, theta_y)
        return axial_profile(pts, vals, entry, a, depth, n_bins, t_origin="first_inside")
    raise ValueError("mode must be 'legacy' or 'axial'")


def evaluate_mesh(screw_template, bone_mesh, image_grid, entry, theta_x, theta_y,
                  depth, mode: str = "legacy", n_bins: int = 100,
                  border_detection: bool = True) -> MeshEvaluation:
    """Evaluate one (theta_x, theta_y) exactly like the GUI's automationScrew.

    screw_template: output of :func:`prepare_screw_template`.
    depth: the GUI's ``screwLength`` (effective length, mm).
    """
    n_regions, breached, pts, vals = screw_inside_samples(
        screw_template, bone_mesh, image_grid, entry, theta_x, theta_y, depth,
        border_detection)
    if breached:
        return MeshEvaluation(theta_x, theta_y, True, n_regions, 0, None)
    prof = profile_from_samples(pts, vals, entry, theta_x, theta_y, depth, mode, n_bins)
    return MeshEvaluation(theta_x, theta_y, False, n_regions, int(pts.shape[0]), prof)


def grid_search(screw_template, bone_mesh, image_grid, entry, x_range=10.0,
                y_range=10.0, step=1.0, depth=40.0, modes=("legacy", "axial"),
                center=(0.0, 0.0), n_bins=100, progress=None):
    """Headless version of automationScrew.

    Angles follow the GUI: np.arange(-X, X, step) (upper bound excluded),
    offset by ``center`` (later: the pedicle-axis angles).
    Each candidate is posed and sampled once; every requested mode is computed
    from the same samples.  Returns a list of dict rows.
    """
    xs = center[0] + np.arange(-x_range, x_range, step)
    ys = center[1] + np.arange(-y_range, y_range, step)
    rows = []
    total = len(xs) * len(ys)
    for n, tx in enumerate(xs):
        for m, ty in enumerate(ys):
            a = angles_to_direction(tx, ty)
            n_regions, breached, pts, vals = screw_inside_samples(
                screw_template, bone_mesh, image_grid, entry, tx, ty, depth)
            row = {"theta_x": float(tx), "theta_y": float(ty),
                   "ax": float(a[0]), "ay": float(a[1]), "az": float(a[2]),
                   "breached": bool(breached), "n_outside_regions": n_regions,
                   "n_inside_points": int(pts.shape[0])}
            for mode in modes:
                row["S_" + mode] = (float("nan") if breached else
                                    profile_from_samples(pts, vals, entry, tx, ty,
                                                         depth, mode, n_bins).sum_hu)
            rows.append(row)
            if progress is not None:
                progress(n * len(ys) + m + 1, total)
    return rows


def estimate_screw_diameter(points) -> float:
    """Outer diameter from the screw mesh: 2 x 98th percentile of the distance
    of the vertices to the principal axis (thread crests)."""
    P = np.asarray(points, dtype=np.float64)
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    a = vt[0]
    rel = P - c
    radial = np.linalg.norm(rel - np.outer(rel @ a, a), axis=1)
    return float(2.0 * np.percentile(radial, 98))
