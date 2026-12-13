"""Closed surface mesh -> binary mask (SimpleITK image), world or CT grid.

Needs VTK. The mesh is in physical coordinates. By default the output
is an isotropic world-aligned grid. Supply a reference image to rasterize
directly on its voxel centers, including for oblique scans.

The mesh must be closed (watertight).  Run funcs/biomechanics/fea_mesh/
stl_repair first if needed.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk


def mesh_to_mask(mesh, spacing: float = 0.5, margin: float = 5.0, *, reference=None):
    import vtk  # noqa: WPS433
    from vtk.util import numpy_support  # noqa: WPS433

    if reference is None:
        poly = mesh
        b = np.asarray(poly.GetBounds(), dtype=float)
        lo = b[0::2] - margin
        hi = b[1::2] + margin
        dims = np.ceil((hi - lo) / spacing).astype(int) + 1
    else:
        from ..coords import CTGeometry
        geom = CTGeometry.from_sitk(reference)
        # VTK's stencil is axis aligned. Transform a copy into CT index space.
        points = vtk.vtkPoints()
        xyz = numpy_support.vtk_to_numpy(mesh.GetPoints().GetData())
        points.SetData(numpy_support.numpy_to_vtk(geom.world_to_cindex(xyz), deep=True))
        poly = vtk.vtkPolyData()
        poly.ShallowCopy(mesh)
        poly.SetPoints(points)
        lo, spacing, dims = np.zeros(3), 1., geom.size

    white = vtk.vtkImageData()
    white.SetOrigin(*lo)
    white.SetSpacing(spacing, spacing, spacing)
    white.SetDimensions(*[int(d) for d in dims])
    white.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    white.GetPointData().GetScalars().Fill(1)

    stencil_src = vtk.vtkPolyDataToImageStencil()
    stencil_src.SetInputData(poly)
    stencil_src.SetOutputOrigin(*lo)
    stencil_src.SetOutputSpacing(spacing, spacing, spacing)
    stencil_src.SetOutputWholeExtent(white.GetExtent())
    stencil_src.Update()

    stencil = vtk.vtkImageStencil()
    stencil.SetInputData(white)
    stencil.SetStencilConnection(stencil_src.GetOutputPort())
    stencil.ReverseStencilOff()
    stencil.SetBackgroundValue(0)
    stencil.Update()

    out = stencil.GetOutput()
    arr = numpy_support.vtk_to_numpy(out.GetPointData().GetScalars())
    arr = arr.reshape(int(dims[2]), int(dims[1]), int(dims[0]))   # z, y, x
    img = sitk.GetImageFromArray(arr.astype(np.uint8))
    img.SetOrigin(tuple(lo))
    img.SetSpacing((spacing,) * 3)
    if reference is not None:
        img.CopyInformation(reference)
    return img


def largest_component_mesh(mesh):
    """Keep the largest connected surface (one vertebra) - pyvista helper."""
    return mesh.connectivity(largest=True) if hasattr(mesh, "connectivity") else mesh


def component_nearest_point(mesh, point):
    """Keep only the connected surface closest to ``point`` (e.g. the vertebra
    that contains the entry point when the STL holds several vertebrae).
    Uses plain VTK so it does not depend on the pyvista version."""
    import vtk  # noqa: WPS433
    f = vtk.vtkPolyDataConnectivityFilter()
    f.SetInputData(mesh)
    f.SetExtractionModeToClosestPointRegion()
    f.SetClosestPoint(*[float(v) for v in point])
    f.Update()
    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(f.GetOutputPort())
    clean.Update()
    out = clean.GetOutput()
    try:
        import pyvista as pv  # noqa: WPS433
        return pv.wrap(out)
    except Exception:  # pragma: no cover
        return out
