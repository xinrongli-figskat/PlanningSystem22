"""Recover screw centreline in the mesh's existing physical coordinate system."""
import numpy as np


def transformed_endpoints(template_endpoints, template_to_world):
    """Apply a confirmed rigid template-to-world placement (including advancement)."""
    pts = np.asarray(template_endpoints, dtype=float)
    m = np.asarray(template_to_world, dtype=float)
    if (pts.shape != (2,3) or not np.isfinite(pts).all() or np.linalg.norm(pts[1]-pts[0]) < 1e-9
            or m.shape != (4,4) or not np.isfinite(m).all()
            or not np.allclose(m[3], [0,0,0,1])
            or not np.allclose(m[:3,:3].T @ m[:3,:3], np.eye(3), atol=1e-7)
            or abs(np.linalg.det(m[:3,:3])-1.) > 1e-7):
        raise ValueError("two distinct endpoints and a proper rigid transform required")
    return pts @ m[:3,:3].T + m[:3,3]


def shaft_estimate(mesh, direction_hint):
    """Fit central shaft section centres; endpoints span the entire mesh envelope.

    Direction follows the supplied hint. Neither sign nor the axial extent
    of the implanted shaft is established by an unlabelled STL alone.
    """
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    if mesh is None or mesh.GetNumberOfPoints() < 8:
        raise ValueError("insufficient surface points")
    xyz = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)
    center = xyz.mean(axis=0)
    _, _, vt = np.linalg.svd(xyz-center, full_matrices=False)
    axis = vt[0]
    hint = np.asarray(direction_hint, dtype=float)
    if hint.shape != (3,) or not np.isfinite(hint).all() or np.linalg.norm(hint)<1e-9:
        raise ValueError("finite oriented direction hint required")
    projection = axis @ (hint/np.linalg.norm(hint))
    if abs(projection) < 0.5:
        raise ValueError("direction hint inconsistent with mesh")
    axis *= np.sign(projection)
    seed = np.eye(3)[np.argmin(abs(axis))]
    u = np.cross(axis,seed); u /= np.linalg.norm(u)
    v = np.cross(axis,u)
    proj = (xyz-center) @ axis
    centers, diameters = [], []
    for frac in np.linspace(0.2,0.8,9):
        origin = center + axis*(proj.min()+frac*np.ptp(proj))
        plane = vtk.vtkPlane()
        plane.SetOrigin(*origin); plane.SetNormal(*axis)
        cut = vtk.vtkCutter()
        cut.SetInputData(mesh); cut.SetCutFunction(plane); cut.Update()
        section = cut.GetOutput()
        if section.GetNumberOfPoints()<6:
            raise ValueError("incomplete shaft section")
        uv = (vtk_to_numpy(section.GetPoints().GetData())-origin) @ np.stack((u,v),axis=1)
        midpoint = (uv.min(axis=0)+uv.max(axis=0))/2
        centers.append(origin+midpoint[0]*u+midpoint[1]*v)
        diameters.append(np.ptp(uv,axis=0).mean())
    centers=np.array(centers)
    mid=centers.mean(axis=0)
    _,_,vt=np.linalg.svd(centers-mid,full_matrices=False)
    line=vt[0]*np.sign(vt[0]@axis)
    positions=(xyz-mid)@line
    delta=centers-mid
    residual=np.linalg.norm(delta-(delta@line)[:,None]*line,axis=1)
    return dict(entry=(mid+positions.min()*line).tolist(),tip=(mid+positions.max()*line).tolist(),
                axis=line.tolist(),length_mm=float(np.ptp(positions)),
                section_diameter_mm=float(np.median(diameters)),
                centers=centers.tolist(),residual_rms_mm=float(np.sqrt(np.mean(residual**2))),
                source="mesh_shaft_estimate",direction_confirmed=False, endpoints_confirmed=False)
