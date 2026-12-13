import numpy as np
from planning.anatomy import pedicle
from planning.pose_recovery import transformed_endpoints, shaft_estimate
from planning.anatomy.body import body_region_from_pedicles
from planning.anatomy.pedicle import PedicleResult
from tests.test_features_body import _fixture


def test_truncated_contour_rejected():
    m = np.zeros((9,9), bool)
    m[2:6,2:6] = True
    assert not pedicle._touches_edge(m)
    m[0,3] = True
    assert pedicle._touches_edge(m)


def test_recovered_shaft_physical_pose_and_transform():
    from vtk import vtkCylinderSource, vtkTriangleFilter
    from planning.trajectory import rot_z
    cylinder = vtkCylinderSource()
    cylinder.SetRadius(2.5)
    cylinder.SetHeight(40.)
    cylinder.SetResolution(80)
    cylinder.Update()
    tri = vtkTriangleFilter()
    tri.SetInputConnection(cylinder.GetOutputPort())
    tri.Update()
    result = shaft_estimate(tri.GetOutput(), [0,1,0])
    assert np.linalg.norm(np.array(result["entry"])-[0,-20,0]) < 0.001
    assert np.linalg.norm(np.array(result["tip"])-[0,20,0]) < 0.001
    assert result["residual_rms_mm"] < 0.001
    assert abs(result["section_diameter_mm"]-5) < 0.01
    rng = np.random.RandomState(18)
    for angle in rng.uniform(-180,180,100):
        T = np.eye(4)
        T[:3,:3] = rot_z(angle)
        T[:3,3] = rng.uniform(-25,25,3)
        pts = np.array([[-1,0,2],[-1,35,2]])
        moved = transformed_endpoints(pts,T)
        assert np.max(np.abs(transformed_endpoints(moved,np.linalg.inv(T))-pts)) < 0.001
        axis = (moved[1]-moved[0])/35
        assert np.linalg.norm(axis - T[:3,1]) < 1e-8


def test_body_missing_side_auditable():
    v,b,_ = _fixture()
    region=body_region_from_pedicles(v,PedicleResult("no_pedicle_found",bone_mask=b))
    assert region.junction_status == {"left":"missing_side","right":"missing_side"}
    assert not region.junction_points


def test_two_cycle_and_continuous_convergence():
    from planning.anatomy.pedicle import _two_cycle
    a=(np.zeros(3),np.array([1.,0.,0.]))
    b=(np.array([2.,0.,0.]),np.array([0.,1.,0.]))
    assert _two_cycle([a,b]*3,0.5,0.2)
    assert not _two_cycle([a]*6,0.5,0.2)
    assert not _two_cycle([a,b,a,a,a,b],0.5,0.2)
