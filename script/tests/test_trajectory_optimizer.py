"""Joint search contract on the project's existing synthetic vertebra."""
import json
import math
from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from planning import trajectory_optimizer as opt
from planning.anatomy.safety import check_safety
from planning.feature_pipeline import geometry_checks
from planning.landmarks import find_t_in
from planning.params import load_params
from planning.risk_model import LassoRiskModel
from planning.trajectory import Trajectory, direction_to_angles, screw_rotation
from tests.test_features_pipeline import _context


def _model():
    return LassoRiskModel.from_json(Path(opt.__file__).with_name("lasso_model.example.json"))


def _small(**changes):
    return replace(opt.OptimizeConfig(entry_range_mm=0., angle_range_deg=0.,
                                      lengths_mm=(40.,), diameters_mm=(3., 5.5)), **changes)


def test_joint_search_baseline_filter_and_recheck():
    vol, anatomy, plan = _context()
    before = plan.entry.copy()
    model = _model()
    with patch.object(opt, "extract_features", wraps=opt.extract_features) as extract:
        result = opt.optimize_trajectory(anatomy, plan, model, _small(lengths_mm=(40., 65.)))
    counts = result.counts
    assert counts.total == 4 and counts.size_rejected == 2
    assert counts.safety_rejected == 1 and counts.safe == counts.scored == 1
    assert extract.call_count == 1 + counts.safe  # baseline plus survivors only
    assert result.empirical.geometry_status == "flagged"
    assert "diameter" in result.empirical.violations and result.risk_empirical is not None
    assert np.array_equal(plan.entry, before)
    best = result.optimized_plan
    assert best.outer_diameter == 3. and best.inner_diameter is None
    assert best.length == 40. and best.side == plan.side and best.level == plan.level
    assert abs(anatomy.phi_bone.query(best.entry)[0]) < 1e-4
    np.testing.assert_allclose(result.entry_offset_vector_mm, best.entry - before)
    assert math.isclose(result.entry_offset_mm, np.linalg.norm(best.entry - before))
    assert math.isclose(result.risk_reduction_absolute, result.risk_empirical-result.risk_optimized)
    assert math.isclose(result.risk_reduction_relative, result.risk_reduction_absolute/result.risk_empirical)
    params = load_params()
    t = find_t_in(best, anatomy.phi_bone)
    assert geometry_checks(vol, anatomy, best, t, params, [])["geometry_status"] == "pass"
    side = next(s for s in anatomy.pedicles.sides.values() if s.side_lps[0].upper() == plan.side)
    cfg = dict(params["safety"])
    cfg["entry_zone"] += t
    report = check_safety(Trajectory(best.entry, best.axis, best.length, best.outer_diameter),
                          anatomy.phi_bone, anatomy.phi_canal, **cfg, regions=anatomy.regions,
                          side_lps=side.side_lps, pedicle_min_width_mm=side.width_inscribed_inner)
    assert report.ok and not report.missing and not report.violations
    json.dumps(result.to_dict(), allow_nan=False)


def test_joint_search_bounds_projection_and_fine_stage():
    _, anatomy, plan = _context()
    cfg = _small(entry_range_mm=1., angle_range_deg=2.5, fine_radius_deg=1., diameters_mm=(3.,))
    base_x, base_y = direction_to_angles(plan.axis)
    seen = set()
    def checked(v, a, p, t, params, flags):
        if p is plan:  # The empirical entry is intentionally outside this phantom.
            return geometry_checks(v, a, p, t, params, flags)
        x, y = direction_to_angles(p.axis)
        assert abs(x-base_x) <= 2.500001 and abs(y-base_y) <= 2.500001
        np.testing.assert_allclose(p.axis, -screw_rotation(x, y)[:, 1], atol=1e-10)
        assert abs(a.phi_bone.query(p.entry)[0]) < 1e-4
        seen.add(tuple(np.round(p.entry, 5)))
        return geometry_checks(v, a, p, t, params, flags)
    with patch.object(opt, "geometry_checks", side_effect=checked):
        r = opt.optimize_trajectory(anatomy, plan, _model(), cfg)
    assert len(seen) == 9
    c = r.counts
    assert c.coarse == 9*9 and c.fine > 0 and c.total == c.coarse+c.fine
    assert c.total == c.size_rejected+c.projection_rejected+c.safety_rejected+c.safe
    assert c.scored == c.safe > 0
    x, y = direction_to_angles(r.optimized_plan.axis)
    assert np.allclose([r.delta_theta_x_deg, r.delta_theta_y_deg], [x-base_x, y-base_y])


def test_joint_search_excludes_indeterminate_and_oversize():
    _, anatomy, plan = _context()
    with patch.object(opt, "extract_features", wraps=opt.extract_features) as extract:
        r = opt.optimize_trajectory(anatomy, plan, _model(), opt.OptimizeConfig())
        assert r.counts.total == r.counts.size_rejected == 3750
        assert r.optimized_plan is None and r.grid_best is None and extract.call_count == 1
        bad = replace(anatomy, regions=replace(anatomy.regions, facets={}))
        r = opt.optimize_trajectory(bad, plan, _model(), _small())
        assert r.counts.safe == 0 and r.counts.indeterminate == 1
        assert r.optimized_plan is None and extract.call_count == 2
    assert r.risk_optimized is None and r.risk_reduction_absolute is None
    json.dumps(r.to_dict(), allow_nan=False)


def test_joint_search_retains_safe_baseline_and_real_grid_delta():
    _, anatomy, plan = _context()
    plan = replace(plan, outer_diameter=3., inner_diameter=None)
    class LengthRisk:
        def predict_proba(self, features):
            return 0. if features["f7_insert_len_mm"] < 42 else 0.75
    r = opt.optimize_trajectory(anatomy, plan, LengthRisk(), _small(lengths_mm=(45.,)))
    assert r.status == "no_improvement" and r.grid_best.risk == 0.75
    assert r.risk_empirical == r.risk_optimized == 0.0 and r.optimized_plan is plan
    assert r.risk_reduction_relative is None
    assert r.to_dict()["grid_comparison"]["risk_reduction_absolute"] == -0.75


def test_joint_search_missing_risk_and_invalid_config():
    _, anatomy, plan = _context()
    for args in (dict(entry_step_mm=0), dict(fine_step_deg=-1), dict(lengths_mm=()),
                 dict(diameters_mm=(3., 3.)), dict(angle_range_deg=float("nan"))):
        with TestCase().assertRaises(ValueError):
            opt.optimize_trajectory(anatomy, plan, _model(), _small(**args))
    r = opt.optimize_trajectory(anatomy, plan, replace(_model(), use_bmd=True), _small())
    assert r.counts.safe == 1 and r.counts.scored == 0 and r.optimized_plan is None
    assert "f1_entry_bmd" in r.empirical.risk_error and r.risk_empirical is None
    assert r.status == "no_scorable_candidate"


def test_joint_search_score_minimum_age_and_calibration():
    from planning.calibration import LinearCalibration
    _, anatomy, plan = _context()
    model = replace(_model(), use_bmd=True)
    observed = []

    class Monitor:
        def predict_proba(self, f):
            assert f["f10_age"] == 54 and f["f4_body_hu"] == anatomy.body_features["f4_body_hu"]
            assert math.isclose(f["f4_body_bmd"], 0.8*f["f4_body_hu"]+5.)
            risk = model.predict_proba(f)
            observed.append((risk, f["geometry_status"]))
            return risk

    cfg = _small(lengths_mm=(40., 45.), diameters_mm=(3., 5.5), angle_range_deg=2.5,
                 refine_top_k=1)
    r = opt.optimize_trajectory(anatomy, plan, Monitor(), cfg, LinearCalibration(0.8, 5., "test"), 54)
    assert observed[0][1] == "flagged" and all(status == "pass" for _, status in observed[1:])
    assert len(observed) == r.counts.scored+1 and r.counts.scored > 1
    assert r.risk_optimized == min(risk for risk, _ in observed[1:])
    assert r.counts.size_rejected*2 == r.counts.total


def test_joint_search_rejects_missing_width_and_failed_projection():
    _, anatomy, plan = _context()
    sides = {key: replace(side, width_inscribed_inner=float("nan"))
             for key, side in anatomy.pedicles.sides.items()}
    bad = replace(anatomy, pedicles=replace(anatomy.pedicles, sides=sides))
    r = opt.optimize_trajectory(bad, plan, _model(), _small())
    assert r.counts.size_rejected == 2 and r.width_inscribed_inner_mm is None
    assert r.selected is None and r.empirical.geometry_status == "indeterminate"
    r = opt.optimize_trajectory(anatomy, plan, _model(), _small(snap_limit_mm=0.5))
    assert r.counts.projection_rejected == 1 and r.counts.size_rejected == 1
    assert r.counts.scored == 0 and r.selected is None


def test_joint_search_pickle_and_original_mask_roundtrip():
    import tempfile
    import SimpleITK as sitk
    from tests.optimizer_phantom import make_fixture
    from tests.phantoms import vertebra_phantom
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "fixture"
        make_fixture(target)
        a, plan, kind = opt._load_case(target/"phantom.pkl", target/"pose.json", load_params())
        assert kind == "phantom" and plan.side == "R"
        original, _ = vertebra_phantom()
        np.testing.assert_array_equal(sitk.GetArrayFromImage(original), sitk.GetArrayFromImage(a.bone_mask))
        r = opt.optimize_trajectory(a, plan, _model(), _small())
        assert r.selected.geometry_status == "pass" and r.counts.safe == 1
        assert r.risk_empirical is not None and r.empirical.geometry_status == "flagged"
        pose = json.loads((target/"pose.json").read_text(encoding="utf8"))
        pose["reference_ct_fingerprint"] = "wrong"
        (target/"pose.json").write_text(json.dumps(pose), encoding="utf8")
        with TestCase().assertRaisesRegex(ValueError, "pose_ct_mismatch"):
            opt._load_case(target/"phantom.pkl", target/"pose.json", load_params())


def test_optimizer_mesh_oblique_ct_grid():
    import SimpleITK as sitk
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    from planning.anatomy.voxelize import mesh_to_mask
    from planning.coords import CTGeometry
    image = sitk.Image([16, 15, 14], sitk.sitkUInt8)
    image.SetOrigin((-8., 4., 9.))
    image.SetSpacing((0.7, 0.9, 1.4))
    image.SetDirection(tuple(screw_rotation(13., 21.).ravel()))
    source = vtk.vtkCubeSource()
    source.SetBounds(1.5, 6.5, 2.5, 9.5, 3.5, 7.5)
    source.Update()
    mesh = source.GetOutput()
    coords = vtk_to_numpy(mesh.GetPoints().GetData())
    coords[:] = CTGeometry.from_sitk(image).index_to_world(coords)
    mesh.GetPoints().Modified()
    saved = coords.copy()
    mask = mesh_to_mask(mesh, reference=image)
    truth = np.zeros((14, 15, 16), dtype=np.uint8)
    truth[4:8, 3:10, 2:7] = 1
    np.testing.assert_array_equal(sitk.GetArrayFromImage(mask), truth)
    np.testing.assert_array_equal(coords, saved)
    assert mask.GetDirection() == image.GetDirection()
