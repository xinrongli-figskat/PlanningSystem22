"""Checks for GUI pose round trips and batch outcome/denominator semantics."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from planning.plan import Plan
from planning.trajectory import angles_to_direction

path = Path(__file__).resolve().parents[2] / "verify_trajectory_optimization.py"
spec = importlib.util.spec_from_file_location("verify_trajectory_optimization", path)
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


def test_control_point_is_shaft_start_after_drive():
    import pyvista as pv
    from funcs.screwController import ScrewController
    local = pv.Cylinder(center=(1., 3., 2.75), radius=2.75, height=45., direction=(0, -1, 0))
    con = ScrewController(local, [4., 5., 6.], None)
    con.place_shaft([6., 7., 8.], -8., 12.)
    con.drive_screw(3.)
    plan = con.current_plan("L2", "R")
    axis = angles_to_direction(-8., 12.)
    np.testing.assert_allclose(plan.axis, axis, atol=1e-6)
    np.testing.assert_allclose(plan.entry, [6., 7., 8.] + 3.*axis, atol=1e-5)
    np.testing.assert_allclose([plan.length, plan.outer_diameter], [45., 5.5], atol=1e-5)


def test_parameterized_screw_roundtrip_both_sides():
    from funcs.screwController import ScrewController
    for side, angle in [("L", 11.25), ("R", -13.5)]:
        p = Plan([2., 4., 8.], angles_to_direction(-5., angle), 47.5, 3.25, level="T12", side=side)
        con = ScrewController.schematic(p, None)
        q = con.current_plan(p.level, side)
        np.testing.assert_allclose(q.tip, p.tip, atol=1e-8)
        assert q.outer_diameter == p.outer_diameter
        along = (con.screwModel.points-p.entry) @ p.axis
        np.testing.assert_allclose([along.min(), along.max()], [0, 47.5], atol=1e-5)


def pair(case, before, after, outcome="new_plan"):
    return dict(case_id=case, status="grid_selected" if outcome=="new_plan" else "no_improvement",
                outcome=outcome, empirical_risk=before, optimized_risk=after, optimized_safety="pass",
                delta_p=before-after, optimization_seconds=2.)


def test_paired_patient_weight_and_denominators():
    rows = [pair("A", .5, .3), pair("A", .8, .8, "retained"), pair("B", .6, .3),
            dict(status="no_safe_candidate", outcome="no_plan", empirical_risk=.9, optimization_seconds=6.),
            dict(status="error", outcome="error")]
    s = validation.summarize(rows, .5)
    assert s["paired_screws"] == 3 and s["without_output"] == 2
    assert s["no_plan"] == s["errors"] == s["retained_empirical"] == 1
    assert s["new_plan_pass"]["denominator"] == 2
    assert s["hard_constraint_pass"]["denominator"] == 3
    assert s["safe_output_coverage"]["rate"] == .6
    assert s["high_risk_downgrade"]["rate"] == 2/3 and s["high_risk_without_pair"] == 1
    assert s["mean_optimization_seconds"] == 3
    test = s["paired_test"]
    assert test["patients"] == 2 and test["p_value"] == .5
    np.testing.assert_allclose([test["mean_patient_delta_p"], s["mean_delta_p"], s["median_delta_p"]],
                               [.2, 1/6, .2])


def test_empty_pairs_zero_changes_and_signed_increase():
    empty = validation.summarize([dict(outcome="no_plan", status="no_safe_candidate")], .5)
    assert empty["hard_constraint_pass"]["rate"] is None
    assert empty["paired_test"]["p_value"] is None
    assert empty["mean_delta_p"] is None
    assert validation.paired_test([pair("A", .2, .2)])["p_value"] == 1
    s = validation.summarize([pair("A", .1, .3)], .5)
    assert s["mean_delta_p"] < 0 and s["high_risk_downgrade"]["rate"] is None
    rows = [pair(str(i), .6, .4) for i in range(53)]
    a = validation.paired_test(rows, draws=2500)
    assert a == validation.paired_test(rows, draws=2500) and a["p_value"] > 0


def test_formal_threshold_required_and_error_rows_preserved():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        row = dict(case_id="CaseA", screw_id="S1", level="T12", side="R", ct_path="missing.mha",
                   bone_mask="mask.mha", pose_file="pose.json", pose_kind="candidate", image_basis="preop_ct")
        csv_path = root / "cases.csv"
        validation.table(csv_path, validation.REQUIRED, [row])
        args = ["--out", str(root), "--manifest", str(csv_path)]
        from contextlib import redirect_stderr
        from io import StringIO
        errors = StringIO()
        with redirect_stderr(errors):
            try:
                validation.main(args)
            except SystemExit as exc:
                assert exc.code == 2 and "--threshold" in errors.getvalue()
            else:
                raise AssertionError("missing threshold accepted")
            model = validation.LassoRiskModel.from_json(validation.EXAMPLE)
            data = validation.evaluate(validation.manifest(csv_path), root, None, model, None)
        assert len(data) == 1 and data[0]["error"] == "missing_ct_path"
        assert data[0]["outcome"] == "error"
