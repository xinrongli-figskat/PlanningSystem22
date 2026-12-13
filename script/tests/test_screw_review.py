"""Known-coordinate fixtures and integration checks for the single-screw review."""
import csv
import tempfile
from pathlib import Path

import numpy as np

from planning import screw_review as review
from planning.batch_inputs import InputError, load_pose, read_ct
from planning.coords import Volume
from planning.export_features import json_file
from planning.feature_pipeline import volume_fingerprint
from planning.image_io import write_mha
from tests import phantoms


def line(entry, tip, space):
    sign = np.array([-1,-1,1]) if space == "RAS" else np.ones(3)
    return {"markups": [dict(type="Line", coordinateUnits="mm", coordinateSystem=space,
                             controlPoints=[dict(label=k, position=(p*sign).tolist(), positionStatus="defined")
                                            for k,p in (("tip",tip), ("entry",entry))])]}


def phantom_case(folder):
    bone, ct = phantoms.vertebra_phantom(1.)
    write_mha(ct, folder/"ct.mha")
    write_mha(bone, folder/"bone.mha")
    axis = phantoms.pedicle_direction(1)
    entry = phantoms.ISTHMUS[1] - 20.*axis
    tip = entry + 45.*axis
    json_file(folder/"line.mrk.json", line(entry,tip,"RAS"))
    spec = dict(schema_version=1, operator="DemoOperator", points_space="preop_patient_world",
                reference_ct_fingerprint=volume_fingerprint(Volume.from_sitk(ct)),
                markups="line.mrk.json", pose_input_sha256=review.sha(folder/"line.mrk.json"),
                ct_path="ct.mha", bone_mask="bone.mha", case_id="Pdemo", screw_id="Sleft",
                level="T12", side="L", source="synthetic", pose_kind="phantom", image_basis="synthetic",
                outer_diameter_mm=5.5, inner_diameter_mm=3.5)
    json_file(folder/"case.json", spec)
    return spec, entry, tip


def expect_error(code, func, *args):
    try:
        func(*args)
    except InputError as e:
        assert code in str(e), (code, str(e))
    else:
        raise AssertionError("expected " + code)


def test_review_ras_lps_named_points_and_validation():
    for x in (-14.,14.):
        entry, tip = np.array([x,2.,-7.]), np.array([x/2,-15.,3.])
        for space in ("LPS","RAS"):
            data = line(entry,tip,space)
            a,b = review.markup_points(data)
            assert np.allclose(a,entry) and np.allclose(b,tip)
        for field,value,code in (("coordinateSystem","IJK","unknown_markup_space"),
                                 ("coordinateUnits","cm","unknown_markup_space"),
                                 ("type","Curve","expected_one_markup_line")):
            data = line(entry,tip,"RAS")
            data["markups"][0][field] = value
            expect_error(code,review.markup_points,data)
        for field,value,code in (("label","entry","expected_named"),("positionStatus","undefined","invalid_markup"),
                                 ("position",[1,2,float("nan")],"invalid_markup")):
            data = line(entry,tip,"RAS")
            data["markups"][0]["controlPoints"][0][field] = value
            expect_error(code,review.markup_points,data)


def test_review_wrong_ct_stale_markups_and_unsubstantiated_actual():
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        s, entry, tip = phantom_case(folder)
        path = folder/"case.json"
        out = folder/"pending"
        for change,code in (({"reference_ct_fingerprint":"other"}, "reference_ct_mismatch"),
                            ({"pose_input_sha256":"wrong"}, "pose_input_changed"),
                            (dict(pose_kind="actual",image_basis="postop_ct",source="registered"),
                             "actual_markup_needs_aligned_postop_and_record")):
            json_file(path, dict(s, **change))
            expect_error(code,review.prepare,path,out)
            assert not out.exists()
        ct, _ = read_ct(folder/"ct.mha")
        ct[0,0,0] = ct[0,0,0] + 1
        write_mha(ct,folder/"ct.mha")
        json_file(path,s)
        expect_error("reference_ct_mismatch", review.prepare,path,out)


def test_review_decline_is_final_and_inputs_are_bound():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        s, _, _ = phantom_case(root)
        package = review.prepare(root/"case.json",root/"pending")
        expect_error("independent_reviewer",review.decide,package,"accept",s["operator"],"test")
        path = package/"overlay.png"
        png = path.read_bytes()
        path.write_bytes(png+b"x")
        expect_error("review_evidence_changed",review.decide,package,"accept","ReviewB","test")
        path.write_bytes(png)
        mask, _ = read_ct(root/"bone.mha")
        mask[0,0,0] = 1
        write_mha(mask,root/"bone.mha")
        expect_error("export_input_changed",review.decide,package,"accept","ReviewB","test")
        assert not (package/"decision").exists()
        decision = review.decide(package,"return","ReviewB","geometry requires review")
        assert review.read_json(decision/"decision.json")["batch"] is None
        assert not (decision/"pose.json").exists()
        try:
            review.decide(package,"accept","ReviewB","retry")
        except FileExistsError:
            pass
        else:
            raise AssertionError("terminal decision was overwritten")


def test_review_registered_input_binding_and_actual_pose_contract():
    # Temporary synthetic fixture for the real-input schema; no patient claim or persistent actual row.
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        spec, entry, tip = phantom_case(root)
        ct, _ = read_ct(root/"ct.mha")
        ct[0,0,0] = 127
        write_mha(ct,root/"aligned.mha")
        spec.update(pose_kind="actual",image_basis="postop_ct",source="registered",
                    aligned_postop_ct="aligned.mha", registration_record="registration.json")
        reg = dict(schema_version=1, case_id=spec["case_id"],level=spec["level"],
                   reference_ct_fingerprint=spec["reference_ct_fingerprint"],
                   aligned_postop_fingerprint=volume_fingerprint(Volume.from_sitk(ct)),
                   direction="postop_LPS_mm_to_preop_LPS_mm", matrix=np.eye(4).tolist())
        path = root/"case.json"
        json_file(path,spec)
        for change,code in ((dict(direction="preop_to_postop"),"registration_binding_mismatch"),
                            (dict(aligned_postop_fingerprint="other"),"registration_binding_mismatch"),
                            (dict(matrix=np.diag([-1.,1.,1.,1.]).tolist()),"registration_not_proper_rigid")):
            json_file(root/"registration.json",dict(reg,**change))
            expect_error(code,review.prepare,path,root/"review")
        json_file(root/"registration.json",reg)
        pkg = review.prepare(path,root/"review")
        assert review.read_json(pkg/"registration.json") == reg
        expect_error("actual_pose_unconfirmed",load_pose,pkg/"draft.json",spec,spec["reference_ct_fingerprint"])
        dest = review.decide(pkg,"accept","TestReviewer","synthetic integration test only")
        plan, source = load_pose(dest/"pose.json",spec,spec["reference_ct_fingerprint"])
        assert np.allclose(plan.tip,tip) and source == "registered"


def test_review_accept_preserves_phantom_identity_and_geometry():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        spec, entry, tip = phantom_case(root)
        pkg = review.prepare(root/"case.json",root/"review")
        assert review.read_json(pkg/"draft.json")["reviewed_on_preop_ct"] is False
        dest = review.decide(pkg,"accept","DemoReviewer","synthetic test")
        receipt = review.read_json(dest/"decision.json")
        with (dest/receipt["batch"]/"features.csv").open(encoding="utf-8-sig",newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1 and rows[0]["pose_kind"] == "phantom" and rows[0]["label"] == ""
        plan, _ = load_pose(dest/"pose.json",spec,spec["reference_ct_fingerprint"])
        assert np.allclose(plan.entry,entry) and np.allclose(plan.tip,tip)
        assert np.isclose(float(rows[0]["f4_body_hu"]),250)
        assert rows[0]["f2_transition_hu"] and (pkg/"regions"/"f4.mha").is_file()

