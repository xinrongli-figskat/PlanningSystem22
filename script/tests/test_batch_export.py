"""Step 2 tests for row isolation, pose identity, cache inputs and atomic publication."""
import csv
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

from planning import export_features as batch
from planning.batch_inputs import IDENTITY, OPTIONAL, REQUIRED, InputError, load_pose, read_ct, read_mask
from planning.coords import Volume
from planning.feature_pipeline import FEATURE_COLUMNS, volume_fingerprint
from planning.image_io import write_mha
from planning.params import load_params


def setup(folder):
    ct = sitk.Image([12, 12, 12], sitk.sitkInt16)
    bone = sitk.Cast(ct == 0, sitk.sitkUInt8)
    write_mha(ct, folder/"ct.mha")
    write_mha(bone, folder/"bone.mha")
    row = dict(case_id="P01", screw_id="S01", level="T11", side="L", ct_path="ct.mha",
               bone_mask="bone.mha", pose_file="pose.json", pose_kind="actual", image_basis="postop_ct")
    data = {k: row[k] for k in IDENTITY}
    data.update(reference_ct_fingerprint=volume_fingerprint(Volume.from_sitk(ct)), schema_version=1,
                coordinate_system="LPS_mm", reviewed_on_preop_ct=True, source="manual",
                length=5., outer_diameter=2., axis=[0,-1,0], entry_world=[4,8,4])
    batch.json_file(folder/"pose.json", data)
    return row, data


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_batch_manifest_duplicate_and_mismatched_poses():
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        row, pose = setup(folder)
        duplicate = dict(row, screw_id="Dup")
        rows = [duplicate, duplicate, dict(row, screw_id="Bad", ct_path="张某/SeriesUID.dcm"), dict(row, side="R")]
        batch.table(folder/"cases.csv", REQUIRED, rows)
        run, info = batch.export(folder/"cases.csv", folder/"out")
        assert info["exported"] == 0 and info["failed"] == 4
        errors = read_rows(run/"errors.csv")
        assert [r["line"] for r in errors] == ["2","3","4","5"]
        assert [r["reason"] for r in errors] == ["duplicate_case_screw", "duplicate_case_screw",
                                                  "missing_ct_path", "pose_identity_mismatch"]
        assert not any("张某" in p.read_text(encoding="utf-8-sig") for p in run.iterdir())
        for changes, reason in ((dict(coordinate_system="RAS_mm"), "pose_coordinate_system"),
                                (dict(axis=[0,-2,0]), "pose_axis_not_unit"),
                                (dict(reviewed_on_preop_ct=False), "actual_pose_unconfirmed"),
                                (dict(reference_ct_fingerprint="different"), "pose_ct_mismatch"),
                                (dict(outer_diameter=-1), "pose_dimensions")):
            batch.json_file(folder/"pose.json", dict(pose, **changes))
            try:
                load_pose(folder/"pose.json", row, pose["reference_ct_fingerprint"])
            except InputError as e:
                assert str(e) == reason, e
            else:
                raise AssertionError(reason)


def test_batch_cache_updates_and_atomic_publication():
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        row, pose = setup(folder)
        path = folder/"cases.csv"
        out = folder/"out"
        params = load_params()
        anatomy = SimpleNamespace(pedicles=SimpleNamespace(sides={}, status="no_pedicle_found"),
                                  body_region=SimpleNamespace(junction_status={}, cortical_margin_mm=3))
        direct = {k: float("nan") for k in FEATURE_COLUMNS}
        direct.update(f1_entry_hu=0., qc_flags="junction_unavailable")

        def run():
            batch.table(path, REQUIRED + OPTIONAL, [row])
            published, info = batch.export(path, out, params)
            assert info["failed"] == 0, read_rows(published/"errors.csv")
            return published, info["counts"]["extract_calls"]

        with patch.object(batch, "prepare_anatomy", return_value=anatomy), \
             patch.object(batch, "extract_features", side_effect=lambda *a, **kw: direct.copy()):
            first, calculated = run()
            assert calculated == 1
            row.update(age=0, label=0, followup_months=12)
            hot, calculated = run()
            record = read_rows(hot/"features.csv")[0]
            assert calculated == 0 and float(record["f10_age"]) == 0 and record["label"] == "0"
            assert float(record["f1_entry_hu"]) == 0 and record["f2_transition_hu"] == ""
            pose["length"] += 1
            batch.json_file(folder/"pose.json", pose)
            assert run()[1] == 1
            row.update(calib_muscle_hu=60, calib_fat_hu=-100, calib_source="张某/C:/SeriesUID")
            calibrated, calculated = run()
            assert calculated == 1 and "张某" not in (calibrated/"features.csv").read_text(encoding="utf-8-sig")
            row["body_roi"] = "bone.mha"
            assert run()[1] == 1
            params["f4"]["cortical_margin_mm"] += 1
            assert run()[1] == 1
            with patch.object(batch, "code_revision", return_value="changed"):
                assert run()[1] == 1
            bone, _ = read_ct(folder/"bone.mha")
            bone[0,0,0] = 0
            write_mha(bone, folder/"bone.mha")
            assert run()[1] == 1
            ct, _ = read_ct(folder/"ct.mha")
            ct[0,0,0] = 10
            write_mha(ct, folder/"ct.mha")
            stale, info = batch.export(path, out, params)
            assert read_rows(stale/"errors.csv")[0]["reason"] == "pose_ct_mismatch"
            pose["reference_ct_fingerprint"] = volume_fingerprint(Volume.from_sitk(ct))
            batch.json_file(folder/"pose.json", pose)
            assert run()[1] == 1
            before = set(out.glob("run_*"))
            with patch.object(batch, "json_file", side_effect=OSError("simulated disk error")):
                try:
                    run()
                except OSError:
                    pass
                else:
                    raise AssertionError("should not publish incomplete batch")
            assert set(out.glob("run_*")) == before and (first/"features.csv").is_file()


def test_batch_dicom_series_selection_and_slice_order():
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        target, other = generate_uid(), generate_uid()
        for i, (uid, z) in enumerate(((target, 2), (other, 0), (target, 0))):
            meta = FileMetaDataset()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            meta.MediaStorageSOPClassUID = CTImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            path = folder / ("%d.dcm" % i)
            ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\x00" * 128)
            ds.is_little_endian, ds.is_implicit_VR = True, False
            ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
            ds.Rows, ds.Columns = 4, 4
            ds.SeriesInstanceUID, ds.Modality = uid, "CT"
            ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
            ds.PixelRepresentation, ds.SamplesPerPixel = 1, 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.RescaleSlope, ds.RescaleIntercept = 2., -100.
            ds.ImageOrientationPatient = [1,0,0,0,1,0]
            ds.ImagePositionPatient = [0,0,z]
            ds.PixelSpacing, ds.SliceThickness = [1., 1.], 1.8
            ds.PixelData = np.full((4,4), z, dtype="<i2").tobytes()
            ds.save_as(str(path), write_like_original=False)
        try:
            read_ct(folder)
        except InputError as e:
            assert str(e) == "dicom_series_selection_required"
        else:
            raise AssertionError("silently selected a series")
        image, thickness = read_ct(folder, target)
        assert thickness == 1.8 and image.GetSpacing()[2] == 2.
        assert np.array_equal(sitk.GetArrayFromImage(image)[:,0,0], [-100, -96])


def test_batch_rejects_invalid_geometry_and_header():
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        setup(folder)
        ct, _ = read_ct(folder/"ct.mha")
        mask, _ = read_ct(folder/"bone.mha")
        np.testing.assert_array_equal(Volume.from_sitk(ct).array, np.zeros((12,12,12)))
        mask.SetOrigin((1000,0,0))
        write_mha(mask, folder/"bone.mha")
        try:
            read_mask(folder/"bone.mha", ct)
        except InputError as e:
            assert str(e) == "mask_grid_mismatch"
        else:
            raise AssertionError("misaligned mask accepted")
        path = folder/"cases.csv"
        path.write_text("case_id,screw_id\nP,S\n", encoding="utf-8-sig")
        try:
            batch.export(path, folder/"out")
        except InputError as e:
            assert str(e) == "invalid_manifest_header"
        else:
            raise AssertionError("missing header accepted")

