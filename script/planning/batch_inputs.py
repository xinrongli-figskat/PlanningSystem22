"""Local manifest and versioned, CT-bound screw poses for per-screw export."""
import csv
import json
import math
import os
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.errors import InvalidDicomError

from .anatomy.body import same_image_geometry
from .feature_pipeline import valid_plan
from .image_io import _ascii_scratch, read_scalar_image
from .plan import Plan

REQUIRED = "case_id screw_id level side ct_path bone_mask pose_file pose_kind image_basis".split()
OPTIONAL = ("body_roi series_uid age sex label fused_levels is_end_vertebra followup_months "
            "calib_muscle_hu calib_fat_hu calib_source").split()
IDENTITY = ("case_id", "screw_id", "level", "side", "pose_kind", "image_basis")
BASES = {"phantom": {"synthetic"}, "candidate": {"preop_ct"},
         "historical_estimate": {"archive", "mesh"}, "actual": {"postop_ct", "radiograph"}}
SOURCES = {"phantom": {"synthetic"}, "candidate": {"manual", "auto"},
           "historical_estimate": {"archive", "mesh"}, "actual": {"manual", "registered"}}
ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,47}\Z")


class InputError(ValueError):
    """Stable error code safe to publish, without local paths or DICOM tags."""


def manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if set(REQUIRED) - set(fields) or len(fields) != len(set(fields)):
            raise InputError("invalid_manifest_header")
        rows = []
        for row in reader:
            record = {k: (row.get(k) or "").strip() for k in REQUIRED + OPTIONAL}
            record["line"] = reader.line_num
            record["malformed"] = None in row or any(row[k] is None for k in fields)
            rows.append(record)
    counts = Counter((r["case_id"], r["screw_id"]) for r in rows)
    for r in rows:
        r["duplicate"] = counts[r["case_id"], r["screw_id"]] > 1
    return rows


def validate_row(r, base):
    if r["malformed"]:
        raise InputError("wrong_column_count")
    if not all(ID.fullmatch(r[k]) for k in ("case_id", "screw_id")):
        raise InputError("invalid_research_id")
    if r["duplicate"]:
        raise InputError("duplicate_case_screw")
    if not all(r[k] for k in REQUIRED):
        raise InputError("missing_required_value")
    kind = r["pose_kind"]
    if r["image_basis"] not in BASES.get(kind, set()):
        raise InputError("invalid_pose_provenance")
    if r["side"] not in ("L", "R") or not (
            re.fullmatch(r"(C[1-7]|T([1-9]|1[0-2])|L[1-5]|S1)", r["level"])
            or (r["level"] == "UNKNOWN" and kind == "historical_estimate")):
        raise InputError("invalid_level_or_side")
    for key, allowed in (("sex", {"M","F","U"}), ("label", {"0","1"}),
                         ("is_end_vertebra", {"0","1"})):
        if r[key] and r[key] not in allowed:
            raise InputError("invalid_" + key)
    for key in ("age", "fused_levels", "followup_months"):
        if r[key]:
            try:
                value = float(r[key])
            except ValueError:
                raise InputError("invalid_" + key) from None
            if not math.isfinite(value) or value < 0 or (
                    key == "fused_levels" and (not value.is_integer() or value < 1)):
                raise InputError("invalid_" + key)
            r[key] = value
    for key in ("ct_path", "bone_mask", "pose_file", "body_roi"):
        if r[key]:
            path = (base / r[key]).resolve()
            if not (path.is_file() or (key == "ct_path" and path.is_dir())):
                raise InputError("missing_" + key)
            r[key] = path


def load_pose(path, row, ct_fingerprint):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or data.get("schema_version") != 1:
            raise InputError("pose_schema")
        if data.get("coordinate_system") != "LPS_mm":
            raise InputError("pose_coordinate_system")
        if any(row[key] != data.get(key) for key in IDENTITY):
            raise InputError("pose_identity_mismatch")
        if data.get("reference_ct_fingerprint") != ct_fingerprint:
            raise InputError("pose_ct_mismatch")
        if data.get("source") not in SOURCES[row["pose_kind"]]:
            raise InputError("pose_source")
        if row["pose_kind"] == "historical_estimate" and data["source"] != row["image_basis"]:
            raise InputError("pose_source")
        if row["pose_kind"] == "actual" and data.get("reviewed_on_preop_ct") is not True:
            raise InputError("actual_pose_unconfirmed")
        for key in ("axis", "entry_world"):
            vec = np.asarray(data[key])
            if vec.shape != (3,) or vec.dtype.kind not in "fiu" or not np.isfinite(vec).all():
                raise InputError("pose_vector")
        if abs(np.linalg.norm(data["axis"]) - 1.) > 1e-6:
            raise InputError("pose_axis_not_unit")
        for key in ("length", "outer_diameter", "inner_diameter"):
            value = data.get(key)
            if key == "inner_diameter" and value is None:
                continue
            if type(value) not in (int, float):
                raise InputError("pose_dimensions")
        plan = Plan(data["entry_world"], data["axis"], data["length"], data["outer_diameter"],
                    data.get("inner_diameter"), row["level"], row["side"])
        if not valid_plan(plan):
            raise InputError("pose_dimensions")
        return plan, data["source"]
    except InputError:
        raise
    except (ValueError, TypeError, KeyError, OSError):
        raise InputError("invalid_pose_file") from None


def read_ct(path, uid=""):
    if not path.is_dir():
        if uid or not path.name.lower().endswith((".mha", ".nii", ".nii.gz")):
            raise InputError("unsupported_ct_input")
        return read_scalar_image(path), None
    groups = {}
    tags = ("SeriesInstanceUID", "SliceThickness", "Modality", "ImagePositionPatient",
            "ImageOrientationPatient", "PixelSpacing", "Rows", "Columns", "NumberOfFrames")
    for file in path.rglob("*"):
        if not file.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(file), stop_before_pixels=True, specific_tags=tags)
        except InvalidDicomError:
            continue
        if ds.get("Modality") == "CT" and ds.get("SeriesInstanceUID"):
            groups.setdefault(str(ds.SeriesInstanceUID), []).append((file, ds))
    if not uid and len(groups) > 1:
        raise InputError("dicom_series_selection_required")
    slices = groups.get(uid or next(iter(groups), ""), [])
    if len(slices) < 2:
        raise InputError("dicom_series_unavailable")
    first = slices[0][1]
    orientation = np.asarray(first.ImageOrientationPatient, float).reshape(2, 3)
    normal = np.cross(*orientation)
    for _, ds in slices:
        if (int(ds.get("NumberOfFrames", 1)) != 1 or
                (ds.Rows, ds.Columns) != (first.Rows, first.Columns) or
                not np.allclose(ds.ImageOrientationPatient, orientation.ravel(), atol=1e-5) or
                not np.allclose(ds.PixelSpacing, first.PixelSpacing, atol=1e-5)):
            raise InputError("dicom_inconsistent_grid")
    slices.sort(key=lambda item: np.dot(item[1].ImagePositionPatient, normal))
    positions = np.array([list(ds.ImagePositionPatient) for _, ds in slices], dtype=float)
    deltas = np.diff(positions, axis=0)
    spacing = np.median(deltas @ normal)
    if spacing <= 0 or not np.allclose(deltas, spacing * normal, atol=0.01):
        raise InputError("dicom_irregular_slice_positions")
    widths = [float(ds.get("SliceThickness", 0) or 0) for _, ds in slices]
    thickness = widths[0] if widths[0] > 0 and np.allclose(widths, widths[0]) else None
    with _ascii_scratch() as tmp:
        names = []
        for i, (file, _) in enumerate(slices):
            dest = tmp / ("%06d.dcm" % i)
            try:
                os.link(file, dest)
            except OSError:
                shutil.copyfile(file, dest)
            names.append(str(dest))
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(names)
        return reader.Execute(), thickness


def read_mask(path, ct):
    if not path.name.lower().endswith((".mha", ".nii", ".nii.gz")):
        raise InputError("unsupported_mask_input")
    mask = read_scalar_image(path)
    if not same_image_geometry(mask, ct):
        raise InputError("mask_grid_mismatch")
    values = sitk.GetArrayViewFromImage(mask)
    if not np.any(values):
        raise InputError("empty_mask")
    if not np.all((values == 0) | (values == 1)):
        raise InputError("expected_binary_mask")
    return mask
