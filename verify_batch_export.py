"""Replay the Step 2 CLI on three phantoms and optional historical pose estimates."""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from planning.batch_inputs import IDENTITY, OPTIONAL, REQUIRED, load_pose, read_ct, read_mask
from planning.calibration import fit_internal_calibration
from planning.coords import Volume
from planning.export_features import json_file, table
from planning.feature_pipeline import FEATURE_COLUMNS, volume_fingerprint, prepare_anatomy, extract_features
from planning.image_io import write_mha
from tests import phantoms

ROOT = Path(__file__).resolve().parent
FIELDS = REQUIRED + OPTIONAL


def pose_file(folder, row, ct_hash, entry, axis, length, outer, inner, source):
    data = {key: row[key] for key in IDENTITY}
    data.update(schema_version=1, reference_ct_fingerprint=ct_hash, coordinate_system="LPS_mm",
                entry_world=list(entry), axis=list(axis), length=length, outer_diameter=outer,
                inner_diameter=inner, source=source)
    json_file(folder / row["pose_file"], data)


def phantom_inputs(folder):
    rows = []
    for i, spacing in enumerate((1., 0.85, 0.75), 1):
        case = "P%03d" % i
        (folder / case).mkdir()
        bone, ct = phantoms.vertebra_phantom(spacing)
        write_mha(ct, folder / case / "ct.mha")
        write_mha(bone, folder / case / "bone.mha")
        ct_hash = volume_fingerprint(Volume.from_sitk(ct))
        if i == 2:
            roi = sitk.GetArrayFromImage(bone)
            y = ct.GetOrigin()[1] + np.arange(ct.GetSize()[1]) * ct.GetSpacing()[1]
            roi[:, y >= -12., :] = 0
            roi = sitk.GetImageFromArray(roi)
            roi.CopyInformation(ct)
            write_mha(roi, folder / case / "roi.mha")
        for side in (("L", "R") if i == 1 else ("L",)):
            sign = 1 if side == "L" else -1
            axis = phantoms.pedicle_direction(sign)
            entry = phantoms.ISTHMUS[sign] - 20 * axis
            row = dict(case_id=case, screw_id="S" + side, level="T12", side=side,
                       ct_path=case + "/ct.mha", bone_mask=case + "/bone.mha",
                       pose_file=case + "/" + side + ".json", pose_kind="phantom", image_basis="synthetic")
            if i == 2:
                row.update(body_roi=case+"/roi.mha", age=0, calib_muscle_hu=60, calib_fat_hu=-100,
                           calib_source="synthetic_ROI")
            pose_file(folder, row, ct_hash, entry, axis, 45., 12. if i == 3 else 5.5, 3.5, "synthetic")
            rows.append(row)
    table(folder / "cases.csv", FIELDS, rows)
    table(folder / "example_three_rows.csv", FIELDS, rows[:3])
    table(folder / "mixed.csv", FIELDS, rows + [dict(rows[0], screw_id="Bad", pose_file="missing.json")])
    return rows


def historical_inputs(folder, archive):
    rows = []
    for group, source in (("archived", "archive"), ("mesh_estimate", "mesh")):
        meta = json.loads((archive / group / "regions.json").read_text(encoding="utf-8"))
        plan = meta["plan"]
        row = dict(case_id="H001", screw_id="E" + source, level=plan["level"] or "UNKNOWN",
                   side=plan["side"], pose_kind="historical_estimate", image_basis=source,
                   ct_path=os.path.relpath(archive/"ct.mha", folder),
                   bone_mask=os.path.relpath(archive/"bone.mha", folder), pose_file=source + ".json")
        pose_file(folder, row, meta["reference_ct_fingerprint"], plan["entry_world"], plan["axis"],
                  plan["length_mm"], plan["outer_diameter_mm"], None, source)
        rows.append(row)
    table(folder / "cases.csv", FIELDS, rows)
    return rows


def invoke(file, dest, force=False, expected=0):
    args = [sys.executable, "-B", "-m", "planning.export_features",
            "--manifest", str(file), "--out", str(dest)]
    if force:
        args.append("--force")
    result = subprocess.run(args, cwd=ROOT, capture_output=True)
    if result.returncode != expected:
        raise RuntimeError("CLI return %d; %r %r" % (result.returncode, result.stdout, result.stderr))
    return max(dest.glob("run_*"), key=lambda p: p.stat().st_mtime_ns)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(expected, row):
    count = 0
    for k, v in expected.items():
        if k == "calibration":
            continue
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            assert row[k] == "", (k, row[k])
        elif isinstance(v, (float, int)) and not isinstance(v, bool):
            assert np.isclose(float(row[k]), v, rtol=0, atol=1e-8), (k, row[k], v)
        elif k == "qc_flags":
            assert set(filter(None, v.split(";"))) <= set(row[k].split(";"))
        else:
            assert row[k] == str(v), (k, row[k], v)
        count += 1
    return count


def check_phantoms(folder, inputs, published):
    cases = {}
    exported = {(r["case_id"], r["screw_id"]): r for r in read_rows(published / "features.csv")}
    checks = 0
    for row in inputs:
        case = row["case_id"]
        if case not in cases:
            ct, _ = read_ct(folder / row["ct_path"])
            vol = Volume.from_sitk(ct)
            roi = read_mask(folder / row["body_roi"], ct) if "body_roi" in row else None
            cases[case] = vol, prepare_anatomy(vol, read_mask(folder / row["bone_mask"], ct), body_roi=roi)
        vol, anatomy = cases[case]
        plan, _ = load_pose(folder / row["pose_file"], row, anatomy.reference_ct_fingerprint)
        cal = fit_internal_calibration(60, -100, "synthetic_ROI") if row.get("calib_source") else None
        expected = extract_features(vol, anatomy, plan, age=row.get("age"), calib=cal)
        checks += compare(expected, exported[case, row["screw_id"]])
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "result")
    p.add_argument("--historical", type=Path, help="Optional existing p234_review folder")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="step2_verify_", dir=args.out.resolve()))
    print(dest, flush=True)
    phantom = dest / "phantoms"
    phantom.mkdir()
    inputs = phantom_inputs(phantom)
    batch = dest / "batch"
    runs = {}
    for mode, force in (("cold", False), ("hot", False), ("force", True)):
        start = time.perf_counter()
        pub = invoke(phantom / "mixed.csv", batch, force, expected=2)
        cli_seconds = time.perf_counter() - start
        info = json.loads((pub / "run_info.json").read_text(encoding="utf-8"))
        assert (info["exported"], info["failed"]) == (4, 1), info
        assert info["counts"] == (dict(anatomy_calls=0, extract_calls=0, cache_hits=4) if mode == "hot"
                                  else dict(anatomy_calls=3, extract_calls=4, cache_hits=0)), info
        if mode == "cold":
            original = pub
        else:
            assert (pub/"features.csv").read_bytes() == (original/"features.csv").read_bytes()
        runs[mode] = dict(run=str(pub.relative_to(dest)), seconds=info["elapsed_s"], counts=info["counts"], cli_seconds=cli_seconds,
                          read_and_hash_s=sum(g["read_and_hash_s"] for g in info["groups"]))
    runs["direct_field_checks"] = check_phantoms(phantom, inputs, original)
    runs["hot_over_cold"] = runs["hot"]["seconds"] / runs["cold"]["seconds"]
    runs["cli_hot_over_cold"] = runs["hot"]["cli_seconds"] / runs["cold"]["cli_seconds"]
    if args.historical:
        archive = args.historical.resolve()
        folder = dest / "historical"
        folder.mkdir()
        historical_inputs(folder, archive)
        pub = invoke(folder/"cases.csv", dest/"historical_batch")
        old = json.loads((archive/"comparison.json").read_text(encoding="utf-8"))
        checks = 0
        for row in read_rows(pub/"features.csv"):
            group = "archived" if row["image_basis"] == "archive" else "mesh_estimate"
            checks += compare({k: old[group]["features"][k] for k in FEATURE_COLUMNS[:-1]}, row)
        runs["historical"] = dict(run=str(pub.relative_to(dest)), prior_field_checks=checks)
    json_file(dest/"verification.json", runs)
    print(json.dumps(runs, indent=2), flush=True)


if __name__ == "__main__":
    main()
