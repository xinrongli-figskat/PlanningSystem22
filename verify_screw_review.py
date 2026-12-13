"""Rebuild the 2.4a demo from scratch and exercise both official CLI phases."""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from planning.export_features import json_file
from planning.screw_review import read_json, sha
from tests.test_screw_review import phantom_case


def run(*args):
    subprocess.run([sys.executable,"-B","-m","planning.screw_review",*map(str,args)],check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("result"))
    p.add_argument("--historical", type=Path, help="Optional existing p234_review directory")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix="step24_",dir=args.out.resolve()))
    print(base,flush=True)
    folder = base/"phantom_input"
    folder.mkdir()
    spec, entry, tip = phantom_case(folder)
    pkg = base/"phantom_review"
    run("prepare","--case",folder/"case.json","--out",pkg)
    run("decide","--package",pkg,"--decision","accept","--reviewer","DemoReviewer",
        "--reason","Simulated independent decision for a known-coordinate phantom.")
    receipt = read_json(pkg/"decision"/"decision.json")
    file = pkg/"decision"/receipt["batch"]/"features.csv"
    with file.open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["pose_kind"] == "phantom"
    pose = read_json(pkg/"decision"/"pose.json")
    end = np.array(pose["entry_world"]) + pose["length"]*np.array(pose["axis"])
    err = np.linalg.norm(end-tip)
    assert err < 1e-6 and np.allclose(pose["entry_world"],entry)
    result = dict(phantom=dict(review="simulated_accept", feature_table=file.relative_to(base).as_posix(),
                               tip_error_mm=float(err), row_count=len(rows), f2_hu=rows[0]["f2_transition_hu"],
                               f4_hu=rows[0]["f4_body_hu"], geometry_status=rows[0]["geometry_status"]))
    if args.historical:
        archive = args.historical.resolve()
        original = read_json(archive/"archived"/"regions.json")
        plan = original["plan"]
        h = base/"historical_input"
        h.mkdir()
        ident = dict(case_id="H001", screw_id="Earchive", level=plan["level"] or "UNKNOWN",
                     side=plan["side"], pose_kind="historical_estimate", image_basis="archive")
        pose = dict(ident,schema_version=1,reference_ct_fingerprint=original["reference_ct_fingerprint"],
                    source="archive",coordinate_system="LPS_mm",entry_world=plan["entry_world"],
                    axis=plan["axis"],length=plan["length_mm"],outer_diameter=plan["outer_diameter_mm"],
                    inner_diameter=None)
        json_file(h/"archived_pose.json",pose)
        case = dict(ident, schema_version=1, operator="ArchiveReplay", points_space="preop_patient_world",
                    reference_ct_fingerprint=original["reference_ct_fingerprint"], pose_file="archived_pose.json",
                    pose_input_sha256=sha(h/"archived_pose.json"), ct_path=os.path.relpath(archive/"ct.mha",h),
                    bone_mask=os.path.relpath(archive/"bone.mha",h))
        json_file(h/"case.json",case)
        hist = base/"historical_review"
        run("prepare","--case",h/"case.json","--out",hist)
        run("decide","--package",hist,"--decision","insufficient","--reviewer","DemoEvidenceCheck",
            "--reason","Demo: archived trajectory only. No corroborating evidence of implanted pose provided.")
        rec = read_json(hist/"decision"/"decision.json")
        pending = read_json(hist/"pending.json")
        assert rec["batch"] is None and not (hist/"decision"/"pose.json").exists()
        result["historical"] = dict(review="simulated_insufficient",pose_kind=rec["identity"]["pose_kind"],
                                    junctions=pending["junctions"],f4=pending["f4"],landmarks=pending["landmarks"])
    json_file(base/"verification.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    main()
