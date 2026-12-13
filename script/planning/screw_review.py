"""Single-screw review on a preoperative CT. CLI: prepare, then decide."""
import argparse
import csv
import hashlib
import json
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .anatomy.body import same_image_geometry
from .anatomy.frames import orthonormal_frame
from .batch_inputs import (ID, IDENTITY, OPTIONAL, REQUIRED, SOURCES, InputError,
                           load_pose, read_ct, read_mask, validate_row)
from .coords import Volume
from .export_features import code_revision, digest, export, json_file, table
from .feature_pipeline import prepare_anatomy, valid_plan, volume_fingerprint
from .image_io import read_mha
from .params import parameter_fingerprint
from .plan import Plan
from .region_export import export_region_labels


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def new_folder(target):
    target = Path(target).resolve()
    # Staged exports add a cache filename with a full SHA-256 below this directory.
    # Use the native long-path namespace after resolving the user-facing path.
    if sys.platform == "win32" and not str(target).startswith("\\\\?\\"):
        path = str(target)
        target = Path("\\\\?\\UNC\\" + path[2:] if path.startswith("\\\\") else "\\\\?\\" + path)
    if target.exists():
        raise FileExistsError("output already exists: " + str(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".review-") as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir()
        yield stage
        stage.rename(target)


def markup_points(data):
    """One Slicer Line in world coordinates after applying parent transforms."""
    items = data.get("markups")
    if not isinstance(items, list) or len(items) != 1 or items[0].get("type") != "Line":
        raise InputError("expected_one_markup_line")
    line = items[0]
    unit = line.get("coordinateUnits")
    if isinstance(unit, dict) and unit.get("CodingSchemeDesignator") == "UCUM":
        unit = unit.get("CodeValue")
    if unit != "mm" or line.get("coordinateSystem") not in ("LPS", "RAS"):
        raise InputError("unknown_markup_space_or_unit")
    points = line.get("controlPoints", [])
    if len(points) != 2 or {p.get("label") for p in points} != {"entry", "tip"}:
        raise InputError("expected_named_entry_and_tip")
    result = {}
    for p in points:
        v = np.asarray(p.get("position"))
        if (p.get("positionStatus") != "defined" or v.shape != (3,) or v.dtype.kind not in "iuf"
                or not np.isfinite(v).all()):
            raise InputError("invalid_markup_point")
        result[p["label"]] = v * ([-1., -1., 1.] if line["coordinateSystem"] == "RAS" else [1., 1., 1.])
    return result["entry"], result["tip"]


def overlay(path, vol, bone, plan, meta, region, row, postop):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    hint = [1., 0., 0.] if abs(plan.axis[0]) < 0.9 else [0., 0., 1.]
    frame = orthonormal_frame(plan.axis, hint)
    panels = 2 if postop is not None else 1
    fig = Figure(figsize=(11, 3.9 * panels + 0.8), constrained_layout=True)
    FigureCanvasAgg(fig)
    ts = np.linspace(-8., plan.length + 8., max(150, int(3 * plan.length)))
    offsets = np.linspace(-18., 18., 121)
    for i, cross in enumerate((frame[:, 0], frame[:, 2])):
        xyz = (plan.entry + ts[None, :, None] * plan.axis
               + offsets[:, None, None] * cross).reshape(-1, 3)
        shape = len(offsets), len(ts)
        mask = bone.sample_nearest(xyz, fill=0).reshape(shape)
        bits = region.sample_nearest(xyz, fill=0).astype(np.uint8).reshape(shape)
        for j, image in enumerate([vol] if postop is None else [vol, postop]):
            ax = fig.add_subplot(panels, 2, 2*j+i+1)
            hu = image.sample_linear(xyz).reshape(shape)
            ax.pcolormesh(ts, offsets, hu, cmap="gray", vmin=-200, vmax=1200, shading="nearest")
            for label, color in ((mask, "cyan"), (bits & 2, "orange"), (bits & 8, "lime")):
                if np.any(label) and np.any(label == 0):
                    ax.contour(ts, offsets, label > 0, levels=[0.5], colors=[color], linewidths=.85)
            ax.plot([0., plan.length], [0., 0.], color="yellow", linewidth=1)
            ax.plot(0, 0, "yo", markerfacecolor="none")
            ax.plot(plan.length, 0, "y>")
            t_pb = meta["landmarks"]["t_pb_mm"]
            if t_pb is not None:
                ax.plot(t_pb, 0, "x", color="orange")
            ax.set(xlabel="Distance along screw (mm)", ylabel="Offset (mm)", aspect="equal",
                   title="%s | plane %d | up LPS (%.2f, %.2f, %.2f)" %
                         (("Pre-op", "Aligned post-op")[j], i+1, *cross))
    fig.suptitle("%s / %s   %s %s   [%s]   %.2f mm\n"
                 "Yellow: entry (circle) to tip   Cyan: pre-op bone   Orange: F2   Green: F4" %
                 (row["case_id"], row["screw_id"], row["level"], row["side"], row["pose_kind"], plan.length))
    fig.savefig(path, dpi=125)


def registration_record(data, row, ct_hash, postop_hash):
    """Verify the identity and convention of an externally applied rigid transform."""
    expected = dict(schema_version=1, case_id=row["case_id"], level=row["level"],
                    reference_ct_fingerprint=ct_hash, aligned_postop_fingerprint=postop_hash,
                    direction="postop_LPS_mm_to_preop_LPS_mm")
    if any(data.get(k) != v for k, v in expected.items()):
        raise InputError("registration_binding_mismatch")
    m = np.asarray(data.get("matrix"))
    if (m.shape != (4,4) or m.dtype.kind not in "iuf" or not np.isfinite(m).all()
            or not np.allclose(m[3], [0,0,0,1], atol=1e-6, rtol=0)
            or not np.allclose(m[:3,:3].T @ m[:3,:3], np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(m[:3,:3]), 1., atol=1e-5, rtol=0)):
        raise InputError("registration_not_proper_rigid")
    return data


def prepare(spec_path, out):
    spec_path = Path(spec_path).resolve()
    s = read_json(spec_path)
    if s.get("schema_version") != 1 or s.get("points_space") != "preop_patient_world":
        raise InputError("expected_preop_world_case_v1")
    if not ID.fullmatch(s.get("operator", "")):
        raise InputError("invalid_operator_code")
    if bool(s.get("markups")) == bool(s.get("pose_file")):
        raise InputError("choose_one_pose_input")
    row = {k: str(s.get(k, "")).strip() for k in REQUIRED + OPTIONAL}
    row.update(malformed=False, duplicate=False, pose_file=s.get("pose_file") or s.get("markups"))
    validate_row(row, spec_path.parent)
    if row["label"] and row["pose_kind"] != "actual":
        raise InputError("label_requires_actual_pose")
    ct, _ = read_ct(row["ct_path"], row["series_uid"])
    vol = Volume.from_sitk(ct)
    ct_hash = volume_fingerprint(vol)
    if ct_hash != s.get("reference_ct_fingerprint"):
        raise InputError("reference_ct_mismatch")
    bone = read_mask(row["bone_mask"], ct)
    roi = read_mask(row["body_roi"], ct) if row["body_roi"] else None
    identity = {k: row[k] for k in IDENTITY}
    input_file = row["pose_file"]
    raw = input_file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != s.get("pose_input_sha256"):
        raise InputError("pose_input_changed")
    postop, postop_hash, registration = None, None, None
    if bool(s.get("aligned_postop_ct")) != bool(s.get("registration_record")):
        raise InputError("aligned_postop_and_record_must_be_paired")
    if s.get("aligned_postop_ct"):
        post, _ = read_ct((spec_path.parent / s["aligned_postop_ct"]).resolve())
        if not same_image_geometry(post, ct):
            raise InputError("postop_not_on_preop_grid")
        postop = Volume.from_sitk(post)
        postop_hash = volume_fingerprint(postop)
        registration = registration_record(read_json(spec_path.parent / s["registration_record"]),
                                           row, ct_hash, postop_hash)
    if s.get("markups") and row["pose_kind"] == "actual" and (
            postop is None or row["image_basis"] != "postop_ct" or not s.get("registration_record")):
        raise InputError("actual_markup_needs_aligned_postop_and_record")

    with new_folder(out) as stage:
        ref = stage / "pose_input.json"
        ref.write_bytes(raw)
        if s.get("markups"):
            entry, tip = markup_points(read_json(ref))
            direction = tip - entry
            plan = Plan(entry, direction, np.linalg.norm(direction), s["outer_diameter_mm"],
                        s.get("inner_diameter_mm"), row["level"], row["side"])
            source = s.get("source")
        else:
            plan, source = load_pose(ref, row, ct_hash)
        if (not valid_plan(plan) or source not in SOURCES[row["pose_kind"]] or
                (row["pose_kind"] == "historical_estimate" and source != row["image_basis"])):
            raise InputError("invalid_plan_or_source")
        indices = vol.geom.world_to_cindex(np.stack([plan.entry, plan.tip]))
        if not np.all((indices >= -1e-6) & (indices <= vol.geom.size-1+1e-6)):
            raise InputError("endpoints_outside_ct")
        if registration is not None:
            json_file(stage/"registration.json", registration)
        anatomy = prepare_anatomy(vol, bone, body_roi=roi)
        meta = export_region_labels(vol, anatomy, plan, stage/"regions")
        region = Volume.from_sitk(read_mha(stage/"regions"/"regions.mha"))
        overlay(stage/"overlay.png", vol, Volume.from_sitk(bone), plan, meta, region, row, postop)
        draft = dict(identity, schema_version=1, reference_ct_fingerprint=ct_hash, source=source,
                     coordinate_system="LPS_mm", entry_world=plan.entry.tolist(), axis=plan.axis.tolist(),
                     length=plan.length, outer_diameter=plan.outer_diameter, inner_diameter=plan.inner_diameter,
                     reviewed_on_preop_ct=False)
        json_file(stage/"draft.json", draft)
        row["pose_file"] = "pose.json"
        json_file(stage/"local_inputs.json", {k:str(row[k]) for k in REQUIRED + OPTIONAL})
        # A decision refers to the image, geometry, feature definition and exact evidence displayed.
        files = {p.relative_to(stage).as_posix(): sha(p) for p in stage.rglob("*") if p.is_file()}
        receipt = dict(status="pending", identity=identity, operator=s["operator"], files=files,
                       reference_ct_fingerprint=ct_hash, code_fingerprint=code_revision(),
                       bone_fingerprint=volume_fingerprint(Volume.from_sitk(bone)),
                       roi_fingerprint=volume_fingerprint(Volume.from_sitk(roi)) if roi is not None else "",
                       aligned_postop_fingerprint=postop_hash,
                       params_fingerprint=meta["params_fingerprint"], landmarks=meta["landmarks"],
                       junctions=meta["f4"]["junction_status"], f4=anatomy.body_features)
        receipt["f4"] = {k: (None if isinstance(v,float) and not np.isfinite(v) else v)
                         for k,v in receipt["f4"].items()}
        json_file(stage/"pending.json", receipt)
    return Path(out).resolve()


def decide(package, decision, reviewer, reason):
    package = Path(package).resolve()
    if decision not in ("accept", "return", "insufficient") or not reason.strip():
        raise InputError("decision_and_reason_required")
    pending = read_json(package/"pending.json")
    if not ID.fullmatch(reviewer) or reviewer.casefold() == pending["operator"].casefold():
        raise InputError("independent_reviewer_required")
    for name, expected in pending["files"].items():
        if sha(package/name) != expected:
            raise InputError("review_evidence_changed")
    with new_folder(package/"decision") as stage:
        result = dict(decision=decision, reviewer=reviewer, reason=reason, operator=pending["operator"],
                      created_utc=datetime.now(timezone.utc).isoformat(), review_id=digest(pending),
                      identity=pending["identity"], batch=None)
        if decision == "accept":
            if code_revision() != pending["code_fingerprint"] or parameter_fingerprint() != pending["params_fingerprint"]:
                raise InputError("reprepare_after_calculation_change")
            row = read_json(package/"local_inputs.json")
            pose = read_json(package/"draft.json")
            pose["reviewed_on_preop_ct"] = True
            json_file(stage/"pose.json", pose)
            table(stage/"cases.csv", REQUIRED + OPTIONAL, [row])
            run, info = export(stage/"cases.csv", stage/"batch")
            if info["exported"] != 1 or info["failed"]:
                with (run/"errors.csv").open(encoding="utf-8-sig", newline="") as f:
                    errors = list(csv.DictReader(f))
                raise InputError("review_export_failed: " + ",".join(e["reason"] for e in errors))
            with (run/"features.csv").open(encoding="utf-8-sig", newline="") as f:
                feature = next(csv.DictReader(f))
            for actual, key in (("ct_fingerprint","reference_ct_fingerprint"),
                                ("mask_fingerprint","bone_fingerprint"), ("roi_fingerprint","roi_fingerprint"),
                                ("params_fingerprint","params_fingerprint"), ("code_fingerprint","code_fingerprint")):
                if feature[actual] != pending[key]:
                    raise InputError("export_input_changed: " + actual)
            result["batch"] = run.relative_to(stage).as_posix()
        json_file(stage/"decision.json", result)
    return package/"decision"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare", help="Build a pending local review package")
    a.add_argument("--case", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("decide", help="Record an independent decision; accept runs the production exporter")
    b.add_argument("--package", required=True, type=Path)
    b.add_argument("--decision", required=True, choices=("accept", "return", "insufficient"))
    b.add_argument("--reviewer", required=True)
    b.add_argument("--reason", required=True)
    args = p.parse_args()
    try:
        path = (prepare(args.case, args.out) if args.cmd == "prepare"
                else decide(args.package, args.decision, args.reviewer, args.reason))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as e:
        p.exit(1, "Review failed: %s\n" % e)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
