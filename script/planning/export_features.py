"""Export one row per screw using the production Step 1 feature pipeline."""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from . import features as F
from .batch_columns import COLUMNS
from .batch_inputs import ID, IDENTITY, InputError, load_pose, manifest, read_ct, read_mask, validate_row
from .calibration import fit_internal_calibration
from .coords import Volume
from .feature_pipeline import FEATURE_COLUMNS, FEATURE_VERSION, extract_features, prepare_anatomy, volume_fingerprint
from .params import load_params, parameter_fingerprint


def digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def code_revision():
    root = Path(__file__).parent
    files = sorted(root.glob("*.py")) + sorted((root / "anatomy").glob("*.py"))
    return digest([(p.relative_to(root).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())
                   for p in files])


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def table(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def calibration(r, params):
    values = [r[k] for k in ("calib_muscle_hu", "calib_fat_hu", "calib_source")]
    if not any(values):
        return None, "missing"
    if not all(values):
        return None, "incomplete"
    try:
        return fit_internal_calibration(*values, params=params), "applied"
    except (TypeError, ValueError):
        return None, "invalid"


def cache_read(path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj["checksum"] == digest([path.stem, obj["values"]]):
            return obj["values"]
    except (OSError, TypeError, KeyError, ValueError):
        pass
    return None


def cache_write(path, values):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        json_file(temp, {"checksum": digest([path.stem, values]), "values": values})
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def localization(anatomy, side):
    name = {"L": "left", "R": "right"}[side]
    matches = [s for s in anatomy.pedicles.sides.values() if s.side_lps == name]
    located = matches[0] if len(matches) == 1 else None
    region = anatomy.body_region
    return dict(pedicle_status=located.status if located else "unavailable",
                pedicle_exit_reason=located.exit_reason if located else anatomy.pedicles.status.split(":")[0],
                pedicle_iterations=located.iterations if located else None,
                cortical_margin_mm=region.cortical_margin_mm,
                junction_left=region.junction_status.get("left", "unavailable"),
                junction_right=region.junction_status.get("right", "unavailable"))


def missing_reasons(record):
    """Associate only observed reasons with unavailable primary features."""
    flags = record["qc_flags"].split(";")
    missing = {}
    for key in FEATURE_COLUMNS:
        if record[key] not in (None, ""):
            continue
        prefix = key.split("_", 1)[0]
        causes = [f for f in flags if f.startswith(prefix + "_")]
        if prefix == "f1" and "entry_unavailable" in flags:
            causes.append("entry_unavailable")
        if prefix == "f2" and "junction_unavailable" in flags:
            causes.append("junction_unavailable")
        if prefix == "f4":
            causes.extend(f for f in flags if f.startswith("body_") or f == "empty_body_region")
        if prefix in ("f2", "f8", "f9") and record["pedicle_status"] != "ok":
            causes.append(record["pedicle_exit_reason"])
        specific = {"f5": (F.FLAG_NO_BONE_ENTRY, F.FLAG_F5_FEW_POINTS),
                    "f6": (F.FLAG_NO_BONE_ENTRY, F.FLAG_F6_FEW_SEGMENTS, F.FLAG_F6_LOW_MEAN),
                    "f7": (F.FLAG_NO_BONE_ENTRY,)}
        causes.extend(f for f in flags if f in specific.get(prefix, ()))
        if prefix == "f10":
            causes.append("age_missing")
        missing[key] = causes or ["no_specific_reason_reported"]
    return json.dumps(missing, ensure_ascii=False, separators=(",", ":"))


def export(manifest_path, out, params=None, force=False):
    started = time.perf_counter()
    path = Path(manifest_path).resolve()
    rows = manifest(path)
    out = Path(out)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    params = load_params() if params is None else params
    revision, param_hash = code_revision(), parameter_fingerprint(params)
    groups = defaultdict(list)
    features, errors, times = [], [], []
    counts = Counter(anatomy_calls=0, extract_calls=0, cache_hits=0)

    def failed(row, stage, exc):
        ids = {k: row[k] if ID.fullmatch(row[k]) else "" for k in ("case_id", "screw_id")}
        code = str(exc) if isinstance(exc, InputError) else stage + "_failed"
        errors.append(dict(ids, line=row["line"], stage=stage, reason=code))
        if not isinstance(exc, InputError):
            print("Local diagnostic, line %s: %r" % (row["line"], exc), file=sys.stderr)

    for row in rows:
        try:
            validate_row(row, path.parent)
            if row["label"] and row["pose_kind"] != "actual":
                raise InputError("label_requires_actual_pose")
            group = tuple(row[k] for k in ("case_id", "level", "ct_path", "series_uid", "bone_mask", "body_roi"))
            groups[group].append(row)
        except (InputError, OSError) as exc:
            failed(row, "manifest_row", exc)

    def run_group(group, members):
        case, level, ct_path, uid, mask_path, roi_path = group
        t0 = time.perf_counter()
        stat = dict(case_id=case, level=level, screws=len(members), per_screw=[])
        times.append(stat)
        try:
            ct, thickness = read_ct(ct_path, uid)
            bone = read_mask(mask_path, ct)
            roi = read_mask(roi_path, ct) if roi_path else None
            vol = Volume.from_sitk(ct)
            hashes = dict(ct_fingerprint=volume_fingerprint(vol),
                          mask_fingerprint=volume_fingerprint(Volume.from_sitk(bone)),
                          roi_fingerprint=volume_fingerprint(Volume.from_sitk(roi)) if roi is not None else "",
                          params_fingerprint=param_hash, code_fingerprint=revision,
                          feature_version=FEATURE_VERSION)
            stat["read_and_hash_s"] = time.perf_counter() - t0
        except Exception as exc:
            for row in members:
                failed(row, "image_input", exc)
            stat["total_s"] = time.perf_counter() - t0
            return
        anatomy, prep_error = None, None
        for row in members:
            t1 = time.perf_counter()
            stage = "pose"
            try:
                plan, source = load_pose(row["pose_file"], row, hashes["ct_fingerprint"])
                cal, cal_status = calibration(row, params)
                ids = {k: row[k] for k in IDENTITY}
                pose_hash = digest([ids, source, plan.entry.tolist(), plan.axis.tolist(),
                                    plan.length, plan.outer_diameter, plan.inner_diameter])
                key = digest([hashes, pose_hash, cal.fingerprint if cal else ""])
                file = cache / (key + ".json")
                values = None if force else cache_read(file)
                if values is None:
                    stage = "anatomy"
                    if prep_error:
                        raise prep_error
                    if anatomy is None:
                        counts["anatomy_calls"] += 1
                        try:
                            anatomy = prepare_anatomy(vol, bone, params=params, body_roi=roi)
                        except Exception as exc:
                            prep_error = exc
                            raise
                    stage = "features"
                    counts["extract_calls"] += 1
                    values = extract_features(vol, anatomy, plan, params=params, calib=cal)
                    values.pop("calibration", None)
                    values.update(localization(anatomy, plan.side))
                    values = {k: None if isinstance(v, float) and not math.isfinite(v) else v
                              for k, v in values.items()}
                    if set(values) - COLUMNS.keys():
                        raise InputError("unknown_feature_columns")
                    cache_write(file, values)
                else:
                    counts["cache_hits"] += 1
                record = dict(values, **ids)
                record.update(hashes, pose_source=source, pose_fingerprint=pose_hash,
                              calibration_status=cal_status, slice_thickness_mm=thickness,
                              f10_age=row["age"])
                for k in ("sex", "label", "is_end_vertebra", "followup_months", "fused_levels"):
                    record[k] = row[k]
                record["missing_features"] = ";".join(k for k in FEATURE_COLUMNS if record[k] in (None, ""))
                qc = list(filter(None, record["qc_flags"].split(";")))
                if thickness is not None and thickness > 1.5:
                    qc.append("slice_thickness_gt_1_5_mm")
                if cal_status != "applied":
                    qc.append("calibration_" + cal_status)
                if row["age"] == "":
                    qc.append("age_missing")
                record["qc_flags"] = ";".join(qc)
                record["missing_reasons"] = missing_reasons(record)
                features.append(record)
            except Exception as exc:
                failed(row, stage, exc)
            stat["per_screw"].append(dict(screw_id=row["screw_id"], seconds=time.perf_counter() - t1))
        stat["total_s"] = time.perf_counter() - t0

    for group, members in groups.items():
        run_group(group, members)
    if len(features) + len(errors) != len(rows):
        raise RuntimeError("batch count mismatch")
    features.sort(key=lambda r: (r["case_id"], r["screw_id"]))
    errors.sort(key=lambda r: r["line"])
    now = datetime.now(timezone.utc)
    run = out / ("run_" + now.strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:10])
    with tempfile.TemporaryDirectory(dir=out, prefix=".staging-") as folder:
        stage = Path(folder) / "batch"
        stage.mkdir()
        table(stage / "features.csv", COLUMNS, features)
        table(stage / "errors.csv", ("case_id", "screw_id", "line", "stage", "reason"), errors)
        json_file(stage / "columns.json", COLUMNS)
        for filename, expected in (("features.csv", len(features)), ("errors.csv", len(errors))):
            with (stage / filename).open(encoding="utf-8-sig", newline="") as stream:
                if sum(1 for _ in csv.DictReader(stream)) != expected:
                    raise RuntimeError("published row count mismatch")
        info = dict(schema_version=1, feature_version=FEATURE_VERSION, code_fingerprint=revision,
                    params=params, params_fingerprint=param_hash, created_utc=now.isoformat(),
                    input_rows=len(rows), exported=len(features), failed=len(errors), force=force,
                    counts=dict(counts), groups=times, elapsed_s=time.perf_counter()-started,
                    qc_counts=dict(Counter(flag for r in features for flag in r["qc_flags"].split(";") if flag)),
                    missing_counts={k: sum(k in r["missing_features"].split(";") for r in features)
                                    for k in FEATURE_COLUMNS})
        json_file(stage / "run_info.json", info)
        stage.rename(run)
    return run, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="Local UTF-8 case/screw CSV")
    parser.add_argument("--out", required=True, type=Path, help="Parent for immutable run folders and cache")
    parser.add_argument("--params", type=Path, help="Optional feature parameter JSON")
    parser.add_argument("--force", action="store_true", help="Recompute all per-screw features")
    args = parser.parse_args()
    try:
        run, info = export(args.manifest, args.out, load_params(args.params), args.force)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, "Export failed: %s\n" % exc)
    print("%s | rows=%d exported=%d failed=%d" % (run, info["input_rows"], info["exported"], info["failed"]))
    return 2 if info["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
