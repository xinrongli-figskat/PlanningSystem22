"""Validate trajectory optimization, one manifest row per screw. Research only.

    py39.bat verify_trajectory_optimization.py --demo --out result/optimization_demo
    py39.bat verify_trajectory_optimization.py --manifest cases.csv --model model.json
        --threshold <protocol threshold> --out result/study
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from planning.batch_inputs import (ID, IDENTITY, OPTIONAL, REQUIRED, InputError,
                                   load_pose, manifest, read_ct, read_mask, validate_row)
from planning.calibration import LinearCalibration
from planning.coords import Volume
from planning.export_features import calibration, code_revision, json_file, table
from planning.feature_pipeline import prepare_anatomy, volume_fingerprint
from planning.params import load_params
from planning.risk_model import LassoRiskModel
from planning.trajectory_optimizer import OptimizeConfig, optimize_trajectory

EXAMPLE = Path(__file__).resolve().parent / "script" / "planning" / "lasso_model.example.json"
FIELDS = """line case_id screw_id level side label pose_kind image_basis source age
model_version is_placeholder use_bmd calibration_fingerprint status outcome
empirical_safety empirical_violations empirical_qc empirical_risk empirical_risk_error
optimized_safety optimized_violations optimized_qc optimized_risk delta_p relative_reduction
entry_offset_mm offset_x_mm offset_y_mm offset_z_mm delta_theta_x_deg delta_theta_y_deg
empirical_length_mm empirical_diameter_mm recommended_length_mm recommended_diameter_mm
grid_best_risk grid_delta_p candidates safe_candidates scored_candidates
optimization_seconds error""".split()


def demo_manifest(root):
    """Three independent inputs on one known phantom geometry. No outcome labels."""
    import SimpleITK as sitk
    from planning.image_io import write_mha
    from planning.trajectory import angles_to_direction, direction_to_angles
    from tests import phantoms

    mask, ct = phantoms.vertebra_phantom()
    rows = []
    # (LPS side sign, cancellous HU, relative x angle, relative y angle, length)
    for i, (sign, hu, dx, dy, length) in enumerate(
            [(-1, 250, 0, 0, 45), (1, 205, 2, -3, 40), (-1, 320, -2, 3, 50)], 1):
        case = f"Phantom{i}"
        folder = root / case
        folder.mkdir(parents=True, exist_ok=True)
        array = sitk.GetArrayFromImage(ct)
        array[array == 250] = hu
        image = sitk.GetImageFromArray(array)
        image.CopyInformation(ct)
        write_mha(image, folder / "ct.mha")
        write_mha(mask, folder / "bone.mha")
        axis = phantoms.pedicle_direction(sign)
        x, y = direction_to_angles(axis)
        point = phantoms.ISTHMUS[sign]
        entry = point + axis * ((16.25 - point[1]) / axis[1])
        ids = dict(case_id=case, screw_id="S1", level="T12", side="R" if sign < 0 else "L",
                   pose_kind="phantom", image_basis="synthetic")
        pose = dict(ids, schema_version=1, coordinate_system="LPS_mm", source="synthetic",
                    reference_ct_fingerprint=volume_fingerprint(Volume.from_sitk(image)),
                    entry_world=entry.tolist(), axis=angles_to_direction(x+dx, y+dy).tolist(),
                    length=length, outer_diameter=5.5, inner_diameter=3.5)
        json_file(folder / "pose.json", pose)
        rows.append(dict(ids, ct_path=case+"/ct.mha", bone_mask=case+"/bone.mha",
                         pose_file=case+"/pose.json"))
    path = root / "cases.csv"
    table(path, REQUIRED+OPTIONAL, rows)
    return path


def record_result(out, result):
    p, q = result.empirical, result.selected
    grid = result.grid_best
    out.update(status=result.status, outcome="no_plan" if q is None else
               ("retained" if q is p else "new_plan"),
               empirical_safety=p.geometry_status, empirical_violations="|".join(p.violations),
               empirical_qc=p.qc_flags, empirical_risk=p.risk, empirical_risk_error=p.risk_error,
               empirical_length_mm=p.plan.length, empirical_diameter_mm=p.plan.outer_diameter,
               optimized_safety=q.geometry_status if q else "unavailable",
               optimized_violations="|".join(q.violations) if q else None,
               optimized_qc=q.qc_flags if q else None, optimized_risk=result.risk_optimized,
               delta_p=result.risk_reduction_absolute, relative_reduction=result.risk_reduction_relative,
               entry_offset_mm=result.entry_offset_mm, delta_theta_x_deg=result.delta_theta_x_deg,
               delta_theta_y_deg=result.delta_theta_y_deg, recommended_length_mm=result.recommended_length_mm,
               recommended_diameter_mm=result.recommended_diameter_mm,
               grid_best_risk=grid.risk if grid else None,
               grid_delta_p=p.risk-grid.risk if grid and p.risk is not None else None,
               candidates=result.counts.total, safe_candidates=result.counts.safe,
               scored_candidates=result.counts.scored)
    if q:
        out.update(zip(("offset_x_mm", "offset_y_mm", "offset_z_mm"), result.entry_offset_vector_mm))


def fail(out, stage, exc):
    out["outcome"] = out["status"] = "error"
    out["error"] = str(exc) if isinstance(exc, InputError) else f"{stage}_{type(exc).__name__}"
    print(f"line {out['line']}  {out['error']}", file=sys.stderr)


def run_group(key, group, config, model, cal):
    # One immutable context for both sides, released after this group.
    case, level, ct_path, uid, mask_path, roi_path = key
    try:
        ct, _ = read_ct(ct_path, uid)
        volume = Volume.from_sitk(ct)
        fingerprint = volume_fingerprint(volume)
        mask = read_mask(mask_path, ct)
        roi = read_mask(roi_path, ct) if roi_path else None
        anatomy = prepare_anatomy(volume, mask, params=config.params, body_roi=roi)
    except Exception as exc:
        for _, out in group:
            fail(out, "prepare", exc)
        return
    for row, out in group:
        try:
            plan, out["source"] = load_pose(row["pose_file"], row, fingerprint)
            local_cal = cal
            if model.use_bmd and local_cal is None:
                local_cal, reason = calibration(row, config.params)
                if local_cal is None:
                    raise InputError("calibration_" + reason)
            if local_cal:
                out["calibration_fingerprint"] = local_cal.fingerprint
            age = row["age"] if row["age"] != "" else None
            if age is None and model.coefficients[model.feature_names.index("f10_age")]:
                raise InputError("missing_model_age")
            start = perf_counter()
            try:
                result = optimize_trajectory(anatomy, plan, model, config, local_cal, age)
            finally:
                out["optimization_seconds"] = perf_counter() - start
            record_result(out, result)
            print(f"line {row['line']}  {result.status}  {out['optimization_seconds']:.3f} s", flush=True)
        except Exception as exc:
            fail(out, "optimize", exc)


def evaluate(rows, base, config, model, cal):
    outputs, groups = [], defaultdict(list)
    for row in rows:
        out = dict(line=row["line"], model_version=model.model_version,
                   is_placeholder=model.is_placeholder, use_bmd=model.use_bmd)
        outputs.append(out)
        # Never echo raw paths or malformed identifiers in error rows.
        out.update({k: row[k] for k in IDENTITY if ID.fullmatch(row[k])})
        try:
            validate_row(row, base)
            if row["label"] and row["pose_kind"] != "actual":
                raise InputError("label_requires_actual_pose")
            out.update(label=row["label"], age=row["age"])
            key = tuple(row[k] for k in ("case_id", "level", "ct_path", "series_uid", "bone_mask", "body_roi"))
            groups[key].append((row, out))
        except Exception as exc:
            fail(out, "input", exc)
    for key, group in groups.items():
        run_group(key, group, config, model, cal)
    return outputs

def paired_test(pairs, seed=20261214, draws=100000):
    """Two-sided sign flips of patient means. Each patient has equal weight."""
    groups = defaultdict(list)
    for r in pairs:
        groups[r["case_id"]].append(r["delta_p"])
    values = np.array([np.mean(x) for x in groups.values()])
    n = len(values)
    result = dict(method="patient_mean_sign_flip", alternative="two-sided", patients=n,
                  mean_patient_delta_p=float(values.mean()) if n else None, p_value=None)
    if not n:
        return result
    observed = abs(values.sum())
    cutoff = observed - 1e-12 * np.abs(values).sum()
    if n <= 18:
        sums = np.zeros(1)
        for v in values:
            sums = np.concatenate([sums+v, sums-v])
        hits = np.count_nonzero(np.abs(sums) >= cutoff)
        result.update(mode="exact", permutations=len(sums), p_value=float(hits/len(sums)))
    else:
        rng = np.random.default_rng(seed)
        hits = 0
        for start in range(0, draws, 1024):
            signs = 2*rng.integers(0, 2, (min(1024, draws-start), n), dtype=np.int8)-1
            hits += int(np.count_nonzero(np.abs((signs*values).sum(axis=1)) >= cutoff))
        result.update(mode="monte_carlo", seed=seed, permutations=draws, p_value=(hits+1)/(draws+1))
    return result


def ratio(num, den):
    return dict(numerator=num, denominator=den, rate=num/den if den else None)


def paired_rows(outputs):
    return [r for r in outputs if r["outcome"] in ("new_plan", "retained")
            and r.get("empirical_risk") is not None and r.get("optimized_risk") is not None]


def summarize(outputs, threshold):
    pairs = paired_rows(outputs)
    changes = [r["delta_p"] for r in pairs]
    high = [r for r in pairs if r["empirical_risk"] >= threshold]
    assigned = [r for r in outputs if r["outcome"] in ("new_plan", "retained")]
    new = [r for r in assigned if r["outcome"] == "new_plan"]
    times = [r["optimization_seconds"] for r in outputs
             if r["outcome"] != "error" and r.get("optimization_seconds") is not None]
    def passed(rows):
        return sum(r["optimized_safety"] == "pass" and not r.get("optimized_violations") for r in rows)
    return dict(
        requested_screws=len(outputs), paired_screws=len(pairs), unpaired_screws=len(outputs)-len(pairs),
        output_plans=len(assigned), new_plans=len(new), retained_empirical=len(assigned)-len(new),
        no_plan=sum(r["outcome"] == "no_plan" for r in outputs),
        errors=sum(r["outcome"] == "error" for r in outputs),
        without_output=len(outputs)-len(assigned), statuses=dict(Counter(r["status"] for r in outputs)),
        mean_delta_p=float(np.mean(changes)) if changes else None,
        median_delta_p=float(np.median(changes)) if changes else None,
        paired_test=paired_test(pairs), high_risk_threshold=threshold,
        high_risk_downgrade=ratio(sum(r["optimized_risk"] < threshold for r in high), len(high)),
        high_risk_without_pair=sum(r.get("empirical_risk") is not None and
                                   r["empirical_risk"] >= threshold for r in outputs)-len(high),
        hard_constraint_pass=ratio(passed(assigned), len(assigned)),
        new_plan_pass=ratio(passed(new), len(new)), safe_output_coverage=ratio(passed(assigned), len(outputs)),
        timed_screws=len(times), mean_optimization_seconds=float(np.mean(times)) if times else None)


def paired_plot(path, outputs, summary):
    os.environ.setdefault("MPLCONFIGDIR", str(path.parent / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.lines import Line2D

    pairs = paired_rows(outputs)
    fig, ax = plt.subplots(figsize=(8, 5.4))
    fig.subplots_adjust(left=.13, right=.95, bottom=.22, top=.79)
    note = "SYNTHETIC  /  " if summary["synthetic"] else ""
    note += "UNTRAINED MODEL  /  " if summary["is_placeholder"] else ""
    fig.text(.08, .925, note + "RESEARCH ONLY", color="#93501f", weight="bold", fontsize=10)
    fig.text(.08, .85, "Paired predicted loosening risk", color="#142e46", fontsize=18, weight="bold")
    before, after = "#a85e14", "#007865"
    for row in pairs:
        values = [row["empirical_risk"], row["optimized_risk"]]
        ax.plot([0, 1], values, color="#58738c", alpha=.24 if len(pairs)>30 else .65, lw=1)
        ax.scatter([0, 1], values, s=26 if len(pairs)<30 else 10, c=[before, after], zorder=3, alpha=.85)
    if not pairs:
        ax.text(.5, .5, "No paired scores", ha="center", transform=ax.transAxes)
    threshold = summary["high_risk_threshold"]
    ax.axhline(threshold, color="#895483", linestyle="--", lw=1.2)
    ax.set_xlim(-.23, 1.23)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 1], ["Empirical", "Selected"])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("Predicted probability")
    ax.grid(axis="y", color="#e0e8ed")
    ax.spines[["right","top","left"]].set_visible(False)
    ax.legend([Line2D([], [], color="#895483", ls="--")], [f"Threshold {threshold:.1%}"],
              loc="upper right", frameon=False)
    test = summary["paired_test"]
    p = "N/A" if test["p_value"] is None else f"{test['p_value']:.4g}"
    fig.text(.08, .095, f"{len(pairs)} paired screws  /  {test['patients']} patients or phantoms"
             f"  /  {summary['without_output']} without output", color="#25435b")
    fig.text(.08, .045, f"Patient-level two-sided sign-flip p = {p}   |   Each line is one screw.",
             color="#52667c", fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Generate three synthetic inputs")
    source.add_argument("--manifest", type=Path, help="CSV as in docs/step2_cases_template.csv")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=EXAMPLE)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--diameters", type=float, nargs="+")
    parser.add_argument("--lengths", type=float, nargs="+")
    parser.add_argument("--calibration", type=Path, help="Explicit linear calibration JSON for a BMD model")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    path = demo_manifest(out / "synthetic_inputs") if args.demo else args.manifest.resolve()
    rows = manifest(path)
    if not rows:
        parser.error("Empty manifest")
    synthetic = all(row["pose_kind"] == "phantom" for row in rows)
    if not synthetic and any(row["pose_kind"] == "phantom" for row in rows):
        parser.error("Analyze synthetic and non-synthetic rows separately")
    if args.threshold is None and not synthetic:
        parser.error("--threshold is required for non-synthetic analyses")
    threshold = .5 if args.threshold is None else args.threshold
    if not 0 <= threshold <= 1:
        parser.error("threshold must be a probability")
    model = LassoRiskModel.from_json(args.model)
    cal = None
    if args.calibration:
        if not model.use_bmd:
            parser.error("HU models do not accept BMD calibration")
        cal = LinearCalibration(**json.loads(args.calibration.read_text(encoding="utf-8-sig")))
    if model.is_placeholder:
        print("UNTRAINED PLACEHOLDER MODEL - RESEARCH WORKFLOW CHECK ONLY", flush=True)
    diameters = args.diameters or ((3., 3.5) if synthetic else OptimizeConfig().diameters_mm)
    config = OptimizeConfig(params=load_params(), diameters_mm=tuple(diameters),
                            lengths_mm=tuple(args.lengths) if args.lengths else None)
    config.sizes(45.)
    start = perf_counter()
    outputs = evaluate(rows, path.parent, config, model, cal)
    summary = summarize(outputs, threshold)
    summary.update(synthetic=synthetic, model_version=model.model_version,
                   is_placeholder=model.is_placeholder, use_bmd=model.use_bmd,
                   empirical_minus_selected=True, evaluation_seconds=perf_counter()-start,
                   optimization_timer="optimize_trajectory only, excluding shared CT and anatomy",
                   model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                   manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   planning_sha256=code_revision(), config=asdict(config))
    table(out / "optimization_validation.csv", FIELDS, outputs)
    json_file(out / "optimization_summary.json", summary)
    paired_plot(out / "paired_risk.png", outputs, summary)
    print(json.dumps({k:v for k,v in summary.items() if k != "config"}, indent=2))
    if summary["errors"] or summary["hard_constraint_pass"]["numerator"] != summary["output_plans"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
