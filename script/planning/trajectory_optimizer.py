"""Joint search of surface entry, two controller angles, length and diameter.

Research tool. Only load trusted local pickle files, which can execute code.
Example from script/ (synthetic test sizes and untrained example model)::

    ../runtime/python.exe -m tests.optimizer_phantom --out ../result/fixture
    ../runtime/python.exe -m planning.trajectory_optimizer --pkl ../result/fixture/phantom.pkl --pose ../result/fixture/pose.json --diameters 3 3.5 --out ../result/search

Lengths and offsets are mm in physical LPS. Both angles are degrees, in
trajectory.screw_rotation order. Only the sampled grid is optimized.
"""
import argparse
import csv
import json
import math
import pickle
from collections import Counter
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .anatomy.distance_fields import FAR
from .feature_pipeline import (FEATURE_COLUMNS, _plan_side, extract_features, geometry_checks,
                               prepare_anatomy, valid_plan, validate_context, volume_fingerprint)
from .feature_schema import BMD_COLUMNS
from .features import axis_bone_features
from .params import load_params
from .plan import Plan
from .risk_model import LassoRiskModel
from .trajectory import angles_to_direction, axial_frame, direction_to_angles


@dataclass(frozen=True)
class OptimizeConfig:
    entry_range_mm: float = 2.
    entry_step_mm: float = 1.
    angle_range_deg: float = 5.
    coarse_step_deg: float = 2.5
    fine_step_deg: float = 1.
    fine_radius_deg: float = 2.
    refine_top_k: int = 3
    lengths_mm: Optional[Tuple[float, ...]] = None  # defaults to L-5, L, L+5
    diameters_mm: Tuple[float, ...] = (5.5, 6.5)
    snap_limit_mm: float = 10.
    params: Optional[dict] = None  # same feature parameters used by prepare_anatomy

    def sizes(self, length):
        for name in ("entry_range_mm", "angle_range_deg", "fine_radius_deg",
                     "entry_step_mm", "coarse_step_deg", "fine_step_deg", "snap_limit_mm"):
            v = getattr(self, name)
            if (isinstance(v, bool) or not math.isfinite(v) or v < 0 or
                    (v == 0 and ("step" in name or name == "snap_limit_mm"))):
                raise ValueError("invalid " + name)
        if type(self.refine_top_k) is not int or self.refine_top_k < 0:
            raise ValueError("invalid refine_top_k")
        lengths = self.lengths_mm
        if lengths is None:
            lengths = (length-5., length, length+5.)
        for group in (lengths, self.diameters_mm):
            if (not group or len(set(group)) != len(group) or
                    any(isinstance(x, bool) or not math.isfinite(x) or x <= 0 for x in group)):
                raise ValueError("lengths and diameters must be distinct positive finite values")
        return tuple(map(float, lengths)), tuple(map(float, self.diameters_mm))


@dataclass
class SearchCounts:
    coarse: int = 0
    fine: int = 0
    size_rejected: int = 0
    projection_rejected: int = 0
    safety_rejected: int = 0  # includes indeterminate
    indeterminate: int = 0
    safe: int = 0
    scored: int = 0
    reasons: dict = field(default_factory=dict)  # multiple reasons per rejection possible
    score_errors: dict = field(default_factory=dict)

    @property
    def total(self):
        return self.coarse + self.fine


@dataclass
class Evaluation:
    plan: Plan
    risk: Optional[float]
    geometry_status: str
    violations: list
    qc_flags: str
    risk_error: Optional[str]
    features: dict
    metrics: dict
    entry_phi_mm: float


def _angle_delta(a, b):
    return (a - b + 180.) % 360. - 180.


def _comparison(baseline, other):
    if other is None:
        return {}
    shift = other.plan.entry - baseline.plan.entry
    bx, by = direction_to_angles(baseline.plan.axis)
    tx, ty = direction_to_angles(other.plan.axis)
    drop = None if baseline.risk is None else baseline.risk-other.risk
    return dict(entry_offset_vector_mm=shift.tolist(), entry_offset_mm=float(np.linalg.norm(shift)),
                delta_theta_x_deg=_angle_delta(tx, bx), delta_theta_y_deg=_angle_delta(ty, by),
                recommended_length_mm=other.plan.length, recommended_diameter_mm=other.plan.outer_diameter,
                risk_reduction_absolute=drop,
                risk_reduction_relative=drop/baseline.risk if baseline.risk else None)


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


@dataclass
class OptimizationResult:
    status: str
    empirical: Evaluation
    grid_best: Optional[Evaluation]
    selected: Optional[Evaluation]
    counts: SearchCounts
    width_inscribed_inner_mm: Optional[float]
    eligible_diameters_mm: tuple
    model_version: str
    is_placeholder: bool
    comparison: dict = field(init=False)

    def __post_init__(self):
        self.comparison = _comparison(self.empirical, self.selected)

    @property
    def optimized_plan(self):
        return self.selected.plan if self.selected else None

    @property
    def risk_empirical(self):
        return self.empirical.risk

    @property
    def risk_optimized(self):
        return self.selected.risk if self.selected else None

    @property
    def entry_offset_vector_mm(self):
        return self.comparison.get("entry_offset_vector_mm")

    @property
    def entry_offset_mm(self):
        return self.comparison.get("entry_offset_mm")

    @property
    def delta_theta_x_deg(self):
        return self.comparison.get("delta_theta_x_deg")

    @property
    def delta_theta_y_deg(self):
        return self.comparison.get("delta_theta_y_deg")

    @property
    def recommended_length_mm(self):
        return self.comparison.get("recommended_length_mm")

    @property
    def recommended_diameter_mm(self):
        return self.comparison.get("recommended_diameter_mm")

    @property
    def risk_reduction_absolute(self):
        return self.comparison.get("risk_reduction_absolute")

    @property
    def risk_reduction_relative(self):
        return self.comparison.get("risk_reduction_relative")

    def to_dict(self):
        result = asdict(self)
        result["counts"]["total"] = self.counts.total
        result["grid_comparison"] = _comparison(self.empirical, self.grid_best)
        result.update(risk_empirical=self.risk_empirical, risk_optimized=self.risk_optimized)
        return _jsonable(result)


def _ticks(radius, step):
    n = math.floor(radius/step + 1e-10)
    return tuple(round(i*step, 10) for i in range(-n, n+1))


def _snap(phi, point, inward, limit):
    """Nearest outside-to-inside zero crossing, excluding out-of-field samples."""
    n = math.ceil(limit / 0.25)
    distances = np.linspace(-limit, limit, 2*n+1)
    values = phi.query(point + distances[:, None]*inward)
    crossings = np.flatnonzero((values[:-1] >= 0) & (values[:-1] < FAR/2)
                               & (values[1:] < 0) & np.isfinite(values[1:]))
    if not len(crossings):
        return None
    i = crossings[np.argmin(abs(distances[crossings]+distances[crossings+1]))]
    if values[i] == 0.:
        return point + distances[i]*inward
    lo, hi = distances[i:i+2]
    for _ in range(18):
        mid = (lo+hi)/2
        if phi.query((point+mid*inward)[None, :])[0] < 0:
            hi = mid
        else:
            lo = mid
    entry = point + hi*inward
    return entry if abs(phi.query(entry[None, :])[0]) < 1e-4 else None


def _entry_grid(phi, plan, offsets, limit):
    center = _snap(phi, plan.entry, plan.axis, limit)
    if center is None:
        return {}
    basis = np.eye(3)*0.5
    samples = phi.query(center+np.vstack((basis, -basis)))
    if not np.isfinite(samples).all() or np.any(samples >= FAR/2):
        return {}
    normal = samples[3:] - samples[:3]  # negative SDF gradient points into bone
    norm = np.linalg.norm(normal)
    if norm < 1e-8 or normal @ plan.axis <= 0:
        return {}
    normal /= norm
    u, v = axial_frame(normal)
    result = {}
    for i, j in product(offsets, repeat=2):
        point = center + i*u + j*v
        entry = _snap(phi, point, normal, limit)
        if entry is not None:
            result[i, j] = entry
    return result


def _geometry(anatomy, plan, params):
    t = axis_bone_features(plan, anatomy.phi_bone, params["entry"]["step_mm"])["t_in_mm"]
    flags = []
    g = geometry_checks(anatomy.volume, anatomy, plan, t, params, flags)
    return g, flags


def _score(anatomy, plan, geometry, params, model, calib, age):
    row = extract_features(anatomy.volume, anatomy, plan, params, calib, age=age)
    if row["geometry_status"] != geometry["geometry_status"]:
        raise RuntimeError("geometry changed between screening and feature extraction")
    try:
        risk = float(model.predict_proba(row))
        if not 0. <= risk <= 1.:
            raise ValueError("invalid probability")
        error = None
    except ValueError as exc:
        risk, error = None, str(exc)
    features = {k: row[k] for k in (*FEATURE_COLUMNS, *BMD_COLUMNS.values()) if k in row}
    metrics = {k: v for k, v in geometry.items() if k.endswith("_mm")}
    return Evaluation(plan, risk, geometry["geometry_status"], geometry["violations"],
                      row["qc_flags"], error, features, metrics,
                      float(anatomy.phi_bone.query(plan.entry[None, :])[0]))


def optimize_trajectory(anatomy, empirical_plan, risk_model, config, calib=None, age=None):
    """Minimize risk over scored, safe candidates. Never use a failed baseline as fallback.

    Counts are unique (entry offset, angle pair, length, diameter) grid slots.
    Size rejects include all slots removed before projection or geometric work.
    Fine search explores local angles at the best distinct coarse entry/angle
    pairs, retesting all eligible sizes and skipping previously visited slots.
    """
    params = config.params if config.params is not None else load_params()
    validate_context(anatomy.volume, anatomy, params)
    base = empirical_plan
    if not valid_plan(base) or (base.side or anatomy.side) not in ("L", "R"):
        raise ValueError("a valid empirical Plan and L/R side are required")
    lengths, diameters = config.sizes(base.length)
    baseline_geometry, _ = _geometry(anatomy, base, params)
    baseline = _score(anatomy, base, baseline_geometry, params, risk_model, calib, age)

    # Stage 1 uses only the selected side's inner width, independent of F8.
    side = _plan_side(anatomy, base)
    width = side.width_inscribed_inner if side else None
    if width is None or not math.isfinite(width) or width <= 0:
        width = None
    eligible = tuple(d for d in diameters if width is not None and d <= width-1.)
    offsets = _ticks(config.entry_range_mm, config.entry_step_mm)
    entries = _entry_grid(anatomy.phi_bone, base, offsets, config.snap_limit_mm) if eligible else {}
    tx0, ty0 = direction_to_angles(base.axis)
    counts = SearchCounts()
    reasons, errors = Counter(), Counter()
    best, best_key = None, None
    visited = set()
    seeds = []

    def evaluate(offset, dx, dy, coarse):
        nonlocal best, best_key
        dx, dy = round(dx, 10), round(dy, 10)
        key = (offset, dx, dy)
        if key in visited or max(abs(dx), abs(dy)) > config.angle_range_deg+1e-9:
            return
        visited.add(key)
        slots = len(diameters)*len(lengths)
        if coarse:
            counts.coarse += slots
        else:
            counts.fine += slots
        counts.size_rejected += (len(diameters)-len(eligible))*len(lengths)
        if not eligible:
            return
        entry = entries.get(offset)
        axis = angles_to_direction(tx0+dx, ty0+dy)
        if entry is None or not anatomy.phi_bone.query((entry+0.25*axis)[None, :])[0] < 0:
            counts.projection_rejected += len(eligible)*len(lengths)
            return
        rank = None
        for length, diameter in product(lengths, eligible):
            # Do not transplant the old core to a different screw diameter.
            core = base.inner_diameter if diameter == base.outer_diameter else None
            plan = Plan(entry, axis, length, diameter, core, base.level, base.side or anatomy.side)
            # Stage 2 touches distance fields and image geometry, never CT intensities.
            geometry, flags = _geometry(anatomy, plan, params)
            if geometry["geometry_status"] != "pass":
                counts.safety_rejected += 1
                counts.indeterminate += int(geometry["geometry_status"] == "indeterminate")
                reasons.update(flags)
                continue
            counts.safe += 1
            # Stage 3 reuses anatomy.body_features and the same age for every plan.
            candidate = _score(anatomy, plan, geometry, params, risk_model, calib, age)
            if candidate.risk is None:
                errors[candidate.risk_error] += 1
                continue
            counts.scored += 1
            order = (candidate.risk, float(np.linalg.norm(entry-base.entry)),
                     dx*dx + dy*dy, abs(length-base.length), abs(diameter-base.outer_diameter))
            if best_key is None or order < best_key:
                best, best_key = candidate, order
            if rank is None or order < rank:
                rank = order
        if coarse and rank is not None:
            seeds.append((rank, key))

    coarse_angles = _ticks(config.angle_range_deg, config.coarse_step_deg)
    for offset in product(offsets, repeat=2):
        for dx, dy in product(coarse_angles, repeat=2):
            evaluate(offset, dx, dy, True)
    fine = _ticks(config.fine_radius_deg, config.fine_step_deg)
    for _, (offset, dx, dy) in sorted(seeds)[:config.refine_top_k]:
        for x, y in product(fine, repeat=2):
            evaluate(offset, dx+x, dy+y, False)

    counts.reasons = dict(reasons)
    counts.score_errors = dict(errors)
    keep = baseline.geometry_status == "pass" and baseline.risk is not None
    if best is None:
        status = "no_scorable_candidate" if counts.safe else "no_safe_candidate"
        selected = baseline if keep else None
    elif keep and baseline.risk <= best.risk:
        status, selected = "no_improvement", baseline
    else:
        status, selected = "grid_selected", best
    if selected is not None:
        verified, _ = _geometry(anatomy, selected.plan, params)
        if verified["geometry_status"] != "pass" or verified["violations"]:
            raise RuntimeError("final six-constraint check failed")
    return OptimizationResult(status, baseline, best, selected, counts, width, eligible,
                              getattr(risk_model, "model_version", "unknown"),
                              getattr(risk_model, "is_placeholder", False))


def comparison_rows(result):
    """Tabular baseline, best grid point and final selection, including signed deltas."""
    columns = []
    for item in (result.empirical, result.grid_best, result.selected):
        if item is None:
            columns.append({})
            continue
        p = item.plan
        tx, ty = direction_to_angles(p.axis)
        row = dict(geometry_status=item.geometry_status, violations=",".join(item.violations),
                   risk=item.risk, risk_error=item.risk_error, entry_lps_mm=p.entry.tolist(),
                   axis_lps=p.axis.tolist(), theta_x_deg=tx, theta_y_deg=ty,
                   length_mm=p.length, diameter_mm=p.outer_diameter,
                   entry_phi_mm=item.entry_phi_mm, **item.metrics, **item.features,
                   qc_flags=item.qc_flags)
        if columns:
            row.update(_comparison(result.empirical, item))
        columns.append(row)
    yield ["metric", "empirical", "grid_best", "selected"]
    for name in dict.fromkeys(k for column in columns for k in column):
        yield [name] + [_jsonable(column.get(name)) for column in columns]


def _load_case(pkl, pose_path, params):
    from .anatomy.voxelize import component_nearest_point, mesh_to_mask
    from .batch_inputs import IDENTITY, load_pose
    from .coords import Volume

    with Path(pkl).open("rb") as stream:
        ct, mesh, _, _ = pickle.load(stream)
    volume = Volume.from_sitk(ct)
    record = json.loads(Path(pose_path).read_text(encoding="utf-8-sig"))
    identity = {k: record[k] for k in IDENTITY}
    plan, _ = load_pose(pose_path, identity, volume_fingerprint(volume))
    if plan.side not in ("L", "R"):
        raise ValueError("pose requires side L or R")
    vertebra = component_nearest_point(mesh, plan.entry)
    if not vertebra.GetNumberOfPoints():
        raise ValueError("empty vertebra mesh")
    mask = mesh_to_mask(vertebra, reference=ct)
    return prepare_anatomy(volume, mask, side=plan.side, params=params), plan, record["pose_kind"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Joint research search. Only use trusted local PKL files.")
    parser.add_argument("--pkl", required=True, type=Path)
    parser.add_argument("--pose", required=True, type=Path, help="version 1 pose bound to this CT")
    parser.add_argument("--out", required=True, type=Path, help="new local output folder")
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("lasso_model.example.json"))
    parser.add_argument("--age", type=float)
    parser.add_argument("--calibration", type=Path, help="LinearCalibration JSON")
    parser.add_argument("--params", type=Path)
    parser.add_argument("--lengths", nargs="+", type=float)
    parser.add_argument("--diameters", nargs="+", type=float, default=OptimizeConfig.diameters_mm)
    parser.add_argument("--entry-range", type=float, default=OptimizeConfig.entry_range_mm)
    parser.add_argument("--entry-step", type=float, default=OptimizeConfig.entry_step_mm)
    parser.add_argument("--angle-range", type=float, default=OptimizeConfig.angle_range_deg)
    parser.add_argument("--coarse-step", type=float, default=OptimizeConfig.coarse_step_deg)
    parser.add_argument("--fine-step", type=float, default=OptimizeConfig.fine_step_deg)
    parser.add_argument("--fine-radius", type=float, default=OptimizeConfig.fine_radius_deg)
    parser.add_argument("--refine-top-k", type=int, default=OptimizeConfig.refine_top_k)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("--out must be a new directory")
    params = load_params(args.params)
    config = OptimizeConfig(entry_range_mm=args.entry_range, entry_step_mm=args.entry_step,
                            angle_range_deg=args.angle_range, coarse_step_deg=args.coarse_step,
                            fine_step_deg=args.fine_step, fine_radius_deg=args.fine_radius,
                            refine_top_k=args.refine_top_k, params=params,
                            lengths_mm=tuple(args.lengths) if args.lengths else None,
                            diameters_mm=tuple(args.diameters))
    model = LassoRiskModel.from_json(args.model)
    calib = None
    if args.calibration:
        from .calibration import LinearCalibration
        calib = LinearCalibration(**json.loads(args.calibration.read_text(encoding="utf-8-sig")))
    anatomy, plan, kind = _load_case(args.pkl, args.pose, params)
    print("pose:", kind, "model:", model.model_version, "placeholder:", model.is_placeholder,
          flush=True)
    result = optimize_trajectory(anatomy, plan, model, config, calib, args.age)
    record = result.to_dict()
    record.update(pose_kind=kind, use_bmd=model.use_bmd, config=asdict(config),
                  lengths_mm=config.sizes(plan.length)[0], feature_version=anatomy.feature_version,
                  params_fingerprint=anatomy.params_fingerprint,
                  calibration_fingerprint=calib.fingerprint if calib else None)
    table = list(comparison_rows(result))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "optimization.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    with (args.out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(table)
        for key, value in record["counts"].items():
            writer.writerow(["count_" + key, "", json.dumps(value, ensure_ascii=False), ""])
        writer.writerow(["width_inscribed_inner_mm", result.width_inscribed_inner_mm, "", ""])
        writer.writerow(["eligible_diameters_mm", "", list(result.eligible_diameters_mm), ""])
        writer.writerow(["pose_kind", kind, "", ""])
        writer.writerow(["model_version", model.model_version, "", ""])
        writer.writerow(["is_placeholder", model.is_placeholder, "", ""])
        writer.writerow(["selection_status", "", "", result.status])
    print(result.status, json.dumps(record["counts"]))
    for row in table:
        print(" | ".join("-" if item is None else str(item) for item in row))
    return 0 if result.selected is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
