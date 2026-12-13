"""Task 5: regression comparison before / after the phase-0 fixes.

Usage (from ``script/``, with the GUI's runtime so library versions match)::

    ..\\runtime\\python.exe -m planning.regression --pkl ..\\data\\case01.pkl ^
        --entry 12.3 24.8 6.5 --length 40 --range 10 10 --step 1 ^
        --out ..\\result\\phase0\\case01_left

Writes into --out:
    grid.csv        one row per (theta_x, theta_y): breach, S_legacy, S_axial,
                    distance-based safety columns
    pedicles.json   pedicle localisation of the vertebra containing the entry
    summary.json    the comparison table (see ``summarize``)
    heatmap.png     S over the angle grid, legacy vs axial, breaches marked

The pure-numpy part (``summarize``) is unit-tested; ``run_case`` needs pyvista.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
from typing import Dict, List, Optional

import numpy as np

from .trajectory import Trajectory, angles_to_direction, direction_to_angles


# ---------------------------------------------------------------------------
# analysis (numpy only)
# ---------------------------------------------------------------------------
def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(len(x), dtype=float)
    # average ranks for ties
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / cnt)[inv]


def spearman(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra, rb = _ranks(a[ok]), _ranks(b[ok])
    return float(np.corrcoef(ra, rb)[0, 1])


def _angle_deg(u, v) -> float:
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    c = float(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0))
    return math.degrees(math.acos(c))


def summarize(rows: List[dict], x_range: float, y_range: float, step: float,
              pedicle_axis: Optional[np.ndarray] = None,
              center=(0.0, 0.0)) -> Dict[str, object]:
    """The five comparisons of Task 5."""
    tx = np.array([r["theta_x"] for r in rows], float)
    ty = np.array([r["theta_y"] for r in rows], float)
    br = np.array([bool(r["breached"]) for r in rows])
    sl = np.array([r.get("S_legacy", np.nan) for r in rows], float)
    sa = np.array([r.get("S_axial", np.nan) for r in rows], float)
    out: Dict[str, object] = {"n_candidates": int(len(rows)),
                              "n_breached_connectivity": int(br.sum())}
    out["spearman_S_legacy_vs_axial"] = spearman(sl, sa)

    def best(s):
        if not np.isfinite(s).any():
            return None
        i = int(np.nanargmax(s))
        return {"theta_x": float(tx[i]), "theta_y": float(ty[i]), "S": float(s[i])}

    bl, ba = best(sl), best(sa)
    out["best_legacy"] = bl
    out["best_axial"] = ba
    if bl and ba:
        out["best_angle_change_deg"] = _angle_deg(
            angles_to_direction(bl["theta_x"], bl["theta_y"]),
            angles_to_direction(ba["theta_x"], ba["theta_y"]))
        out["best_changed"] = (bl["theta_x"], bl["theta_y"]) != (ba["theta_x"], ba["theta_y"])

    # optimum on the boundary of the search box?
    xlo, xhi = center[0] - x_range, center[0] + x_range - step
    ylo, yhi = center[1] - y_range, center[1] + y_range - step

    def on_edge(b):
        if b is None:
            return None
        return bool(abs(b["theta_x"] - xlo) < 1e-6 or abs(b["theta_x"] - xhi) < 1e-6
                    or abs(b["theta_y"] - ylo) < 1e-6 or abs(b["theta_y"] - yhi) < 1e-6)

    out["best_legacy_on_boundary"] = on_edge(bl)
    out["best_axial_on_boundary"] = on_edge(ba)

    if pedicle_axis is not None:
        pa = np.asarray(pedicle_axis, float)
        out["pedicle_axis_angles"] = dict(zip(("theta_x", "theta_y"), direction_to_angles(pa)))
        for key, b in (("legacy", bl), ("axial", ba)):
            if b:
                out["best_%s_vs_pedicle_axis_deg" % key] = _angle_deg(
                    angles_to_direction(b["theta_x"], b["theta_y"]), pa)

    if "safe" in rows[0]:
        safe = np.array([bool(r["safe"]) for r in rows])
        out["confusion_connectivity_vs_distance"] = {
            "passes_both": int((~br & safe).sum()),
            "passes_connectivity_fails_distance": int((~br & ~safe).sum()),
            "fails_connectivity_passes_distance": int((br & safe).sum()),
            "fails_both": int((br & ~safe).sum()),
        }
        viol = [r.get("violations", "") for r in rows if not r["breached"] and not r["safe"]]
        out["violations_among_connectivity_pass"] = {
            k: int(sum(k in v for v in viol)) for k in ("wall", "canal", "tip")}
    return out


PANELS_DEFAULT = (("S_legacy", "legacy (world-y bins)"), ("S_axial", "axial (screw-axis bins)"))


def plot_heatmaps(rows: List[dict], path: str, panels=PANELS_DEFAULT) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = sorted({r["theta_x"] for r in rows})
    ys = sorted({r["theta_y"] for r in rows})
    ix = {v: i for i, v in enumerate(xs)}
    iy = {v: i for i, v in enumerate(ys)}
    hx = (xs[1] - xs[0]) / 2.0 if len(xs) > 1 else 0.5
    hy = (ys[1] - ys[0]) / 2.0 if len(ys) > 1 else 0.5
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.4),
                             constrained_layout=True, squeeze=False)
    for ax, (key, title) in zip(axes[0], panels):
        Z = np.full((len(ys), len(xs)), np.nan)
        for r in rows:
            Z[iy[r["theta_y"]], ix[r["theta_x"]]] = r.get(key, np.nan)
        im = ax.imshow(Z, origin="lower", cmap="viridis", aspect="auto",
                       extent=(xs[0] - hx, xs[-1] + hx, ys[0] - hy, ys[-1] + hy))
        for r in rows:
            if r["breached"]:
                ax.plot(r["theta_x"], r["theta_y"], "x", color="#d62728", ms=5, mew=1.2)
            elif "safe" in r and not r["safe"]:
                ax.plot(r["theta_x"], r["theta_y"], ".", color="white", ms=4)
        if np.isfinite(Z).any():
            j, i = np.unravel_index(np.nanargmax(Z), Z.shape)
            ax.plot(xs[i], ys[j], "*", color="#ff7f0e", ms=13, mec="black",
                    label="best S (old rule)")
        safe_rows = [r for r in rows if r.get("safe") and np.isfinite(r.get(key, np.nan))]
        if safe_rows:
            b = max(safe_rows, key=lambda r: r[key])
            ax.plot(b["theta_x"], b["theta_y"], "*", color="#2ca02c", ms=13, mec="black",
                    label="best S among distance-safe")
        ax.legend(loc="lower left", fontsize=7, framealpha=0.8)
        ax.set_title(title)
        ax.set_xlabel("theta_x (deg)")
        ax.set_ylabel("theta_y (deg)")
        fig.colorbar(im, ax=ax, label="S (sum of bin-mean HU)")
    fig.suptitle("x: breached (connectivity)\nwhite dot: passes connectivity but fails distance constraints", fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# full case run (needs pyvista / VTK)
# ---------------------------------------------------------------------------
def run_case(pkl_path, entry, out_dir, length=40.0, x_range=10.0, y_range=10.0,
             step=1.0, diameter=None, canal_margin=1.0, entry_zone=3.0,
             progress=True) -> dict:
    from .anatomy.distance_fields import DistanceField
    from .anatomy.pedicle import localize_pedicles
    from .anatomy.safety import check_safety
    from .anatomy.voxelize import component_nearest_point, mesh_to_mask
    from .trajectory_mesh import (estimate_screw_diameter, grid_search,
                                  make_image_grid, prepare_screw_template)

    os.makedirs(out_dir, exist_ok=True)
    with open(pkl_path, "rb") as f:
        sitk_image, bone, meta, screw = pickle.load(f)
    entry = np.asarray(entry, float)
    grid = make_image_grid(sitk_image)
    tmpl = prepare_screw_template(screw)
    if diameter is None:
        diameter = estimate_screw_diameter(np.asarray(screw.points))

    def _prog(i, n):
        if progress and (i % 20 == 0 or i == n):
            print("[regression] grid %d/%d" % (i, n), flush=True)

    rows = grid_search(tmpl, bone, grid, entry, x_range, y_range, step, length,
                       progress=_prog)

    vert = component_nearest_point(bone, entry)
    mask = mesh_to_mask(vert, spacing=0.5)
    ped = localize_pedicles(mask, sitk_image)
    with open(os.path.join(out_dir, "pedicles.json"), "w", encoding="utf-8") as f:
        json.dump(ped.to_dict(), f, ensure_ascii=False, indent=2)

    pedicle_axis = None
    ok_sides = [s for s in ped.sides.values() if s.status == "ok"]
    if ok_sides:
        side = min(ok_sides, key=lambda s: np.linalg.norm(s.isthmus_center - entry))
        pedicle_axis = side.axis
    if ped.bone_mask is not None and ped.canal_mask is not None and ped.status != "canal_not_found":
        phi_b = DistanceField.from_mask(ped.bone_mask)
        phi_c = DistanceField.from_mask(ped.canal_mask)
        for r in rows:
            tr = Trajectory.from_angles(entry, r["theta_x"], r["theta_y"], length, diameter)
            rep = check_safety(tr, phi_b, phi_c, entry_zone=entry_zone,
                               canal_margin=canal_margin)
            r.update({"safe": rep.ok, "violations": "|".join(rep.violations),
                      "max_phi_bone_shaft": rep.max_phi_bone_shaft,
                      "min_dist_canal": rep.min_dist_canal, "tip_phi_bone": rep.tip_phi_bone})

    with open(os.path.join(out_dir, "grid.csv"), "w", newline="", encoding="utf-8") as f:
        keys = list(rows[0].keys())
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summ = summarize(rows, x_range, y_range, step, pedicle_axis)
    summ.update({"entry": entry.tolist(), "length": length, "diameter": diameter,
                 "pedicle_status": ped.status})
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=2, default=float)
    plot_heatmaps(rows, os.path.join(out_dir, "heatmap.png"))
    return summ


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--entry", type=float, nargs=3, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--length", type=float, default=40.0)
    ap.add_argument("--range", type=float, nargs=2, default=(10.0, 10.0))
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--diameter", type=float, default=None)
    a = ap.parse_args(argv)
    s = run_case(a.pkl, a.entry, a.out, a.length, a.range[0], a.range[1], a.step, a.diameter)
    print(json.dumps(s, ensure_ascii=False, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
