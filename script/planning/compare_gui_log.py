"""Equivalence check: GUI automationScrew vs headless planning.grid_search.

Steps
-----
1. In the GUI, load the case (pkl), pick the entry point and run the
   automatic planning once.  The patched imageView_page writes
   ``result/phase0/gui_grid_<time>.csv`` (entry point, parameters, S per angle).
2. From ``script/`` run::

       ..\\runtime\\python.exe -m planning.compare_gui_log ^
           --pkl <same case .pkl> --log ..\\result\\phase0\\gui_grid_<time>.csv

The entry point, length, ranges and step are read from the log header, so the
headless run uses exactly the same inputs.  Prints the number of candidates,
breach agreement and the largest |S_gui - S_legacy|; writes a merged CSV next
to the log.  Expected: identical breach decisions and max difference < 1e-6.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import pickle
import re

from .trajectory_mesh import grid_search, make_image_grid, prepare_screw_template


def read_gui_log(path):
    with open(path, encoding="utf-8") as f:
        header = f.readline()
        m = re.search(r"entry=(\S+) (\S+) (\S+) length=(\S+) x_range=(\S+) "
                      r"y_range=(\S+) step=(\S+)", header)
        if m is None:
            raise ValueError("unrecognised log header: " + header)
        vals = [float(v) for v in m.groups()]
        params = {"entry": vals[0:3], "length": vals[3], "x_range": vals[4],
                  "y_range": vals[5], "step": vals[6]}
        rows = list(csv.DictReader(f))
    return params, rows


def compare(gui_rows, headless_rows):
    def key(tx, ty):
        return (round(float(tx), 6), round(float(ty), 6))

    h = {key(r["theta_x"], r["theta_y"]): r for r in headless_rows}
    merged, n_match, n_breach_disagree, max_diff = [], 0, 0, 0.0
    for g in gui_rows:
        k = key(g["theta_x"], g["theta_y"])
        r = h.get(k)
        if r is None:
            continue
        n_match += 1
        g_breach = g["S_gui"] == "breach"
        if g_breach != bool(r["breached"]):
            n_breach_disagree += 1
        diff = None
        if not g_breach and not r["breached"]:
            diff = abs(float(g["S_gui"]) - float(r["S_legacy"]))
            max_diff = max(max_diff, diff)
        merged.append({"theta_x": k[0], "theta_y": k[1], "S_gui": g["S_gui"],
                       "breached_headless": r["breached"], "S_legacy": r["S_legacy"],
                       "S_axial": r["S_axial"], "abs_diff": diff})
    return {"n_gui": len(gui_rows), "n_matched": n_match,
            "breach_disagreements": n_breach_disagree,
            "max_abs_diff_S": max_diff}, merged


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--log", required=True)
    a = ap.parse_args(argv)
    params, gui_rows = read_gui_log(a.log)
    with open(a.pkl, "rb") as f:
        sitk_image, bone, meta, screw = pickle.load(f)
    rows = grid_search(prepare_screw_template(screw), bone, make_image_grid(sitk_image),
                       params["entry"], params["x_range"], params["y_range"], params["step"],
                       params["length"],
                       progress=lambda i, n: print("%d/%d" % (i, n)) if i % 20 == 0 else None)
    summary, merged = compare(gui_rows, rows)
    out = os.path.splitext(a.log)[0] + "_compare.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(merged[0].keys()))
        w.writeheader()
        w.writerows(merged)
    print(summary)
    ok = (summary["n_matched"] == summary["n_gui"] and summary["breach_disagreements"] == 0
          and summary["max_abs_diff_S"] < 1e-6)
    print("EQUIVALENT" if ok else "NOT EQUIVALENT - see " + out)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
