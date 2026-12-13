"""Headless angle grid search on one case (Task 0 command-line entry).

    ..\\runtime\\python.exe -m planning.run_grid --pkl case01.pkl ^
        --entry 12.3 24.8 6.5 --range 10 10 --step 1 --length 40 --out case01_grid.csv

Same candidates and same objective as the GUI's automationScrew; writes one
CSV row per (theta_x, theta_y) with S_legacy and S_axial.
"""

from __future__ import annotations

import argparse
import csv
import pickle

from .trajectory_mesh import grid_search, make_image_grid, prepare_screw_template


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--entry", type=float, nargs=3, required=True)
    ap.add_argument("--range", type=float, nargs=2, default=(10.0, 10.0))
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--length", type=float, default=40.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(a.pkl, "rb") as f:
        sitk_image, bone, meta, screw = pickle.load(f)
    rows = grid_search(prepare_screw_template(screw), bone, make_image_grid(sitk_image),
                       a.entry, a.range[0], a.range[1], a.step, a.length,
                       progress=lambda i, n: print("%d/%d" % (i, n)) if i % 20 == 0 else None)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
