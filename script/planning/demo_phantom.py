"""Phase-0 demonstration on the synthetic vertebra (no patient data, no VTK).

    python -m planning.demo_phantom --out phase0_demo

Produces:
  pedicle_localisation.png  axial slice with canal, isthmus centres, axes, and
                            the cross-section area curve A(s) of one side
  safety_grid.png           voxel-mode S over the angle grid centred on the
                            pedicle axis, with distance-constraint violations
  summary.json              the Task-5 style summary for this grid
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import SimpleITK as sitk


def main(argv=None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tests import phantoms
    from tests.test_pipeline import _grid_rows
    from .anatomy.pedicle import localize_pedicles
    from .coords import CTGeometry, Volume
    from .regression import plot_heatmaps, summarize

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="phase0_demo")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    mask, ct = phantoms.vertebra_phantom()
    res = localize_pedicles(mask, ct)
    ct_arr = sitk.GetArrayFromImage(ct)
    g = CTGeometry.from_sitk(ct)

    # --- figure 1: axial slice through the isthmus height + A(s) ---------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    k = int(round(g.world_to_cindex([[0, 0, 0]])[0, 2]))
    x0, y0 = g.origin[0], g.origin[1]
    nx, ny = ct_arr.shape[2], ct_arr.shape[1]
    ext = (x0, x0 + (nx - 1) * g.spacing[0], y0, y0 + (ny - 1) * g.spacing[1])
    ax1.imshow(ct_arr[k], cmap="gray", origin="lower", extent=ext, vmin=-200, vmax=1200)
    canal = sitk.GetArrayFromImage(res.canal_mask)
    cg = CTGeometry.from_sitk(res.canal_mask)
    kc = int(round(cg.world_to_cindex([[0, 0, 0]])[0, 2]))
    if canal[kc].any():
        cext = (cg.origin[0], cg.origin[0] + (canal.shape[2] - 1) * cg.spacing[0],
                cg.origin[1], cg.origin[1] + (canal.shape[1] - 1) * cg.spacing[1])
        ax1.contour(canal[kc], levels=[0.5], colors="#1f77b4", extent=cext, linewidths=1.5)
    for name, s in res.sides.items():
        if s.status != "ok":
            continue
        p, d = s.isthmus_center, s.axis
        seg = np.array([s.entry_std, p + 25 * d])
        ax1.plot(seg[:, 0], seg[:, 1], "-", color="#ff7f0e", lw=2)
        ax1.plot(*p[:2], "o", color="#ff7f0e", ms=7, mec="k")
        ax1.plot(*s.entry_std[:2], "s", color="#2ca02c", ms=7, mec="k")
        ax1.annotate("%s side\nwidth %.1f mm\nmedial %.1f deg" % (s.side_lps, s.width_inscribed_outer,
                                                                  s.medial_angle_deg),
                     xy=p[:2], xytext=(p[0] * 1.6 - (6 if p[0] > 0 else 0), p[1] + 14), fontsize=8, color="w",
                     arrowprops=dict(arrowstyle="-", color="w", lw=0.6))
    ax1.set_title("Axial slice z = 0: canal (blue), isthmus (orange dot),\n"
                  "pedicle axis (orange), standard entry (green)")
    ax1.set_xlabel("x (mm)")
    ax1.set_ylabel("y (mm, anterior = down)")
    s = res.sides["+u"]
    prof = s.area_profile
    ax2.plot(prof[:, 0], prof[:, 1], "-o", ms=3)
    j = np.nanargmin(np.where(np.abs(prof[:, 0]) <= 8, prof[:, 1], np.nan))
    ax2.axvline(prof[j, 0], color="#ff7f0e", ls="--")
    ax2.set_xlabel("position s along the pedicle axis (mm, + = anterior)")
    ax2.set_ylabel("cross-section area A(s) (mm$^2$)")
    ax2.set_title("Last sweep perpendicular to the fitted axis (%s side)" % s.side_lps)
    fig.savefig(os.path.join(a.out, "pedicle_localisation.png"), dpi=150)
    plt.close(fig)

    # --- figure 2: grid around the pedicle axis --------------------------
    rows, center, side = _grid_rows(res, Volume.from_sitk(ct, dtype=np.float32),
                                    half=10.0, step=1.0)
    plot_heatmaps(rows, os.path.join(a.out, "safety_grid.png"),
                  panels=(("S_axial", "voxel mode, grid centred on the pedicle axis"),))
    summ = summarize(rows, 10.0, 10.0, 1.0, side.axis, center=center)
    summ["pedicles"] = res.to_dict()
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=2, default=float)
    print(json.dumps({k: v for k, v in summ.items() if k != "pedicles"}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
