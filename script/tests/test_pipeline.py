"""End-to-end without VTK: phantom -> pedicles -> distance fields -> angle grid
(voxel mode) -> safety -> Task-5 summary.  Exercises every new module except
the mesh-based GUI replica."""

import os
import tempfile

import numpy as np

from planning.anatomy.distance_fields import DistanceField
from planning.anatomy.safety import check_safety
from planning.coords import Volume
from planning.regression import plot_heatmaps, spearman, summarize
from planning.trajectory import (Trajectory, direction_to_angles,
                                 evaluate_trajectory_voxel)
from tests.test_anatomy import _pedicles
from tests import phantoms


def _grid_rows(res, ct_vol, half=10.0, step=2.0, length=35.0, diameter=4.0):
    side = res.sides["+u"]
    phi_b = DistanceField.from_mask(res.bone_mask)
    phi_c = DistanceField.from_mask(res.canal_mask)
    cx, cy = direction_to_angles(side.axis)
    rows = []
    for tx in cx + np.arange(-half, half, step):
        for ty in cy + np.arange(-half, half, step):
            tr = Trajectory.from_angles(side.entry_std, tx, ty, length, diameter)
            ev = evaluate_trajectory_voxel(tr, ct_vol, phi_b)
            rep = check_safety(tr, phi_b, phi_c, entry_zone=4.0)
            breached = "wall" in rep.violations       # stands in for the mesh test
            S = float("nan") if breached else ev["sum_hu"]
            rows.append({"theta_x": float(tx), "theta_y": float(ty),
                         "breached": breached, "S_legacy": S, "S_axial": S,
                         "safe": rep.ok, "violations": "|".join(rep.violations)})
    return rows, (cx, cy), side


def test_end_to_end_voxel_grid_and_summary():
    res = _pedicles()
    _, ct = phantoms.vertebra_phantom()
    ct_vol = Volume.from_sitk(ct, dtype=np.float32)
    rows, center, side = _grid_rows(res, ct_vol)
    assert len(rows) == 100
    assert any(r["safe"] for r in rows) and any(not r["safe"] for r in rows)
    s = summarize(rows, 10.0, 10.0, 2.0, side.axis, center=center)
    assert s["n_candidates"] == 100
    assert s["spearman_S_legacy_vs_axial"] > 0.999
    assert "confusion_connectivity_vs_distance" in s
    # the safest-and-densest direction should stay near the pedicle axis
    assert s["best_axial_vs_pedicle_axis_deg"] < 15.0
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "heat.png")
        plot_heatmaps(rows, p)
        assert os.path.getsize(p) > 10_000


def test_spearman_basic():
    a = np.arange(10.0)
    assert abs(spearman(a, a ** 3) - 1.0) < 1e-12
    assert abs(spearman(a, -a) + 1.0) < 1e-12
    b = a.copy()
    b[3] = np.nan
    assert np.isfinite(spearman(a, b))


def test_compare_gui_log_parsing_and_matching():
    import tempfile, os
    from planning.compare_gui_log import compare, read_gui_log
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "gui_grid_x.csv")
        with open(p, "w", encoding="utf-8") as f:
            f.write("# entry=1.000000 2.000000 3.000000 length=40 x_range=10 y_range=10 step=1.0\n")
            f.write("theta_x,theta_y,S_gui\n-10.0,-10.0,breach\n-10.0,-9.0,1234.5\n")
        params, rows = read_gui_log(p)
    assert params["entry"] == [1.0, 2.0, 3.0] and params["length"] == 40.0
    head = [{"theta_x": -10.0, "theta_y": -10.0, "breached": True, "S_legacy": float("nan"), "S_axial": float("nan")},
            {"theta_x": -10.0, "theta_y": -9.0, "breached": False, "S_legacy": 1234.5, "S_axial": 1200.0}]
    s, merged = compare(rows, head)
    assert s == {"n_gui": 2, "n_matched": 2, "breach_disagreements": 0, "max_abs_diff_S": 0.0}
