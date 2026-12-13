"""Exercise the production Qt window with an isolated, known-coordinate phantom."""
import argparse
import csv
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(ROOT/"site-packages/PyQt5/Qt5/plugins/platforms"))
from PyQt5.QtWidgets import QApplication, QMessageBox, QFileDialog
from PyQt5.QtCore import QEventLoop, QTimer


def wait_ms(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec_()

import numpy as np
import qdarktheme
from funcs.mainWindow import MainWindow
from funcs.review_inputs import list_reviews, proposed_geometry
from planning.export_features import json_file
from planning.image_io import read_mha, write_mha
from planning.screw_review import read_json
from tests.test_screw_review import phantom_case


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=out, prefix="qt_"))
    print(work, flush=True)
    fixture = work/"fixture"
    fixture.mkdir()
    spec, entry, tip = phantom_case(fixture)
    qdarktheme.enable_hi_dpi()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    qdarktheme.setup_theme("dark")
    win = MainWindow(review_root=work/"reviews")
    scene, results = win.page2, win.page3
    panel = scene.reviewPanel
    checks = []

    def check(name, condition):
        assert condition, name + " | " + panel.status.text()
        checks.append(name)
        json_file(work/"checks.json", checks)
        print("PASS", name, flush=True)

    def settle():
        limit = time.monotonic() + 180
        while panel.job and time.monotonic() < limit:
            wait_ms(40)
        check("worker finished", panel.job is None)

    def decide(value, who):
        panel.reviewer.setText(who)
        panel.reason.setText("Automated phantom GUI acceptance")
        panel.choice.setCurrentIndex(panel.choice.findData(value))
        panel.submit.click()
        settle()

    def select_file(path):
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            panel.importButton.click()

    def shot(name):
        app.processEvents()
        check("screenshot "+name, win.grab().save(str(work/(name+".png"))))

    win.leftMenu.pageTabs.setCurrentRow(1)
    wait_ms(100)
    check("fixed action visible with folded toolbar", scene.reviewButton.isVisible() and scene.Scroll_Area.isHidden())
    scene.reviewButton.click()
    check("empty scene blocks submission", not panel.generate.isEnabled() and panel.importButton.isEnabled())
    panel.backButton.click()
    image = read_mha(fixture/"ct.mha")
    with patch.object(QMessageBox, "information", return_value=QMessageBox.Ok):
        scene.loadCTtoView(image, ["", "Phantom", "Known coordinates"])
    scene.markReviewPoint("手选", [14, 0, 0])
    scene.loadScrewtoView(str(ROOT/"MODELDB/SCREWDB/scaled_475x35.vtk"), [14, 0, 0])
    con = scene.screwCon
    points, _ = proposed_geometry(con)
    con.transform_x(7.)
    con.transform_y(11.)
    con.drive_screw(2.5)
    moved = np.array(points) @ con.transform_matrix[:3,:3].T + con.transform_matrix[:3,3] - np.array([14.,0.,0.]) @ con.transform_matrix[:3,:3].T
    check("integer input preserves fractional rotation and advance",
          np.allclose(proposed_geometry(con)[0], moved) and np.isclose(np.linalg.det(con.transform_matrix[:3,:3]), 1.))
    camera = np.array(list(scene.pl.camera_position))
    matrix = con.transform_matrix.copy()
    shot("planning")
    scene.reviewButton.click()
    check("panel shows current transformed mesh", np.allclose(
        [np.fromstring(panel.fields[k].text(), sep=",") for k in ("start","tip")], moved))
    for key, val in dict(case_id="Pdemo", screw_id="Sleft", level="T12", operator="DemoOperator",
                         diameter="5.5",inner="3.5",start=", ".join(map(str,entry)),tip=", ".join(map(str,tip))).items():
        panel.fields[key].setText(val)
    panel.side.setCurrentText("L")
    panel.confirm.setChecked(True)
    bad = read_mha(fixture/"bone.mha")
    bad.SetOrigin([90.,90.,90.])
    write_mha(bad, fixture/"bad.mha")
    panel.mask.setText(str(fixture/"bad.mha"))
    panel.generate.click()
    settle()
    check("misaligned mask rejected", "mask_grid_mismatch" in panel.status.text())
    panel.mask.setText(str(fixture/"bone.mha"))
    panel.generate.click()
    settle()
    check("scene creates candidate package", panel.package and read_json(panel.package/"pending.json")["identity"]["pose_kind"] == "candidate")
    pack = panel.package
    placement = read_json(pack.parent/"case.json")["gui_placement"]
    check("input freezes placement source and current transform", placement["entry_point_source"]=="手选" and
          np.allclose(placement["template_to_world"],matrix))
    check("output pose keeps independently entered LPS endpoints", np.allclose(read_json(pack/"draft.json")["entry_world"],entry))
    decide("accept","DemoOperator")
    check("self review rejected", not (pack/"decision").exists() and "未完成" in panel.status.text())
    decide("accept","TestReviewer")
    check("accepted package published", (pack/"decision/decision.json").is_file())
    actual = next((pack/"decision/batch").glob("*/features.csv"))
    expected = next((ROOT/"result/step24_8e7orwwm/phantom_review/decision/batch").glob("*/features.csv"))
    def read_row(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return next(csv.DictReader(stream))
    a,b = read_row(actual),read_row(expected)
    keys = [k for k in b if k.startswith(("f1_","f2_","f3_","f4_","f5_","f6_","f7_","f8_","f9_")) and b[k] and k != "f4_source"]
    check("F1-F9 plus counts match archived CLI export", all(np.isclose(float(a[k]),float(b[k]),rtol=1e-10,atol=1e-10) for k in keys))
    check("accepted and geometric warning coexist", a["geometry_status"] == "flagged" and "flagged" in panel.final.text() and panel.controls.isHidden())
    json_file(work/"comparison.json", {k:{"gui":a[k],"cli":b[k]} for k in keys})
    shot("review")
    panel.backButton.click()
    check("return retains camera, screw transform and folded toolbar", scene.reviewStack.currentIndex()==0 and
          np.allclose(list(scene.pl.camera_position),camera) and np.array_equal(con.transform_matrix,matrix) and scene.Scroll_Area.isHidden())
    scene.reviewButton.click()
    check("reopening same scene reuses decided package",panel.package==pack and panel.controls.isHidden())
    panel.newInput.click()
    select_file(fixture/"case.json")
    panel.backButton.click()
    con.transform_x(12.)
    with patch.object(QMessageBox, "information", return_value=QMessageBox.Ok):
        scene.loadCTtoView(image+1, ["", "Second phantom", "Changed CT"])
    check("replacing CT clears old screw binding", scene.review_controller() is None and not panel.fields["case_id"].text())
    settle()
    check("late job cannot reopen a different scene", scene.reviewStack.currentIndex()==0 and panel.package is None)
    win.leftMenu.pageTabs.setCurrentRow(2)
    tree = results.resultList
    node = tree.itemModel.item(3)
    check("history includes detached import",node.rowCount()==2)
    tree.expand(node.index())
    def open_item(word):
        item = next(node.child(i) for i in range(node.rowCount()) if word in node.child(i).text())
        tree.setCurrentIndex(item.index())
        check("selected history row enables package action", results.viewResultInImageViewBtn.text()=="查看复核包")
        results.viewResultInImageViewBtn.click()
    open_item("待复核")
    decide("return","TestReviewer")
    check("return stored without batch", read_json(panel.package/"decision/decision.json")["batch"] is None)
    panel.newInput.click()
    alt = dict(spec, operator="AnotherOperator")
    json_file(fixture/"another.json", alt)
    select_file(fixture/"another.json")
    settle()
    decide("insufficient","TestReviewer")
    check("insufficient stored without batch",read_json(panel.package/"decision/decision.json")["batch"] is None)
    win.leftMenu.pageTabs.setCurrentRow(2)
    results.clearBtn.click()
    results.refreshReviews()
    tree.expand(node.index())
    check("chart clear preserves three persistent reviews",node.rowCount()==len(list_reviews(work/"reviews"))==3)
    shot("history")
    open_item("接受位姿")
    check("history opens original read-only package",panel.package==pack and panel.controls.isHidden())
    archived = ROOT/"result/step24_8e7orwwm/historical_review"
    if archived.is_dir():
        scene.openReviewRecord(archived)
        check("historical missing F4 distinct from zero volume",
              "未产出" in panel.anatomy.text() and "有效体素 0" in panel.anatomy.text() and
              "iteration_limit" in panel.anatomy.text() and "历史估计" in panel.identity.text())
    # Exercise a placement with known physical endpoints through the actual scene
    # controls. Leave both proposed coordinates untouched throughout this branch.
    import pyvista as pv
    with patch.object(QMessageBox, "information", return_value=QMessageBox.Ok):
        scene.loadCTtoView(image, ["", "Phantom", "Known cylinder"])
    radius = 2.75
    model = pv.Cylinder(center=(0,0,0), direction=(0,-1,0), radius=radius,
                        height=float(np.linalg.norm(tip-entry)), resolution=96)
    template = fixture/"known_shaft.vtk"
    model.save(str(template))
    axis = (tip-entry)/np.linalg.norm(tip-entry)
    a, b = -np.arcsin(axis[2]), np.arctan2(-axis[0], -axis[1])
    rx = np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
    rz = np.array([[np.cos(b),np.sin(b),0],[-np.sin(b),np.cos(b),0],[0,0,1]])
    rot = rz @ rx
    advance = 1.25
    align_at = entry - rot @ [0.,float(np.linalg.norm(tip-entry))/2.,radius] + rot[:,1]*advance
    scene.loadScrewtoView(str(template),align_at.tolist())
    scene.screwCon.transform_y(np.degrees(b))
    scene.screwCon.transform_x(np.degrees(a))
    scene.screwCon.drive_screw(advance)
    scene.reviewButton.click()
    proposed = [np.fromstring(panel.fields[k].text(),sep=",") for k in ("start","tip")]
    check("unedited transformed shaft endpoints agree with known CT coordinates",
          np.allclose(proposed,[entry,tip],rtol=0,atol=2e-5))
    for key, val in dict(case_id="Pdemo", screw_id="Known", level="T12",
                         operator="DemoOperator",diameter="5.5",inner="3.5").items():
        panel.fields[key].setText(val)
    panel.side.setCurrentText("L")
    panel.mask.setText(str(fixture/"bone.mha"))
    panel.confirm.setChecked(True)
    panel.generate.click()
    settle()
    decide("accept","TestReviewer")
    check("unedited transformed shaft generated a reviewed batch",
          panel.package and (panel.package/"decision/decision.json").is_file())
    fresh = read_row(next((panel.package/"decision/batch").glob("*/features.csv")))
    primary = [next(k for k in keys if k.startswith("f%d_"%i)) for i in range(1,10)]
    diffs = {k:abs(float(fresh[k])-float(baseline)) for k,baseline in
             ((k,read_row(expected)[k]) for k in primary)}
    json_file(work/"unedited_comparison.json",dict(entry_and_tip_error_mm=np.linalg.norm(
        np.array(proposed)-[entry,tip],axis=1).tolist(), absolute_feature_differences=diffs))
    check("unedited pose F1-F9 agree with CLI phantom within 1e-4", max(diffs.values()) < 1e-4)
    win.close()
    return work


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"result/gui_acceptance")
    print(run(parser.parse_args().out.resolve()))

