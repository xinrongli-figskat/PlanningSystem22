"""Opt-in Qt integration run via start.bat --verify-optimization (synthetic only)."""
import json
import time
import traceback
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QEventLoop, QTimer, Qt
from PyQt5.QtWidgets import QApplication, QMessageBox

from planning.trajectory import direction_to_angles
from tests.optimizer_phantom import make_fixture


def wait(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec_()


def click(button):
    assert button.isEnabled() and button.isVisible(), button.text()
    button.click()
    wait(120)


def schedule_check(window):
    def run():
        status = 1
        try:
            check(window)
            status = 0
        except Exception:
            traceback.print_exc()
            print("GUI CHECK FAILED", flush=True)
        finally:
            window.close()
            QApplication.exit(status)
    QTimer.singleShot(450, run)


def check(window):
    from unittest.mock import patch
    out = Path("result/optimization_gui")
    out.mkdir(parents=True, exist_ok=True)
    fixture = Path("result/optimizer_phantom_v1_10")
    if not (fixture / "phantom.pkl").is_file():
        fixture = out / "fixture"
        if not fixture.exists():
            make_fixture(fixture)
    ref = json.loads((fixture / "pose.json").read_text())
    assert ref["image_basis"] == "synthetic"
    window.switchToPage2()
    s, panel = window.page2, window.optimization
    with patch.object(QMessageBox, "information", return_value=QMessageBox.Ok):
        s.loadArchivePickletoView(str(fixture / "phantom.pkl"))
    s.pl.view_isometric()
    s.pl.reset_camera()
    s.pl.camera.zoom(.9)
    click(panel.toggle)
    panel.level.setText(ref["level"])
    panel.side.setCurrentText(ref["side"])
    panel.xyz.setText(", ".join(map(str, ref["entry_world"])))
    panel.angles.setText(", ".join(map(str, direction_to_angles(ref["axis"]))))
    click(panel.place)
    baseline, original = panel.current(), s.screwCon
    np.testing.assert_allclose(baseline.entry, ref["entry_world"], atol=1e-5)
    np.testing.assert_allclose(baseline.axis, ref["axis"], atol=1e-6)
    assert abs(baseline.length - ref["length"]) < 1e-4
    panel.bmd.setChecked(True)
    click(panel.run_button)
    assert panel.job is None and "BMD" in panel.message.text()
    panel.bmd.setChecked(False)
    ticks = [time.perf_counter()]
    pulse = QTimer()
    pulse.timeout.connect(lambda: ticks.append(time.perf_counter()))
    pulse.start(100)
    click(panel.run_button)
    assert panel.job is not None, panel.message.text()
    while panel.job is not None:
        wait(60)
    pulse.stop()
    print("GUI pulse", len(ticks), max(np.diff(ticks)), flush=True)
    assert len(ticks) > 5
    assert panel.result, panel.message.text()
    r = panel.result
    assert r.status == "grid_selected" and r.selected.geometry_status == "pass", r.status
    assert s.screwCon is original and panel.preview.GetVisibility()
    wait(800)
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    from PyQt5.QtGui import QImage, QPainter
    from PyQt5.QtCore import QPoint, QRect
    # QWidget.grab omits native OpenGL children. Read their own frame buffers.
    shot = window.grab()
    painter = QPainter(shot)
    pixels = []
    try:
        views = [(s.pl.interactor, s.pl.ren_win)]
        views.extend((c.vtkWidget, c.ren_win) for c in panel.canvases())
        for widget, render_window in views:
            image = vtk.vtkWindowToImageFilter()
            image.SetInput(render_window)
            image.ReadFrontBufferOff()
            image.Update()
            data = image.GetOutput()
            w, h, _ = data.GetDimensions()
            rgb = vtk_to_numpy(data.GetPointData().GetScalars()).reshape(h, w, 3)[::-1].copy()
            red, green, blue = np.moveaxis(rgb.astype(float), 2, 0)
            pixels.append([int(np.sum((red > 1.1 * green) & (green > 1.4 * blue) & (red > 90))),
                           int(np.sum((green > 1.25 * red) & (green > 1.1 * blue) & (green > 95)))])
            rect = QRect(widget.mapTo(window, QPoint()), widget.size())
            painter.drawImage(rect, QImage(rgb.data, w, h, 3*w, QImage.Format_RGB888))
    finally:
        painter.end()
    shot.save(str(out / "comparison.png"))
    shot.scaledToWidth(1280, Qt.SmoothTransformation).save(str(out / "preview.png"))
    print("colored pixels", pixels, flush=True)
    assert min(map(min, pixels)) > 0, pixels
    cells = []
    for canvas in panel.canvases():
        assert len(canvas.contours) == 2
        cuts = []
        for actor, plane, cutter in canvas.contours:
            cutter.Update()
            cuts.append(cutter.GetOutput().GetNumberOfCells())
        cells.append(cuts)
        assert min(cuts) > 0, cuts
        n = canvas.image_viewer.GetSlice()
        canvas.image_viewer.SetSlice(0)
        canvas.updateMsg()
        for _, _, cutter in canvas.contours:
            cutter.Update()
            assert not cutter.GetOutput().GetNumberOfCells()
        canvas.image_viewer.SetSlice(n)
        canvas.updateMsg()
    click(panel.card.navigate)
    assert window.page3.riskCard.isVisible()
    window.page3.riskCard.grab().save(str(out / "risk-card.png"))
    s.syntheticCase = False
    panel.apply_plan()
    assert s.screwCon is original, "untrained model applied to a non-phantom"
    s.syntheticCase = True
    click(window.page3.riskCard.apply)
    assert s.screwCon is not original
    np.testing.assert_allclose(panel.current().entry, r.optimized_plan.entry)
    np.testing.assert_allclose(panel.current().tip, r.optimized_plan.tip)
    assert panel.current().outer_diameter == r.recommended_diameter_mm
    click(panel.card.restore)
    assert s.screwCon is original and not panel.result
    np.testing.assert_allclose(panel.current().tip, baseline.tip)
    assert all(not c.contours for c in panel.canvases())
    # A stale preview must never be applied to a screw moved since scoring.
    panel.result = r
    panel.token = panel.scene_token()
    original.drive_screw(1.)
    panel.apply_plan()
    assert panel.result is None and s.screwCon is original
    original.drive_screw(0.)
    summary = dict(synthetic=True, ticks=len(ticks), max_gap_s=max(np.diff(ticks)),
                   cuts=cells, pixels=pixels, applied_and_restored=True, result=r.to_dict())
    (out / "gui.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("GUI CHECK PASSED", cells, flush=True)
