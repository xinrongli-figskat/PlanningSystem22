"""Research planning session. All live Qt and rendering objects stay on the UI thread."""
import json
import re
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import vtk
from PyQt5.QtCore import QThread, Qt, QTimer
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout,
                             QLabel, QLineEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget)

from funcs.result_page import RiskCard
from funcs.screwController import ScrewController
from planning.anatomy.voxelize import component_nearest_point, mesh_to_mask
from planning.calibration import LinearCalibration
from planning.coords import Volume
from planning.feature_pipeline import prepare_anatomy
from planning.params import load_params
from planning.risk_model import LassoRiskModel
from planning.trajectory import direction_to_angles
from planning.trajectory_optimizer import OptimizeConfig, optimize_trajectory

EXAMPLE = Path(__file__).resolve().parents[1] / "planning" / "lasso_model.example.json"
GOLD, GREEN = (1., .74, .12), (.08, 1., .56)


class OptimizationJob(QThread):
    def __init__(self, ct, mesh, plan, model, config, calib, age):
        super().__init__()
        self.ct = sitk.Image(ct)
        self.mesh = vtk.vtkPolyData()
        self.mesh.DeepCopy(mesh)
        self.inputs = plan, model, config, calib, age
        self.error = None
        self.result = None

    def run(self):
        try:
            plan, model, config, calib, age = self.inputs
            surface = component_nearest_point(self.mesh, plan.entry)
            if not surface.GetNumberOfPoints():
                raise ValueError("入点附近没有可用骨表面")
            mask = mesh_to_mask(surface, reference=self.ct)
            context = prepare_anatomy(Volume.from_sitk(self.ct), mask, side=plan.side,
                                      params=config.params)
            self.result = optimize_trajectory(context, plan, model, config, calib, age)
        except Exception as exc:
            self.error = f"{type(exc).__name__}  {exc}"


class OptimizationPanel(QScrollArea):
    def __init__(self, window):
        super().__init__()
        self.host, self.scene, self.page = window, window.page2, window.page3
        self.job = self.result = self.saved = self.preview = self.token = None
        self.original_style = None
        self.setFixedWidth(322)
        self.setWidgetResizable(True)
        body = QWidget()
        self.setWidget(body)
        box = QVBoxLayout(body)
        box.setContentsMargins(8, 8, 8, 8)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.PlainText)
        self.message.setStyleSheet("color:#ffca65")
        box.addWidget(self.message)
        self.card = RiskCard()
        self.card.navigate.setText("在结果页查看")
        self.card.navigate.clicked.connect(lambda: window.leftMenu.pageTabs.setCurrentRow(2))
        self.page.riskCard.navigate.clicked.connect(window.switchToPage2)
        for card in (self.card, self.page.riskCard):
            card.apply.clicked.connect(self.apply_plan)
            card.restore.clicked.connect(self.restore_plan)
        box.addWidget(self.card)
        self.retry = QPushButton("返回参数设置")
        self.retry.clicked.connect(self.reset)
        box.addWidget(self.retry)
        self.retry.hide()
        self.controls = QWidget()
        form = QFormLayout(self.controls)
        form.setContentsMargins(4, 4, 4, 4)
        form.setVerticalSpacing(9)
        box.addWidget(self.controls)
        box.addStretch()
        self.level, self.side, self.age = QLineEdit(), QComboBox(), QLineEdit()
        self.level.setPlaceholderText("如 T12")
        self.side.addItems(["选择侧别", "L", "R"])
        self.age.setPlaceholderText("岁，按模型需要填写")
        form.addRow("节段", self.level)
        form.addRow("侧别", self.side)
        form.addRow("年龄", self.age)
        self.read = QPushButton("读取当前螺钉")
        self.read.clicked.connect(self.read_pose)
        form.addRow(self.read)
        self.xyz, self.angles = QLineEdit(), QLineEdit()
        self.xyz.setPlaceholderText("X, Y, Z")
        self.angles.setPlaceholderText("头尾 θx, 内倾 θy")
        self.spec = QLabel("—")
        form.addRow("入点 LPS (mm)", self.xyz)
        use_pick = QPushButton("填入三维视图选点")
        use_pick.clicked.connect(self.use_pick)
        form.addRow(use_pick)
        form.addRow("角度 x, y (°)", self.angles)
        form.addRow("估计直径 × 长度", self.spec)
        self.place = QPushButton("按上述入点与角度手动摆放")
        self.place.clicked.connect(self.place_pose)
        form.addRow(self.place)
        self.diameters = QLineEdit("5.5, 6.5")
        form.addRow("候选直径 (mm)", self.diameters)
        self.model_path = QLineEdit(str(EXAMPLE))
        self.model_path.setCursorPosition(len(str(EXAMPLE)))
        self.calibration = QLineEdit()
        self.calibration.setPlaceholderText("显式线性校准 JSON")
        self.bmd = QCheckBox("使用 BMD 校准")
        form.addRow("模型", self.file_row(self.model_path))
        form.addRow(self.bmd)
        calibration_row = self.file_row(self.calibration)
        form.addRow("校准", calibration_row)
        calibration_row.setEnabled(False)
        self.bmd.toggled.connect(calibration_row.setEnabled)
        self.run_button = QPushButton("智能轨迹优化")
        self.run_button.setStyleSheet("min-height:36px;background:#006d73;color:white;font-weight:bold")
        self.run_button.clicked.connect(self.start)
        form.addRow(self.run_button)
        self.toggle = QPushButton("智能轨迹优化…")
        self.toggle.clicked.connect(self.open_or_hide)
        self.scene.planningLayout.addWidget(self)
        self.scene.planningFooter.addWidget(self.toggle)
        self.scene.planningReset.connect(self.reset)
        self.watch = QTimer(self)
        self.watch.timeout.connect(self.check_scene)
        self.watch.start(180)
        self.last_ct = None
        self.read_token = None
        self.hide()

    def file_row(self, edit):
        widget = QWidget()
        row = QHBoxLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit)
        browse = QPushButton("…")
        browse.setFixedWidth(32)
        def choose():
            path, _ = QFileDialog.getOpenFileName(self, "选择配置", "", "JSON (*.json)")
            if path:
                edit.setText(path)
        browse.clicked.connect(choose)
        row.addWidget(browse)
        return widget

    @property
    def synthetic(self):
        return getattr(self.scene, "syntheticCase", False)

    def open_or_hide(self):
        if self.isVisible():
            self.hide()
            return
        self.check_scene()
        self.show()
        if not self.job and not self.result:
            self.read_pose()

    def scene_token(self):
        s = self.scene
        return (s.review_token(), id(s.review_controller()), id(s.screwModelActor),
                id(s.boneModel), id(getattr(s, "sitk_image", None)))

    def check_scene(self):
        ct = getattr(self.scene, "sitk_image", None)
        if self.last_ct is not ct:
            self.last_ct = ct
            self.age.clear()
            self.calibration.clear()
            self.level.clear()
            self.side.setCurrentIndex(0)
            self.diameters.setText("3, 3.5" if self.synthetic else "5.5, 6.5")
        if self.result and self.scene_token() != self.token:
            self.reset()
            self.message.setText("规划已改变，请重新读取并优化。")

    def current(self):
        con = self.scene.review_controller()
        if con is None:
            raise ValueError("请先加载并摆放当前螺钉")
        return con.current_plan(self.level.text().strip().upper(), self.side.currentText())

    def read_pose(self):
        self.check_scene()
        try:
            plan = self.current()
            self.xyz.setText(", ".join(f"{v:.7f}" for v in plan.entry))
            self.angles.setText(", ".join(f"{v:.6f}" for v in direction_to_angles(plan.axis)))
            self.spec.setText(f"{plan.outer_diameter:.2f} × {plan.length:.2f} mm")
            self.read_token = self.scene_token()
            msg = "合成体模 · 测试直径\n" if self.synthetic else ""
            self.message.setText(msg + "仅供研究 · 默认 HU 示例模型未训练\n请核对钉杆端点、方向和规格。")
        except Exception as exc:
            self.message.setText(str(exc))

    def use_pick(self):
        if not self.scene._reviewPoint:
            self.message.setText("请先在三维视图中选择入点。")
            return
        _, point = self.scene._reviewPoint
        self.xyz.setText(", ".join(map(str, point)))
        self.xyz.setModified(True)
        self.message.setText("请核对角度后点击手动摆放。")

    def place_pose(self):
        try:
            self.current()
            xyz = [float(x) for x in self.xyz.text().split(",")]
            tx, ty = map(float, self.angles.text().split(","))
            if len(xyz) != 3 or not np.isfinite(xyz + [tx, ty]).all():
                raise ValueError("需填写三个入点数值和两个角度，逗号分隔")
            s = self.scene
            s.screwCon.place_shaft(xyz, tx, ty)
            self.record_placement(xyz, "手动摆放")
            s.pl.render()
            self.read_pose()
        except Exception as exc:
            self.message.setText(str(exc))

    def record_placement(self, entry, source):
        s = self.scene
        s._reviewRevision += 1
        s._reviewPoint = None
        s._reviewPlacement = dict(model=s._reviewModelName, entry_point_source=source,
                                  placement_point_lps_mm=list(entry))
        s.picked_point = list(entry)
        s.leftBar.setPointInfo([round(x, 4) for x in entry])
        s.reviewPanel.reset_scene()
        s.updateReviewBar()

    def start(self):
        if self.job or self.result:
            return
        try:
            s = self.scene
            self.check_scene()
            if getattr(s, "boneNeedsReload", False):
                raise ValueError("CT 已更换，请重新加载对应骨网格并摆放螺钉")
            if self.last_ct is None or s.boneModel is None:
                raise ValueError("请先导入 CT 和配准的椎骨网格")
            plan = self.current()
            if self.scene_token() != self.read_token:
                self.read_pose()
                raise ValueError("位姿有变化，已重新读取，请核对后再优化")
            if self.xyz.isModified() or self.angles.isModified():
                raise ValueError("请先点击手动摆放，或重新读取当前螺钉")
            if not re.fullmatch(r"C[1-7]|T([1-9]|1[0-2])|L[1-5]|S1", plan.level) or plan.side not in ("L", "R"):
                raise ValueError("请确认节段和侧别")
            model = LassoRiskModel.from_json(self.model_path.text())
            if model.use_bmd != self.bmd.isChecked():
                raise ValueError("模型与 HU / BMD 选择不匹配，BMD 需要对应模型和校准参数")
            calib = None
            if model.use_bmd:
                if not self.calibration.text().strip():
                    raise ValueError("请选择明确提供 slope、intercept、source 的校准 JSON")
                values = json.loads(Path(self.calibration.text()).read_text(encoding="utf-8-sig"))
                calib = LinearCalibration(**values)
            age = float(self.age.text()) if self.age.text().strip() else None
            if age is not None and (not np.isfinite(age) or age <= 0):
                raise ValueError("年龄需为有限正数")
            if model.coefficients[model.feature_names.index("f10_age")] and age is None:
                raise ValueError("当前模型要求提供年龄")
            sizes = tuple(map(float, self.diameters.text().split(",")))
            config = OptimizeConfig(diameters_mm=sizes, params=load_params())
            config.sizes(plan.length)
            self.token = self.scene_token()
            self.job = OptimizationJob(self.last_ct, s.boneModel, plan, model, config, calib, age)
            self.job.finished.connect(self.finished)
            self.controls.setEnabled(False)
            self.message.setText(("未训练占位模型 · " if model.is_placeholder else "") +
                                 "仅供研究\n正在提取解剖结构并搜索轨迹…")
            self.job.start()
        except Exception as exc:
            self.message.setText(str(exc))

    def finished(self):
        job, self.job = self.job, None
        job.deleteLater()
        self.controls.setEnabled(True)
        if self.token != self.scene_token():
            self.message.setText("病例或位姿已改变，已丢弃旧结果。")
            return
        if job.error:
            self.message.setText(job.error)
            return
        try:
            self.result = job.result
            if self.result.status == "grid_selected":
                self.render_preview()
            self.present()
        except Exception as exc:
            self.reset()
            self.message.setText(f"对比渲染失败  {exc}")

    def canvases(self):
        view = self.scene.rightView
        return view.XY_Canvas, view.XZ_Canvas, view.YZ_Canvas

    def render_preview(self):
        s = self.scene
        plan = self.result.optimized_plan
        if s.result_actor is not None:
            s.clearResult()
        self.proxy = ScrewController.schematic(plan, s.pl)
        prop = s.screwModelActor.GetProperty()
        mapper = s.screwModelActor.GetMapper()
        bone = s.boneModelActor.GetProperty()
        self.original_style = (prop, prop.GetColor(), prop.GetOpacity(),
                               mapper, mapper.GetScalarVisibility(), bone, bone.GetOpacity())
        bone.SetOpacity(min(.24, bone.GetOpacity()))
        mapper.ScalarVisibilityOff()
        prop.SetColor(*GOLD)
        prop.SetOpacity(.44)
        self.preview = s.pl.add_mesh(self.proxy.screwModel, color=GREEN, reset_camera=False,
                                     pickable=False, lighting=False)
        if s.rightView.plotterOnly:
            s.rightView.toggleView()
        meshes = [(s.screwCon.screwModel, GOLD, 4), (self.proxy.screwModel, GREEN, 2)]
        for canvas in self.canvases():
            canvas.show_comparison(meshes, (plan.entry+plan.tip)/2)
        s.pl.reset_camera_clipping_range()
        s.pl.render()

    def clear_render(self):
        if self.original_style:
            prop, color, opacity, mapper, scalar, bone, original_opacity = self.original_style
            if abs(bone.GetOpacity() - .24) < 1e-6:
                bone.SetOpacity(original_opacity)
            prop.SetColor(*color)
            prop.SetOpacity(opacity)
            mapper.SetScalarVisibility(scalar)
            self.original_style = None
        if self.preview is not None:
            self.scene.pl.remove_actor(self.preview, reset_camera=False)
            self.preview = None
        for canvas in self.canvases():
            if canvas is not None:
                canvas.clear_comparison()

    def present(self):
        self.message.clear()
        self.controls.hide()
        self.retry.setVisible(self.saved is None)
        for card in (self.card, self.page.riskCard):
            card.present(self.result, self.synthetic, self.saved is not None)
        self.page.riskPane.show()
        self.show()
        self.verticalScrollBar().setValue(0)

    def reset(self):
        if self.result:
            self.clear_render()
        if self.saved is not None:
            self.scene.pl.remove_actor(self.saved["screwModelActor"], reset_camera=False)
        self.result = self.saved = self.token = self.proxy = None
        self.card.hide()
        self.page.riskPane.hide()
        self.retry.hide()
        self.controls.show()
        self.xyz.clear()
        self.angles.clear()
        self.spec.setText("—")
        self.read_token = None
        self.message.setText("请读取当前螺钉并核对参数。")

    def apply_plan(self):
        self.check_scene()
        r, s = self.result, self.scene
        if (not r or self.saved or r.status != "grid_selected" or
                r.selected.geometry_status != "pass" or r.selected.violations or
                (r.is_placeholder and not self.synthetic)):
            return
        if s.reviewPanel.job:
            self.message.setText("请等待当前复核写入完成。")
            return
        plan = r.optimized_plan
        self.saved = {name: getattr(s, name) for name in
                      ("screwCon", "screwModel", "screwModelActor", "picked_point", "screwLength",
                       "_reviewModelName", "_reviewPlacement", "_reviewPoint")}
        self.clear_render()
        s.screwModelActor.SetVisibility(False)
        s.pl.clear_slider_widgets()
        s.screwCon = self.proxy
        s.screwModel = self.proxy.OriginalModel.copy()
        s.screwModelActor = s.pl.add_mesh(self.proxy.screwModel, color=GREEN,
                                          reset_camera=False, lighting=False)
        s.screwLength = plan.length
        s._reviewModelName = f"优化示意模型 Ø{plan.outer_diameter:g} × {plan.length:.2f}"
        self.record_placement(plan.entry.tolist(), "轨迹优化")
        s._reviewPlacement.update(level=plan.level, side=plan.side, length=plan.length,
                                  outer_diameter=plan.outer_diameter, axis=plan.axis.tolist(),
                                  schematic=True, model_version=r.model_version)
        self.token = self.scene_token()
        for canvas in self.canvases():
            canvas.show_comparison([(self.proxy.screwModel, GREEN, 3)], (plan.entry+plan.tip)/2)
        self.present()
        self.host.switchToPage2()
        s.pl.render()

    def restore_plan(self):
        self.check_scene()
        if not self.saved or self.scene.reviewPanel.job:
            return
        s = self.scene
        s.pl.remove_actor(s.screwModelActor, reset_camera=False)
        for name, value in self.saved.items():
            setattr(s, name, value)
        self.saved = None
        s.screwModelActor.SetVisibility(True)
        s._reviewRevision += 1
        s.reviewPanel.reset_scene()
        s.leftBar.setPointInfo(s.picked_point)
        s.updateReviewBar()
        self.reset()
        self.host.switchToPage2()
        self.read_pose()
        s.pl.render()
