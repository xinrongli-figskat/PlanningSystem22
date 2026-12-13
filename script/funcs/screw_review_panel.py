"""Qt presentation and background execution for single-screw review packages."""
import csv
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PyQt5.QtCore import Qt, QProcess, QProcessEnvironment, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QLineEdit,
                             QPushButton, QComboBox, QCheckBox, QScrollArea, QStackedWidget, QFileDialog)

from funcs.review_inputs import (PROJECT, REVIEW_ROOT, DECISIONS, KINDS, proposed_geometry,
                                 stage_request)
from planning.batch_inputs import ID
from planning.screw_review import read_json


class SnapshotThread(QThread):
    def __init__(self, root, args, parent):
        super().__init__(parent)
        self.root, self.args = root, args
        self.paths, self.error = None, None

    def run(self):
        try:
            self.paths = stage_request(self.root, **self.args)
        except Exception as exc:
            self.error = str(exc)


def label(text=""):
    item = QLabel(text)
    item.setTextFormat(Qt.PlainText)
    item.setWordWrap(True)
    item.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return item


class ScrewReviewPanel(QWidget):
    back = pyqtSignal()
    recordsChanged = pyqtSignal()


    def __init__(self, scene, root=REVIEW_ROOT):
        super().__init__()
        self.scene, self.root = scene, Path(root)
        self.token = None
        self.generation = 0
        self.job = None
        self.worker = None
        self.package = None
        self.loaded_token = None
        self.origin = ""
        self.picture = QPixmap()
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        header.addWidget(label("钉道复核"), 1)
        self.backButton = QPushButton("返回三维置钉")
        self.backButton.clicked.connect(self.back)
        header.addWidget(self.backButton)
        layout.addLayout(header)
        self.status = label()
        layout.addWidget(self.status)
        scroller = QScrollArea()
        scroller.setWidgetResizable(True)
        self.pages = QStackedWidget()
        scroller.setWidget(self.pages)
        layout.addWidget(scroller)
        setup = QWidget()
        form = QFormLayout(setup)
        self.pages.addWidget(setup)
        self.requirements = label()
        form.addRow(self.requirements)
        self.fields = {}
        for key, name in (("case_id","病例研究号"), ("screw_id","钉号"), ("level","节段"),
                          ("side","患者侧别"), ("operator","录入者代号"), ("start","钉杆起点 LPS (mm)"),
                          ("tip","钉尖 LPS (mm)"), ("diameter","螺钉外径 (mm)"),
                          ("inner","内径（可留空，mm）")):
            if key == "side":
                self.side = QComboBox()
                self.side.addItems(["请选择", "L", "R"])
                form.addRow(name, self.side)
            else:
                self.fields[key] = QLineEdit()
                form.addRow(name, self.fields[key])
        maskrow = QHBoxLayout()
        self.mask = QLineEdit()
        choose = QPushButton("选择掩膜…")
        choose.clicked.connect(self.choose_mask)
        maskrow.addWidget(self.mask, 1)
        maskrow.addWidget(choose)
        form.addRow("整椎二值掩膜", maskrow)
        swap = QPushButton("交换起点与钉尖")
        swap.clicked.connect(self.swap)
        form.addRow(swap)
        self.confirm = QCheckBox("已核对当前模板的钉杆起点、钉尖方向、规格与术前 CT 空间")
        form.addRow(self.confirm)
        for key in ("start", "tip", "diameter", "inner"):
            self.fields[key].textChanged.connect(lambda _: self.confirm.setChecked(False))
        self.generate = QPushButton("生成当前候选的复核包")
        self.generate.clicked.connect(self.prepare_scene)
        form.addRow(self.generate)
        self.importButton = QPushButton("导入独立复核资料（case.json）…")
        self.importButton.clicked.connect(self.choose_case)
        form.addRow(self.importButton)

        detail = QWidget()
        self.pages.addWidget(detail)
        content = QVBoxLayout(detail)
        self.identity = label()
        content.addWidget(self.identity)
        self.overlay = QLabel()
        self.overlay.setAlignment(Qt.AlignCenter)
        self.overlay.setMinimumWidth(100)
        from PyQt5.QtWidgets import QSizePolicy
        self.overlay.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        content.addWidget(self.overlay)
        self.anatomy = label()
        content.addWidget(self.anatomy)
        self.final = label()
        content.addWidget(self.final)
        self.controls = QWidget()
        verdict = QFormLayout(self.controls)
        self.reviewer, self.reason = QLineEdit(), QLineEdit()
        self.choice = QComboBox()
        self.choice.addItem("请选择复核结论", None)
        for key, name in DECISIONS.items():
            self.choice.addItem(name, key)
        verdict.addRow("复核者代号", self.reviewer)
        verdict.addRow("结论", self.choice)
        verdict.addRow("影像依据或调整理由", self.reason)
        self.submit = QPushButton("确认复核结论")
        self.submit.clicked.connect(self.decide)
        verdict.addRow(self.submit)
        content.addWidget(self.controls)
        self.newInput = QPushButton("返回复核资料")
        self.newInput.clicked.connect(self.edit_inputs)
        content.addWidget(self.newInput)
        content.addStretch()
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.finished.connect(self.process_finished)
        self.process.errorOccurred.connect(self.process_error)

    def current_token(self):
        return self.scene.review_token()

    def detach(self):
        self.generation += 1
        self.package = self.loaded_token = None
        self.status.clear()
        self.picture = QPixmap()
        self.overlay.clear()
        self.pages.setCurrentIndex(0)

    def reset_scene(self):
        self.detach()
        self.token = None
        for edit in self.fields.values():
            edit.clear()
        self.side.setCurrentIndex(0)
        self.mask.clear()
        self.confirm.setChecked(False)

    def open_scene(self):
        token = self.current_token()
        if self.package and self.loaded_token == token and self.origin == "当前规划候选":
            self.open_package(self.package, self.origin, token)
            return
        self.edit_inputs()

    def edit_inputs(self):
        self.detach()
        now = self.current_token()
        changed = self.token != now
        self.token = now
        ct = getattr(self.scene, "sitk_image", None)
        con = self.scene.review_controller()
        if changed:
            self.confirm.setChecked(False)
            for key in ("start", "tip", "diameter", "inner"):
                self.fields[key].clear()
            if con is not None:
                try:
                    points, diameter = proposed_geometry(con)
                    for key, vector in zip(("start", "tip"), points):
                        self.fields[key].setText(", ".join(format(float(x), ".15g") for x in vector))
                    self.fields["diameter"].setText(format(diameter, ".6g"))
                except (ValueError, RuntimeError):
                    pass   # Users can supply independently confirmed endpoints.
        parts = ["来源：当前规划候选。"]
        if self.scene._reviewPoint and con is not None:
            parts.append("新入点待应用。本次复核对象仍是三维视图中已摆放的螺钉。")
        if ct is None:
            parts.append("缺术前 CT，请从病例数据页加载。")
        if con is None:
            parts.append("请加载或重新摆放与当前病例对应的螺钉。")
        if con is not None:
            parts.append("模型 {}，入点来源{}。".format(
                self.scene._reviewModelName, self.scene._reviewPlacement["entry_point_source"]))
            if self.fields["start"].text():
                parts.append("预填坐标和外径来自模型轴线估计，可能包含钉头。请核对或修改后生成。")
            else:
                parts.append("此模板未能估计钉杆坐标。请填写已核实的起点、钉尖与外径。")
        parts.append("需填写病例、钉号、节段、侧别、录入者并选择同网格整椎掩膜。")
        self.requirements.setText(" ".join(parts))
        self.generate.setEnabled(ct is not None and con is not None and self.job is None)
        self.importButton.setEnabled(self.job is None)
        self.status.setText("已有核实位姿或体模资料时，可单独导入 case.json。")

    def swap(self):
        a,b = self.fields["start"],self.fields["tip"]
        av,bv = a.text(),b.text()
        a.setText(bv)
        b.setText(av)
        self.confirm.setChecked(False)

    def choose_mask(self):
        path, _ = QFileDialog.getOpenFileName(self, "同一术前 CT 网格的整椎二值掩膜", "", "影像 (*.mha *.nii *.nii.gz)")
        if path:
            self.mask.setText(path)

    def choose_case(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入独立复核资料", "", "病例资料 (*.json)")
        if path:
            self.start_prepare(imported=path)

    def prepare_scene(self):
        if self.current_token() != self.token:
            self.edit_inputs()
            self.status.setText("场景已变更，请核对新的位姿。")
            return
        try:
            if not self.confirm.isChecked():
                raise ValueError("请先核对起点、钉尖方向和规格。")
            vals = {k:e.text().strip() for k,e in self.fields.items()}
            if not all(ID.fullmatch(vals[k]) for k in ("case_id","screw_id","operator")):
                raise ValueError("研究号、钉号和录入者应为字母开头的研究代号。")
            vals["side"] = self.side.currentText()
            if not vals["level"] or vals["side"] not in ("L","R"):
                raise ValueError("请填写节段并选择侧别。")
            vals["level"] = vals["level"].upper()
            vals["bone_mask"] = self.mask.text().strip()
            if not Path(vals["bone_mask"]).is_file():
                raise ValueError("请选择整椎掩膜文件。")
            pts = np.array([[float(x) for x in vals[k].replace(",", " ").split()] for k in ("start","tip")])
            if pts.shape != (2,3) or not np.isfinite(pts).all():
                raise ValueError("起点与钉尖各需要三个有限 LPS 坐标。")
            vals.update(endpoints=pts, diameter=float(vals["diameter"]),
                        inner_diameter=float(vals["inner"]) if vals["inner"] else None)
            if not np.isfinite(vals["diameter"]) or vals["diameter"] <= 0:
                raise ValueError("请填写有效的螺钉外径。")
            vals["gui_placement"] = dict(self.scene._reviewPlacement,
                template_to_world=self.scene.screwCon.transform_matrix.tolist())
            image = sitk.Image(self.scene.sitk_image)
        except (ValueError, TypeError, AttributeError) as exc:
            self.status.setText(str(exc))
            return
        self.start_prepare(image=image, values=vals)

    def begin(self, kind, origin):
        self.job = dict(kind=kind, generation=self.generation, token=self.current_token(), origin=origin)
        self.pages.setEnabled(False)


    def start_prepare(self, **args):
        if self.job:
            return
        self.begin("prepare", "独立导入资料" if "imported" in args else "当前规划候选")
        self.status.setText("正在校验输入并保存本机快照…")
        self.worker = SnapshotThread(self.root, args, self)
        self.worker.finished.connect(self.snapshot_finished)
        self.worker.start()

    def attached(self):
        return self.job["generation"] == self.generation and self.job["token"] == self.current_token()

    def snapshot_finished(self):
        worker = self.worker
        self.worker = None
        worker.deleteLater()
        if worker.error:
            self.finish(worker.error)
            return
        spec, package = worker.paths
        self.job["package"] = package
        if (package/"pending.json").is_file():
            self.finish()
            return
        if self.attached():
            self.status.setText("正在生成沿轴正交切面和特征分区…")
        self.launch(["prepare", "--case", str(spec), "--out", str(package)])

    def launch(self, args):
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(str(PROJECT))
        self.process.start(str(PROJECT/"runtime"/"python.exe"), ["-B","-m","planning.screw_review"] + args)

    def process_error(self, err):
        if err == QProcess.FailedToStart and self.job:
            self.finish(self.process.errorString())

    def process_finished(self, code, status):
        msg = bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace").strip()
        if self.job:
            self.finish("" if code == 0 and status == QProcess.NormalExit else (msg[-1200:] or "复核子进程异常退出"))

    def finish(self, error=""):
        job, attached = self.job, self.attached()
        self.job = None
        self.pages.setEnabled(True)
        self.importButton.setEnabled(True)

        if not error:
            self.recordsChanged.emit()
        if attached:
            if error:
                self.status.setText("未完成：" + error)
            else:
                self.open_package(job["package"], job["origin"], job["token"])
        elif self.pages.currentIndex() == 0:
            self.edit_inputs()
            self.status.setText("上一次任务属于先前打开的资料，请在规划结果中查看。"
                                if not error else "先前输入的任务失败：" + error)

    def open_package(self, package, origin="规划结果", token=None):
        try:
            package = Path(package)
            pending = read_json(package/"pending.json")
            ids, f4 = pending["identity"], pending["f4"]
            image = QPixmap(str(package/"overlay.png"))
            if image.isNull():
                raise ValueError("复核叠图无法读取")
            end = package/"decision"/"decision.json"
            finished = end.is_file()
            regions = read_json(package/"regions"/"regions.json")
            plan = regions["plan"]
            interval = regions["zone_intervals_mm"].get("f2")
            f2 = ("{:.2f} 至 {:.2f} mm".format(*interval)
                  if interval and all(x is not None for x in interval) else "未产出")
            text = ""
            if finished:
                record = read_json(end)
                text = "{}　复核者 {}　依据：{}".format(DECISIONS[record["decision"]], record["reviewer"], record["reason"])
                if record["batch"]:
                    csvpath = end.parent/record["batch"]/"features.csv"
                    with csvpath.open(encoding="utf-8-sig",newline="") as stream:
                        row = next(csv.DictReader(stream))
                    text += "\nF2 均值：{} HU　有效体积 {} mm³".format(
                        row["f2_transition_hu"] or "未产出", row["f2_valid_volume_mm3"] or "未产出")
                    geometry = row["geometry_status"]
                    if geometry == "flagged":
                        geometry = "有几何报警（flagged）"
                    text += "\n几何检查：{}　质控：{}\n逐钉表：{}".format(geometry,row["qc_flags"],csvpath)
            self.status.setText(origin + ("　·　复核已结束" if finished else "　·　待复核"))
            self.identity.setText("{} / {}　{} {}　｜　{}　｜　录入者 {}".format(
                ids["case_id"],ids["screw_id"],ids["level"],ids["side"],KINDS[ids["pose_kind"]],pending["operator"]))
            self.identity.setText(self.identity.text() + "　｜　长度 {:.2f} mm　外径 {:.2f} mm".format(
                plan["length_mm"], plan["outer_diameter_mm"]))
            self.picture = image
            self.pages.setCurrentIndex(1)
            self.resize_overlay()
            junctions = pending["junctions"]
            self.anatomy.setText("F2 取样范围：" + f2 + "　交界位置：{}　左侧 {}　右侧 {}\nF4：{}　有效体素 {}　有效体积 {} mm³".format(
                self.number(pending["landmarks"]["t_pb_mm"], "mm"), junctions.get("left"), junctions.get("right"),
                self.number(f4["f4_body_hu"], "HU"),f4["f4_n"],f4["f4_valid_volume_mm3"]))
            self.final.setText(text)
            self.final.setVisible(finished)
            self.controls.setVisible(not finished)
            self.reviewer.clear()
            self.reason.clear()
            self.choice.setCurrentIndex(0)
            self.package,self.loaded_token,self.origin = package,token,origin
        except (KeyError, StopIteration, OSError, ValueError) as exc:
            self.detach()
            self.status.setText("无法打开复核包：" + str(exc))

    @staticmethod
    def number(value, unit):
        return "未产出" if value is None else "{:.2f} {}".format(value,unit)

    def resize_overlay(self):
        if not self.picture.isNull():
            self.overlay.setPixmap(self.picture.scaledToWidth(max(120,self.width()-65), Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resize_overlay()

    def decide(self):
        if self.job or not self.package:
            return
        if self.origin == "当前规划候选" and self.loaded_token != self.current_token():
            self.edit_inputs()
            self.status.setText("位姿或病例发生变化，请重新生成复核包。")
            return
        decision, reviewer, reason = self.choice.currentData(), self.reviewer.text().strip(), self.reason.text().strip()
        if not decision or not ID.fullmatch(reviewer) or not reason:
            self.status.setText("请选择结论，并填写复核者代号与理由。")
            return
        self.begin("decide",self.origin)
        self.job["package"] = self.package
        self.status.setText("正在记录决定" + ("并正式导出逐钉表…" if decision == "accept" else "…"))
        self.launch(["decide","--package",str(self.package),"--decision",decision,"--reviewer",reviewer,"--reason",reason])

