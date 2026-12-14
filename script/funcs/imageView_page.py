from PyQt5.QtCore import Qt, QCoreApplication, pyqtSignal, QThread
# from PyQt5.QtWidgets import (
#     QWidget, QFrame, QMessageBox,
#     QProgressDialog, QMenu
# )
from PyQt5.QtWidgets import (
    QWidget, QFrame, QMessageBox,
    QProgressDialog, QMenu, QFileDialog
)
from PyQt5.QtGui import QCursor
import pyvista as pv
from pyvistaqt import QtInteractor
import numpy as np
import time
import math
import pickle
import os
import vtkmodules.all as vtk
import SimpleITK as sitk
import qtawesome as qta

from funcs.sitk2vtk import sitk2vtk
from funcs.leftBarWidget import LeftBarWidget
from PyQt5.QtWidgets import QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QStackedWidget
from funcs.review_inputs import REVIEW_ROOT
from funcs.screw_review_panel import ScrewReviewPanel
from funcs.imageViewWidget import ImageViewWidget
from funcs.screwController import ScrewController
import funcs.qt_objects as QtO
from funcs.ai.inference import predict_entry_point
from funcs.biomechanics.hu_mechanical_score import evaluate_screw_mechanical_stability
from funcs.biomechanics.pullout_surrogate_model import estimate_pullout_force_varghese_surrogate
from funcs.fea.fea_preprocess_exporter import export_fea_preprocess_data

# from time import perf_counter
from numba import jit


class ImageViewPage(QWidget):
    # DataFormat: name,(x_deg,y_deg),x_data,y_data
    sendChartDataSignal = pyqtSignal(str, tuple, np.ndarray, np.ndarray)
    showDegAndPointSignal = pyqtSignal(tuple, list)
    manualCalcResultSignal = pyqtSignal(str)
    planningReset = pyqtSignal()

    def __init__(self, review_root=REVIEW_ROOT):
        super().__init__()
        # create Widgets
        self.frame = QFrame()
        # add the pyvista interactor object
        self.pl = MyInteractor(self.frame)
        self.pl.add_axes(viewport=(0.8, 0.8, 1, 1))  # 右上角的坐标轴
        self.leftBar = LeftBarWidget(self)
        self.leftBar.togglePointSelectSignal.connect(self.toggle_pointpick)
        self.leftBar.automationSignal.connect(self.automationScrew)
        self.leftBar.loadScrewtoViewSignal.connect(self.loadScrewtoView)
        self.leftBar.updatePlanningParamsSignal.connect(self.setPlanningParams)
        self.leftBar.passMeshtoPlotterSignal.connect(self.addSegmentMeshtoView)
        self.leftBar.manualLoadScrewtoViewSignal.connect(
            self.manualLoadScrewtoView)
        self.leftBar.manualScrewCellCubeResultSignal.connect(
            self.showManualScrewCellCubeResult)
        self.leftBar.manualScrewPointsResultSignal.connect(
            self.showManualScrewPointsResult)
        self.manualCalcResultSignal.connect(self.leftBar.setManualResult)
        self.leftBar.manualCalcSignal.connect(self.manualCalculation)
        self.leftBar.aiPredictSignal.connect(self.predictEntryPoint)
        self.leftBar.mechanicalStabilitySignal.connect(
            self.evaluateMechanicalStability)
        self.leftBar.pulloutSurrogateSignal.connect(
            self.evaluatePulloutSurrogate)
        self.scrollAreaWidget = QtO.new_widget()
        self.scrollAreaLayout = QtO.new_layout(
            self.scrollAreaWidget, no_spacing=True)
        self.scrollAreaLayout.addWidget(self.leftBar)
        # self.scrollAreaWidget.setObjectName('scrollAreaWidget')
        # self.scrollAreaWidget.setStyleSheet(
        #     'QWidget#scrollAreaWidget{background-color:transparent;}')  # 仅设置区域控件为透明背景，控件不受影响
        self.Scroll_Area = QtO.new_scroll(self.scrollAreaWidget)
        # self.Scroll_Area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.leftBar.setFixedWidth(300)
        self.Scroll_Area.setFixedWidth(320)
        self.Scroll_Area.setFrameShape(QFrame.NoFrame)
        self.Scroll_Area.setStyleSheet(
            "QScrollArea {background-color:transparent;}")  # 包括上方StyleSheet，同时设置才可生效

        self.rightView = ImageViewWidget(self.pl)
        self.pl.changeViewSignal.connect(self.rightView.toggleView)
        self.pl.clearViewSignal.connect(self.clear3DView)
        self.rightView.toggleView()  # 默认设置为置钉3D视图

        self._reviewPoint = None
        self._reviewModelName = ""
        self._reviewPlacement = None
        self._reviewRevision = 0
        self._reviewScrewBound = False
        self.reviewStack = QStackedWidget()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.reviewStack)
        planning = QWidget()
        self.reviewStack.addWidget(planning)
        hlayout = QHBoxLayout(planning)
        hlayout.addWidget(self.Scroll_Area)
        viewport = QVBoxLayout()
        hlayout.addLayout(viewport, 1)
        viewport.addWidget(self.rightView, 1)
        footer = QHBoxLayout()
        self.reviewStatus = QLabel()
        self.reviewStatus.setWordWrap(True)
        self.reviewButton = QPushButton("复核当前钉道…")
        self.reviewButton.clicked.connect(self.showCurrentReview)
        footer.addWidget(self.reviewStatus, 1)
        footer.addWidget(self.reviewButton)
        self.planningFooter = footer
        self.planningLayout = hlayout
        viewport.addLayout(footer)
        self.reviewPanel = ScrewReviewPanel(self, review_root)
        self.reviewStack.addWidget(self.reviewPanel)
        self.reviewPanel.back.connect(self.returnToPlanning)
        hlayout.setContentsMargins(2, 2, 2, 2)
        # 状态初始值
        self.pickpoint_actor = None
        self.picked_point = None
        self.image_grid = None
        self.boneModel = None
        self.boneModelActor = None
        self.screwModelActor = None
        self.result_actor = None
        self.screwCon = None
        self.imageViewpl = pv.Plotter(off_screen=True)
        self.screw_solution_deg = []
        self.screw_solution_value = []
        self.screw_solution_data = []
        # 初始化规划参数
        self.X_Range = 10
        self.Y_Range = 10
        self.Planning_Precision = 1.0
        self.screwLength = 40
        # Manual Screw Param
        self.isManualScrewStyleChange = False
        # Debug
        self.Scroll_Area.hide()

        # new
        # 初始化测量微件列表new
        self.measure_widgets_list = []
        self.leftBar.opacitySignal.connect(self.setBoneOpacity)
        # self.leftBar.measureSignal.connect(self.toggleMeasurement)
        self.leftBar.addMeasureSignal.connect(self.addMeasurement)
        self.leftBar.undoMeasureSignal.connect(self.undoMeasurement)
        self.leftBar.clearMeasureSignal.connect(self.clearAllMeasurements)  # 测量信号连接new
        self.leftBar.screenshotSignal.connect(self.saveScreenshot)
        self.leftBar.safetyCheckSignal.connect(self.toggleSafetyVisualization)

        self.original_screw_colors = None # 存储螺钉原始颜色new

        # AI自动置钉点预测相关new
        self.aiPredictPoint = None
        self.aiPredictActor = None
        self.AUTO_LOAD_SCREW = False
        self.lastMechanicalStabilityResult = None

        self.updateReviewBar()

    def review_controller(self):
        return self.screwCon if self._reviewScrewBound else None

    def review_token(self):
        con = self.review_controller()
        matrix = tuple(con.transform_matrix.ravel()) if con is not None else ()
        return self._reviewRevision, matrix

    def updateReviewBar(self):
        ct = getattr(self, "sitk_image", None)
        screw = ("当前螺钉 " + self._reviewModelName) if self.review_controller() is not None else "待加载当前螺钉"
        text = "{}　·　{}".format("术前 CT 已加载" if ct is not None else "待加载术前 CT", screw)
        if self._reviewPoint:
            source, xyz = self._reviewPoint
            text += "　·　{}入点 {} 待应用".format(source, ", ".join("{:.1f}".format(v) for v in xyz))
        self.reviewStatus.setText(text)

    def markReviewPoint(self, source, point):
        self._reviewPoint = source, tuple(point)
        self.updateReviewBar()

    def invalidateReview(self):
        self.planningReset.emit()
        self._reviewPoint = None
        self._reviewRevision += 1
        self._reviewScrewBound = False
        self.reviewPanel.reset_scene()
        self.reviewStack.setCurrentIndex(0)
        self.updateReviewBar()

    def showCurrentReview(self):
        self.reviewPanel.open_scene()
        self.reviewStack.setCurrentWidget(self.reviewPanel)

    def returnToPlanning(self):
        if self.reviewPanel.job:
            self.reviewPanel.detach()
        self.reviewStack.setCurrentIndex(0)
        self.updateReviewBar()

    def openReviewRecord(self, path):
        self.reviewPanel.detach()
        self.reviewPanel.open_package(path)
        self.reviewStack.setCurrentWidget(self.reviewPanel)

    def switchImgMenu(self, show: bool):
        if show:
            self.Scroll_Area.show()
        else:
            self.Scroll_Area.hide()

    def loadCTtoView(self, sitk_image: sitk.SimpleITK.Image, metaData: list):
        # sitk_image = sitk.DICOMOrient(sitk_image, desiredCoordinateOrientation='LPS')
        # sitk_image.SetOrigin([0, 0, 0])
        self.invalidateReview()
        self.leftBar.pointPicked = []
        self.leftBar.insertPositionCordLabel.setText("待选择入点")
        if getattr(self, "sitk_image", None) is not None and self.sitk_image is not sitk_image:
            self.boneNeedsReload = True
        self.sitk_image = sitk_image
        self.updateReviewBar()
        self.syntheticCase = bool(len(metaData) and metaData[0] == "synthetic")
        self.leftBar.setMetaData(list(metaData) + [""] * max(0, 3-len(metaData)))
        vtk_image = sitk2vtk(sitk_image)
        self.leftBar.setInputImg(vtk_image)
        self.imageOrigin = vtk_image.GetOrigin()
        self.imageSpacing = vtk_image.GetSpacing()
        self.rightView.setup_DicomWidget()
        self.rightView.XZ_Canvas.setup_screen(vtk_image)
        self.rightView.XY_Canvas.setup_screen(vtk_image)
        self.rightView.YZ_Canvas.setup_screen(vtk_image)
        self.rightView.isDicomWidgetSet = True

        self.image_grid = pv.ImageData(vtk_image)
        self.image_grid.rename_array(self.image_grid.array_names[0], 'values')
        # self.image_grid = image_grid.cast_to_rectilinear_grid()
        # self.pl.add_mesh_slice_orthogonal(self.r_grid) # 此操作极慢
        # self.ax_aspect = y_spacing/x_spacing  # y/x
        # # self.sag_aspect = y_spacing/z_spacing #y/z
        # self.cor_aspect = z_spacing/x_spacing  # z/x
        # self.sag_aspect = z_spacing/x_spacing  # z/x
        # self.adjust_slice_widget.enableWidgets(shape)
        QMessageBox.information(
            self, "原始数据读取", "原始CT数据读取成功!", QMessageBox.Ok, QMessageBox.Ok)

    def loadModeltoView(self, model: pv.PolyData):
        self.invalidateReview()
        self.boneModel = model
        self.boneNeedsReload = False
        if self.boneModelActor is not None:
            self.pl.remove_actor(self.boneModelActor)
        self.boneModelActor = self.pl.add_mesh(model, color='tan', opacity=0.6)
        QMessageBox.information(
            self, "模型加载", "3D模型加载成功！", QMessageBox.Ok, QMessageBox.Ok)

    def loadScrewtoView(self, screwPath: str, point: list):
        selected_point = self._reviewPoint
        self.invalidateReview()
        self._reviewPoint = selected_point
        if self.screwModelActor is not None:
            self.pl.remove_actor(self.screwModelActor)
        if self.result_actor is not None:
            self.clearResult()
        try:
            self.screwModel = pv.read(screwPath)
            self._reviewModelName = os.path.basename(screwPath)
        except Exception:
            print('文件格式可能不受支持')
            return
        # 计算bounding Box
        # obb = self.screwModel.obbTree
        # from vtkmodules.all import vtkPolyData
        # pd = vtkPolyData()
        # obb.GenerateRepresentation(0,pd)
        # pvPd = pv.PolyData(pd)
        # self.pl.add_mesh(pvPd,style='wireframe')
        # self.screwModelActor = self.pl.(
        #     self.screwModel, reset_camera=False)
        self.transform_screw_to_insert_point(point)
        # QMessageBox.information(
        #     self, "模型加载", "螺钉加载成功！", QMessageBox.Ok, QMessageBox.Ok)

    def manualLoadScrewtoView(self, screwPath: str):
        if self.boneModel is None:
            print('Bone Model not found,Please Load Bone Model first!')
            QMessageBox.warning(
                self, "数据出错", "骨骼3D模型尚未读取", QMessageBox.Ok, QMessageBox.Ok)
            return
        self.loadScrewtoView(screwPath, [0, 0, 0])

    def loadScrewDatatoView(self, screwModelData: pv.PolyData):
        self.invalidateReview()
        if self.screwModelActor is not None:
            self.pl.remove_actor(self.screwModelActor)
        if self.result_actor is not None:
            self.clearResult()
        self._reviewModelName = "归档网格"
        self.screwModel = screwModelData
        self.transform_screw_to_insert_point([0, 0, 0])

    def loadArchivePickletoView(self, pklPath: str):
        # 从gen_pickle程序生成的pkl数据文件中读取数据
        if pklPath == '':
            return
        print('Pickle Opened:', pklPath)
        with open(pklPath, 'rb') as f:
            [sitk_image, boneModel, metaData, screwModel] = pickle.load(f)
            # TODO: 加载数据后，检测数据类型，确保数据可用
            self.loadCTtoView(sitk_image, metaData)
            self.loadModeltoView(boneModel)
            self.loadScrewDatatoView(screwModel)
        QMessageBox.information(
            self, "数据加载", "Pickle数据加载成功！", QMessageBox.Ok, QMessageBox.Ok)

    def showManualScrewCellCubeResult(self):
        if self.image_grid is None:
            print('CT_Data not found,Please Read CT data first!')
            QMessageBox.warning(
                self, "数据出错", "原始CT数据尚未读取", QMessageBox.Ok, QMessageBox.Ok)
            return
        if self.screwCon is None:
            print('Screw not Load,Please Load screw first!')
            QMessageBox.warning(
                self, "数据出错", "螺钉尚未加载", QMessageBox.Ok, QMessageBox.Ok)
            return
        self.computeResult(show_intersection_cell=True)

    def showManualScrewPointsResult(self):
        if self.image_grid is None:
            print('CT_Data not found,Please Read CT data first!')
            QMessageBox.warning(
                self, "数据出错", "原始CT数据尚未读取", QMessageBox.Ok, QMessageBox.Ok)
            return
        if self.screwCon is None:
            print('Screw not Load,Please Load screw first!')
            QMessageBox.warning(
                self, "数据出错", "螺钉尚未加载", QMessageBox.Ok, QMessageBox.Ok)
            return
        self.computeResult(show_intersection_points=True)

    def manualCalculation(self):
        if self.image_grid is None:
            print('CT_Data not found,Please Read CT data first!')
            QMessageBox.warning(
                self, "数据出错", "原始CT数据尚未读取", QMessageBox.Ok, QMessageBox.Ok)
            return
        if self.boneModel is None:
            print('Bone Model not found,Please Load Bone Model first!')
            QMessageBox.warning(
                self, "数据出错", "骨骼3D模型尚未读取", QMessageBox.Ok, QMessageBox.Ok)
            return
        if self.screwCon is None:
            print('Screw not Load,Please Load screw first!')
            QMessageBox.warning(
                self, "数据出错", "螺钉尚未加载", QMessageBox.Ok, QMessageBox.Ok)
            return
        avg_list = self.computeResult(send_graph=False, border_detection=False)
        if avg_list is None: # 出现错误返回
            return
        avg = np.mean(avg_list, dtype=np.float64)
        mid = np.median(avg_list)
        self.manualCalcResultSignal.emit(str(round(avg, 2)))

    def evaluateMechanicalStability(self):
        print("========== Mechanical Stability Evaluation ==========")
        print("STEP1 check inputs")

        sitk_image = getattr(self, "sitk_image", None)
        bone_model = self.boneModel
        screw_model = None
        if self.screwCon is not None and getattr(self.screwCon, "screwModel", None) is not None:
            screw_model = self.screwCon.screwModel
        else:
            screw_model = getattr(self, "screwModel", None)

        if sitk_image is None or bone_model is None or screw_model is None:
            QMessageBox.warning(
                self,
                "提示",
                "请先加载 CT 图像、骨骼模型和螺钉模型",
                QMessageBox.Ok,
                QMessageBox.Ok)
            return

        try:
            print("STEP2 run evaluation")
            result = evaluate_screw_mechanical_stability(
                sitk_image,
                bone_model,
                screw_model)
            self.lastMechanicalStabilityResult = result
            QCoreApplication.processEvents()

            screw_design_params = None
            screw_designer = getattr(self.leftBar, "screwDesigner", None)
            if screw_designer is not None and hasattr(screw_designer, "getScrewDesignParams"):
                try:
                    screw_design_params = screw_designer.getScrewDesignParams()
                except Exception as exc:
                    print("[FEA-PREPROCESS] screw design params unavailable:", exc)

            fea_json_path = export_fea_preprocess_data(
                result=result,
                sitk_image=sitk_image,
                bone_model=bone_model,
                screw_model=screw_model,
                output_dir="result",
                screw_design_params=screw_design_params)
            if fea_json_path:
                print("[FEA-PREPROCESS] json path:", fea_json_path)
            QCoreApplication.processEvents()

            print("STEP3 update UI")
            print("[PULLOUT-UI] update pullout risk fields")
            print("screw_total_length_mm:", result.get("screw_total_length_mm"))
            print("embedded_length_mm:", result.get("embedded_length_mm"))
            print("embedded_length_ratio:", result.get("embedded_length_ratio"))
            print("pullout_resistance_score:", result.get("pullout_resistance_score"))
            print("pullout_risk_level:", result.get("pullout_risk_level"))
            print("[PULLOUT-FORCE-UI] update pullout force fields")
            print("pullout_force_index:", result.get("pullout_force_index"))
            print("estimated_pullout_force_n:", result.get("estimated_pullout_force_n"))
            print("pullout_force_level:", result.get("pullout_force_level"))
            print("pullout_force_risk:", result.get("pullout_force_risk"))
            print("[LONG-TERM-UI] update long term stability fields")
            print("long_term_stability_score:", result.get("long_term_stability_score"))
            print("long_term_stability_level:", result.get("long_term_stability_level"))
            print("long_term_loosening_risk:", result.get("long_term_loosening_risk"))

            def _display_float(field_name, digits=2, suffix=""):
                value = result.get(field_name)
                if value is None:
                    return "暂无数据"
                try:
                    return ("{0:." + str(digits) + "f}{1}").format(float(value), suffix)
                except Exception:
                    return "暂无数据"

            def _display_percent(field_name):
                value = result.get(field_name)
                if value is None:
                    return "暂无数据"
                try:
                    return "{0:.2f}%".format(float(value) * 100.0)
                except Exception:
                    return "暂无数据"

            def _display_text(field_name):
                value = result.get(field_name)
                if value is None or value == "":
                    return "暂无数据"
                return str(value)
            result_text = (
                "综合稳定性评分：{mechanical_score:.2f}\n"
                "HU加权接触评分：{hu_weighted_contact_score:.2f}\n"
                "皮质骨支撑比例：{cortical_support_ratio:.2f}\n"
                "安全距离评分：{safety_distance_score:.2f}\n"
                "平均接触HU：{mean_contact_hu:.0f}\n"
                "接触体素数：{contact_voxel_count}\n"
                "风险等级：{risk_level}"
            ).format(**result)
            result_text = result_text + (
                "\n\n螺钉抗拔出风险评分\n"
                "螺钉总长度：{0}\n"
                "有效骨内包埋长度：{1}\n"
                "骨内包埋比例：{2}\n"
                "骨内平均 HU：{3}\n"
                "抗拔出稳定性评分：{4}\n"
                "拔出风险等级：{5}"
            ).format(
                _display_float("screw_total_length_mm", 2, " mm"),
                _display_float("embedded_length_mm", 2, " mm"),
                _display_percent("embedded_length_ratio"),
                _display_float("embedded_mean_hu", 2),
                _display_float("pullout_resistance_score", 2),
                _display_text("pullout_risk_level"))
            result_text = result_text + (
                "\n\n螺钉拔出力估算结果\n"
                "拔出力估算指数：{0}\n"
                "参考拔出力估算值：{1}\n"
                "抗拔出能力等级：{2}\n"
                "拔出风险等级：{3}\n"
                "骨内HU归一化值：{4}\n"
                "结果说明：{5}"
            ).format(
                _display_float("pullout_force_index", 4),
                _display_float("estimated_pullout_force_n", 2, " N"),
                _display_text("pullout_force_level"),
                _display_text("pullout_force_risk"),
                _display_float("normalized_embedded_hu", 4),
                _display_text("pullout_force_comment"))
            result_text = result_text + (
                "\n\n螺钉远期稳定性风险评估结果\n"
                "远期稳定性评分：{0}\n"
                "远期稳定性等级：{1}\n"
                "远期松动风险等级：{2}\n"
                "结果说明：{3}"
            ).format(
                _display_float("long_term_stability_score", 4),
                _display_text("long_term_stability_level"),
                _display_text("long_term_loosening_risk"),
                _display_text("long_term_risk_comment"))
            result_text = self._formatMechanicalStabilityResultText(result)
            export_path = self.exportMechanicalStabilityResult(
                result,
                sitk_image,
                bone_model,
                screw_model)
            if export_path:
                result_text = result_text + "\n\n导出文件：{0}".format(export_path)
            self.leftBar.setMechanicalStabilityResult(result_text)
            QCoreApplication.processEvents()

            print("STEP4 update visualization")
            risk_level = result.get("risk_level", "high")
            risk_colors = {
                "low": (0.0, 0.8, 0.0),
                "medium": (1.0, 0.9, 0.0),
                "high": (1.0, 0.0, 0.0),
            }
            color = risk_colors.get(risk_level, risk_colors["high"])
            if self.screwModelActor is not None:
                mapper = self.screwModelActor.GetMapper()
                if mapper is not None:
                    mapper.ScalarVisibilityOff()
                self.screwModelActor.GetProperty().SetColor(color)
                self.pl.render()
            elif screw_model is not None:
                self.screwModelActor = self.pl.add_mesh(
                    screw_model,
                    color=color,
                    reset_camera=False)
            QCoreApplication.processEvents()

            print("STEP5 done")
            if export_path:
                QMessageBox.information(
                    self,
                    "生物力学稳定性评分",
                    "评分结果已保存至:\n{0}".format(export_path),
                    QMessageBox.Ok,
                    QMessageBox.Ok)
        except Exception as e:
            import traceback
            traceback.print_exc()
            QMessageBox.critical(
                self,
                "生物力学稳定性评分错误",
                f"计算过程出错:\n{str(e)}",
                QMessageBox.Ok,
                QMessageBox.Ok)

    def _formatMechanicalStabilityResultText(self, result):
        def _first_value(*field_names):
            for field_name in field_names:
                value = result.get(field_name)
                if value is not None and value != "":
                    return value
            return None

        def _format_float(value, digits=2, suffix=""):
            if value is None:
                return "暂无"
            try:
                return ("{0:." + str(digits) + "f}{1}").format(float(value), suffix)
            except Exception:
                return "暂无"

        def _format_int(value):
            if value is None:
                return "暂无"
            try:
                return str(int(value))
            except Exception:
                return "暂无"

        def _format_text(value):
            if value is None or value == "":
                return "暂无"
            return str(value)

        def _format_percent(value):
            if value is None:
                return "暂无"
            try:
                return "{0:.2f}%".format(float(value) * 100.0)
            except Exception:
                return "暂无"

        def _format_yes_no(value):
            if value is None:
                return "暂无"
            return "是" if bool(value) else "否"

        def _format_reinsertion(value):
            if value is None:
                return "暂无"
            try:
                return "是" if int(value) == 1 else "否"
            except Exception:
                return "暂无"

        def _format_match(value):
            if value is None:
                return "暂无"
            return "精确实验点" if bool(value) else "邻近实验点插值"

        fea_ready = result.get("fea_ready")
        generated_status = "已生成/见控制台日志" if fea_ready else "暂无"
        geometry_export_status = _first_value(
            "geometry_export_status",
            "fea_geometry_export_status",
            "geometry_files_status")
        volume_mesh_status = _first_value(
            "mesh_status",
            "volume_mesh_status",
            "fea_mesh_status")
        abaqus_template_status = _first_value(
            "abaqus_template_status",
            "inp_template_status")

        return (
            "================================\n"
            "生物力学稳定性综合评估结果\n"
            "================================\n\n"
            "一、影像与几何基础参数\n"
            "--------------------------------\n"
            "平均接触 HU：{mean_contact_hu}\n"
            "骨内平均 HU：{embedded_mean_hu}\n"
            "接触体素数：{contact_voxel_count}\n"
            "皮质骨体素数：{cortical_voxel_count}\n"
            "螺钉总长度：{screw_total_length_mm}\n"
            "有效骨内包埋长度：{embedded_length_mm}\n"
            "骨内包埋比例：{embedded_length_ratio}\n"
            "最小骨表面距离：{min_distance_to_bone_surface}\n\n"
            "二、影像特征抗拔出稳定性评估\n"
            "--------------------------------\n"
            "综合稳定性评分：{mechanical_score}\n"
            "HU 加权接触评分：{hu_weighted_contact_score}\n"
            "皮质骨支撑比例：{cortical_support_ratio}\n"
            "安全距离评分：{safety_distance_score}\n"
            "抗拔出稳定性评分：{pullout_resistance_score}\n"
            "拔出风险等级：{pullout_risk_level}\n\n"
            "说明：\n"
            "该评分综合考虑骨内包埋比例、骨内 HU 值、螺钉-骨接触质量、皮质骨支撑比例及骨壁安全裕度，用于评估当前螺钉路径的相对抗拔出稳定性。\n\n"
            "三、实验数据驱动抗拔出力估算\n"
            "--------------------------------\n"
            "估算抗拔出力：{surrogate_pullout_force_n}\n"
            "模型输入密度：{surrogate_input_density_kg_m3}\n"
            "模型输入深度：{surrogate_input_insertion_depth_percent}\n"
            "估算角度参数：{surrogate_input_angle_deg}（轴向拔出假设）\n"
            "翻修置钉：{surrogate_input_reinsertion}\n"
            "输入范围截断：{surrogate_input_clipped}\n"
            "匹配方式：{surrogate_exact_match}\n\n"
            "说明：\n"
            "该结果基于标准化实验数据建立的抗拔出力估算模型，用于辅助评估当前螺钉路径的潜在固定强度，不等同于患者个体真实拔出实验结果。\n\n"
            "四、远期稳定性风险评估\n"
            "--------------------------------\n"
            "远期稳定性评分：{long_term_stability_score}\n"
            "远期稳定性等级：{long_term_stability_level}\n"
            "远期松动风险等级：{long_term_loosening_risk}\n\n"
            "说明：\n"
            "{long_term_risk_comment}\n\n"
            "五、有限元前处理状态\n"
            "--------------------------------\n"
            "FEA 准备状态：{fea_ready}\n"
            "分析类型：{fea_analysis_type}\n"
            "目标求解器：{fea_solver_target}\n"
            "几何导出状态：{geometry_export_status}\n"
            "体网格状态：{volume_mesh_status}\n"
            "Abaqus 模板状态：{abaqus_template_status}"
        ).format(
            mean_contact_hu=_format_float(result.get("mean_contact_hu"), 2),
            embedded_mean_hu=_format_float(result.get("embedded_mean_hu"), 2),
            contact_voxel_count=_format_int(result.get("contact_voxel_count")),
            cortical_voxel_count=_format_int(result.get("cortical_voxel_count")),
            screw_total_length_mm=_format_float(
                _first_value("screw_total_length_mm", "fea_screw_total_length_mm"), 2, " mm"),
            embedded_length_mm=_format_float(
                _first_value("embedded_length_mm", "fea_embedded_length_mm"), 2, " mm"),
            embedded_length_ratio=_format_percent(
                _first_value("embedded_length_ratio", "fea_embedded_length_ratio")),
            min_distance_to_bone_surface=_format_float(
                result.get("min_distance_to_bone_surface"), 2, " mm"),
            mechanical_score=_format_float(result.get("mechanical_score"), 4),
            hu_weighted_contact_score=_format_float(result.get("hu_weighted_contact_score"), 4),
            cortical_support_ratio=_format_percent(result.get("cortical_support_ratio")),
            safety_distance_score=_format_float(result.get("safety_distance_score"), 4),
            pullout_resistance_score=_format_float(result.get("pullout_resistance_score"), 4),
            pullout_risk_level=_format_text(result.get("pullout_risk_level")),
            surrogate_pullout_force_n=_format_float(result.get("surrogate_pullout_force_n"), 2, " N"),
            surrogate_input_density_kg_m3=_format_float(
                result.get("surrogate_input_density_kg_m3"), 2, " kg/m³"),
            surrogate_input_insertion_depth_percent=_format_float(
                result.get("surrogate_input_insertion_depth_percent"), 2, " %"),
            surrogate_input_angle_deg=_format_float(
                result.get("surrogate_input_angle_deg"), 1, " °"),
            surrogate_input_reinsertion=_format_reinsertion(
                result.get("surrogate_input_reinsertion")),
            surrogate_input_clipped=_format_yes_no(result.get("surrogate_input_clipped")),
            surrogate_exact_match=_format_match(result.get("surrogate_exact_match")),
            long_term_stability_score=_format_float(result.get("long_term_stability_score"), 4),
            long_term_stability_level=_format_text(result.get("long_term_stability_level")),
            long_term_loosening_risk=_format_text(result.get("long_term_loosening_risk")),
            long_term_risk_comment=_format_text(result.get("long_term_risk_comment")),
            fea_ready=_format_yes_no(fea_ready),
            fea_analysis_type=_format_text(result.get("fea_analysis_type")),
            fea_solver_target=_format_text(result.get("fea_solver_target")),
            geometry_export_status=_format_text(geometry_export_status or generated_status),
            volume_mesh_status=_format_text(volume_mesh_status or generated_status),
            abaqus_template_status=_format_text(abaqus_template_status or generated_status))

    def evaluatePulloutSurrogate(self):
        print("=" * 60)
        print("[PULLOUT-SURROGATE-UI] start")
        print("=" * 60)

        result = getattr(self, "lastMechanicalStabilityResult", None)
        if result is None:
            print("[PULLOUT-SURROGATE-UI] no cached mechanical result")
            QMessageBox.warning(
                self,
                "缺少计算结果",
                "请先运行“生物力学稳定性评分”，再进行实验数据驱动抗拔出力估算。",
                QMessageBox.Ok,
                QMessageBox.Ok)
            return

        embedded_mean_hu = result.get("embedded_mean_hu")
        if embedded_mean_hu is None:
            embedded_mean_hu = result.get("pullout_embedded_mean_hu")

        embedded_length_ratio = result.get("embedded_length_ratio")
        if embedded_length_ratio is None:
            embedded_length_ratio = result.get("fea_embedded_length_ratio")

        if embedded_mean_hu is None or embedded_length_ratio is None:
            print("[PULLOUT-SURROGATE-UI] missing embedded_mean_hu or embedded_length_ratio")
            QMessageBox.warning(
                self,
                "缺少输入参数",
                "当前结果中缺少骨内平均HU或骨内包埋比例，请重新运行生物力学稳定性评分。",
                QMessageBox.Ok,
                QMessageBox.Ok)
            return

        try:
            embedded_mean_hu = float(embedded_mean_hu)
            embedded_length_ratio = float(embedded_length_ratio)
            density_kg_m3 = 47.0 + 1.122 * embedded_mean_hu
            insertion_depth_percent = embedded_length_ratio * 100.0
            insertion_angle_deg = 0.0
            reinsertion = 0

            surrogate_result = estimate_pullout_force_varghese_surrogate(
                density_kg_m3=density_kg_m3,
                insertion_depth_percent=insertion_depth_percent,
                insertion_angle_deg=insertion_angle_deg,
                reinsertion=reinsertion,
            )

            surrogate_pullout_force_n = surrogate_result.get("estimated_pullout_force_n")
            input_clipped = surrogate_result.get("input_clipped")
            exact_match = surrogate_result.get("exact_match")

            print("[PULLOUT-SURROGATE-UI] embedded_mean_hu:", embedded_mean_hu)
            print("[PULLOUT-SURROGATE-UI] embedded_length_ratio:", embedded_length_ratio)
            print("[PULLOUT-SURROGATE-UI] density_kg_m3:", density_kg_m3)
            print("[PULLOUT-SURROGATE-UI] insertion_depth_percent:", insertion_depth_percent)
            print("[PULLOUT-SURROGATE-UI] surrogate_pullout_force_n:", surrogate_pullout_force_n)
            print("[PULLOUT-SURROGATE-UI] input_clipped:", input_clipped)
            print("[PULLOUT-SURROGATE-UI] exact_match:", exact_match)
            print("[PULLOUT-SURROGATE-UI] done")

            def _display_float(value, digits=2, suffix=""):
                if value is None:
                    return "暂无数据"
                try:
                    return ("{0:." + str(digits) + "f}{1}").format(float(value), suffix)
                except Exception:
                    return "暂无数据"

            def _yes_no(value):
                return "是" if bool(value) else "否"

            match_text = "精确实验点" if exact_match else "邻近实验点插值"
            surrogate_text = (
                "\n\n实验数据驱动抗拔出力估算\n"
                "--------------------------------\n"
                "估算抗拔出力：{0}\n"
                "模型输入密度：{1}\n"
                "模型输入深度：{2}\n"
                "估算角度参数：{3}（轴向拔出假设）\n"
                "翻修置钉：{4}\n"
                "输入范围截断：{5}\n"
                "匹配方式：{6}\n"
                "结果说明：该结果基于标准化实验数据建立的抗拔出力估算模型，用于辅助评估当前螺钉路径的潜在固定强度，不等同于患者个体真实拔出实验结果。"
            ).format(
                _display_float(surrogate_pullout_force_n, 2, " N"),
                _display_float(surrogate_result.get("density_kg_m3"), 2, " kg/m³"),
                _display_float(surrogate_result.get("insertion_depth_percent"), 2, " %"),
                _display_float(surrogate_result.get("insertion_angle_deg"), 1, " °"),
                _yes_no(surrogate_result.get("reinsertion")),
                _yes_no(input_clipped),
                match_text)

            self.leftBar.appendMechanicalStabilityResult(surrogate_text)
            QCoreApplication.processEvents()
        except Exception as e:
            print("[PULLOUT-SURROGATE-UI] error:", str(e))
            QMessageBox.warning(
                self,
                "计算失败",
                "实验数据驱动抗拔出力估算失败，请查看控制台日志。",
                QMessageBox.Ok,
                QMessageBox.Ok)

    def exportMechanicalStabilityResult(self, result, sitk_image, bone_model, screw_model):
        try:
            result_dir = os.path.join(os.getcwd(), "result")
            os.makedirs(result_dir, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            file_path = os.path.join(
                result_dir,
                "mechanical_stability_result_{0}.txt".format(timestamp))

            def _mesh_count(model, attr_name, vtk_method):
                value = getattr(model, attr_name, None)
                if value is not None:
                    return value
                if hasattr(model, vtk_method):
                    return getattr(model, vtk_method)()
                return 0

            def _export_float(field_name, digits=2, suffix=""):
                value = result.get(field_name)
                if value is None:
                    return "暂无数据"
                try:
                    return ("{0:." + str(digits) + "f}{1}").format(float(value), suffix)
                except Exception:
                    return "暂无数据"

            def _export_percent(field_name):
                value = result.get(field_name)
                if value is None:
                    return "暂无数据"
                try:
                    return "{0:.2f}%".format(float(value) * 100.0)
                except Exception:
                    return "暂无数据"

            def _export_text(field_name):
                value = result.get(field_name)
                if value is None or value == "":
                    return "暂无数据"
                return str(value)

            ct_size = sitk_image.GetSize() if sitk_image is not None else ""
            ct_spacing = sitk_image.GetSpacing() if sitk_image is not None else ""
            bone_points = _mesh_count(bone_model, "n_points", "GetNumberOfPoints")
            bone_cells = _mesh_count(bone_model, "n_cells", "GetNumberOfCells")
            screw_points = _mesh_count(screw_model, "n_points", "GetNumberOfPoints")
            screw_cells = _mesh_count(screw_model, "n_cells", "GetNumberOfCells")
            generated_time = time.strftime("%Y-%m-%d %H:%M:%S")

            content = """基于CT-HU骨密度加权的螺钉力学稳定性评分结果

综合稳定性评分：{mechanical_score:.4f}
HU加权接触评分：{hu_weighted_contact_score:.4f}
皮质骨支撑比例：{cortical_support_ratio:.4f}
安全距离评分：{safety_distance_score:.4f}
平均接触HU：{mean_contact_hu:.2f}
最大接触HU：{max_contact_hu:.2f}
最小接触HU：{min_contact_hu:.2f}
接触体素数：{contact_voxel_count}
皮质骨体素数：{cortical_voxel_count}
最小骨表面距离：{min_distance_to_bone_surface:.4f} mm
风险等级：{risk_level}

CT尺寸：{ct_size}
CT spacing：{ct_spacing}
骨模型点数：{bone_points}
骨模型面片数：{bone_cells}
螺钉模型点数：{screw_points}
螺钉模型面片数：{screw_cells}

生成时间：{generated_time}
""".format(
                mechanical_score=result.get("mechanical_score", 0.0),
                hu_weighted_contact_score=result.get("hu_weighted_contact_score", 0.0),
                cortical_support_ratio=result.get("cortical_support_ratio", 0.0),
                safety_distance_score=result.get("safety_distance_score", 0.0),
                mean_contact_hu=result.get("mean_contact_hu", 0.0),
                max_contact_hu=result.get("max_contact_hu", 0.0),
                min_contact_hu=result.get("min_contact_hu", 0.0),
                contact_voxel_count=result.get("contact_voxel_count", 0),
                cortical_voxel_count=result.get("cortical_voxel_count", 0),
                min_distance_to_bone_surface=result.get("min_distance_to_bone_surface", 0.0),
                risk_level=result.get("risk_level", "high"),
                ct_size=ct_size,
                ct_spacing=ct_spacing,
                bone_points=bone_points,
                bone_cells=bone_cells,
                screw_points=screw_points,
                screw_cells=screw_cells,
                generated_time=generated_time)

            content += """

螺钉抗拔出风险评分结果

螺钉总长度：{0}
有效骨内包埋长度：{1}
骨内包埋比例：{2}
骨内平均 HU：{3}
抗拔出稳定性评分：{4}
拔出风险等级：{5}
""".format(
                _export_float("screw_total_length_mm", 2, " mm"),
                _export_float("embedded_length_mm", 2, " mm"),
                _export_percent("embedded_length_ratio"),
                _export_float("embedded_mean_hu", 2),
                _export_float("pullout_resistance_score", 2),
                _export_text("pullout_risk_level"))

            content += """

螺钉拔出力估算结果

拔出力估算指数：{0}
参考拔出力估算值：{1}
抗拔出能力等级：{2}
拔出风险等级：{3}
骨内HU归一化值：{4}
结果说明：{5}
""".format(
                _export_float("pullout_force_index", 4),
                _export_float("estimated_pullout_force_n", 2, " N"),
                _export_text("pullout_force_level"),
                _export_text("pullout_force_risk"),
                _export_float("normalized_embedded_hu", 4),
                _export_text("pullout_force_comment"))

            content += """

螺钉远期稳定性风险评估结果

远期稳定性评分：{0}
远期稳定性等级：{1}
远期松动风险等级：{2}
结果说明：{3}
模型类型：{4}
是否为参考评分：{5}
有限元扩展说明：{6}
""".format(
                _export_float("long_term_stability_score", 4),
                _export_text("long_term_stability_level"),
                _export_text("long_term_loosening_risk"),
                _export_text("long_term_risk_comment"),
                _export_text("long_term_model"),
                _export_text("long_term_is_reference_score"),
                _export_text("long_term_fea_note"))

            with open(file_path, "w", encoding="utf-8-sig") as f:
                f.write(content)
            print("Mechanical stability result saved:", file_path)
            return file_path
        except Exception as e:
            import traceback
            print("Mechanical stability result export failed:", e)
            traceback.print_exc()
            QMessageBox.warning(
                self,
                "生物力学稳定性评分",
                "评分已完成，但结果导出失败:\n{0}".format(str(e)),
                QMessageBox.Ok,
                QMessageBox.Ok)
            return None

    def addSegmentMeshtoView(self, mesh):
        self.invalidateReview()
        self.boneModel = mesh
        if self.boneModelActor is not None:
            self.pl.remove_actor(self.boneModelActor)
        self.boneModelActor = self.pl.add_mesh(mesh, color='yellow',
                                               show_scalar_bar=False, smooth_shading=True)

    def transform_screw_to_insert_point(self, point: list):
        if len(point) < 3:
            print("请选择置钉点！")
            QMessageBox.warning(
                self, "置钉点", "请选择置钉点", QMessageBox.Ok, QMessageBox.Ok)
            return
        self.picked_point = point
        # if self.screwModelActor is not None:
        #     self.pl.remove_actor(self.screwModelActor)
        # originModel = self.screwModel
        # -----------------------------------------------------------
        # new
        # -----------------------------------------------------------
        
        # 创建副本
        originModel = self.screwModel.copy()
        bounds = originModel.bounds

        # 计算修正向量
        center_x = (bounds[0] + bounds[1]) / 2.0
        center_y = (bounds[2] + bounds[3]) / 2.0
        min_z = bounds[4]
        
        # 计算偏移量
        shift_vector = [-center_x, -center_y, -min_z]

        
        # 归一化平移
        originModel.translate(shift_vector, inplace=True)
        
        # -----------------------------------------------------------
        # new end
        # -----------------------------------------------------------
        insertPoint = [point[0], point[1], point[2]]
        # originModel.translate(insertPoint,inplace=True)
        # originModel.flip_y(inplace=True)
        # 导入模型时，需要对齐原点
        self.screwModelActor = self.pl.add_mesh(
            originModel, reset_camera=False)
        self.pl.clear_slider_widgets()  # 若存在，清理之前的Slider
        self.screwCon = ScrewController(originModel, insertPoint, self.pl)
        source = "模型载入位置"
        if self._reviewPoint and np.allclose(self._reviewPoint[1], insertPoint, atol=.006, rtol=0):
            source = self._reviewPoint[0]
        self._reviewPlacement = dict(model=self._reviewModelName, entry_point_source=source,
                                     placement_point_lps_mm=list(map(float, insertPoint)))
        self._reviewPoint = None
        self._reviewRevision += 1
        self._reviewScrewBound = True
        self.updateReviewBar()

    def automate_screw_in(self, interval=0.25, animation=False):
        Length = self.screwLength
        if animation:
            t = interval/Length
            for i in np.linspace(0, Length, int(round(Length))+1):
                self.screwCon.drive_screw(i)
                self.pl.render()
                time.sleep(t)
                QCoreApplication.processEvents()
        else:
            self.screwCon.drive_screw(Length)

    def automate_screw_out(self, interval=0.25, animation=False):
        Length = self.screwLength
        if animation:
            t = interval/Length
            for i in np.linspace(Length, 0, int(round(Length))+1):
                self.screwCon.drive_screw(i)
                self.pl.render()
                time.sleep(t)
                QCoreApplication.processEvents()
        else:
            self.screwCon.drive_screw(0)

    def automationScrew(self):
        self.screw_solution_deg = []
        self.screw_solution_value = []
        self.screw_solution_data = []
        if self.image_grid is None:
            print('CT_Data not found,Please Read CT data first!')
            QMessageBox.warning(
                self, "数据出错", "原始CT数据尚未读取", QMessageBox.Ok, QMessageBox.Ok)
            return
        if self.boneModel is None:
            print('Bone Model not found,Please Load Bone Model first!')
            QMessageBox.warning(
                self, "数据出错", "骨骼3D模型尚未读取", QMessageBox.Ok, QMessageBox.Ok)
            return
        if self.screwCon is None:
            print('Screw not Load,Please Load screw first!')
            QMessageBox.warning(
                self, "数据出错", "螺钉尚未加载", QMessageBox.Ok, QMessageBox.Ok)
            return
        count: int = 0
        x_range = np.arange(-self.X_Range, self.X_Range,
                            self.Planning_Precision)
        y_range = np.arange(-self.Y_Range, self.Y_Range,
                            self.Planning_Precision)
        self.processDialogAutomationScrew(len(x_range)*len(y_range))
        # [阶段0] 记录本次规划的输入与每个候选的 S，供 planning.run_grid 做等价性比对
        phase0_log = self._phase0_open_grid_log()
        ### 自动置钉过程 ###
        for i in x_range:
            for j in y_range:
                self.screwCon.screw_reset()
                self.screwCon.transform_x(i)
                self.screwCon.transform_y(j)
                self.automate_screw_in()
                QCoreApplication.processEvents()
                n_before = len(self.screw_solution_value)
                self.computeResult(x_deg=i, y_deg=j)
                self._phase0_write_grid_row(phase0_log, i, j, n_before)
                self.clearResult()
                QCoreApplication.processEvents()
                count += 1
                if self.Screw_progress.wasCanceled():
                    self.screwCon.screw_reset()
                    self._phase0_close_grid_log(phase0_log)
                    return
                self.Screw_progress.setValue(count)
        self.Screw_progress.close()
        self.screwCon.screw_reset()
        self._phase0_close_grid_log(phase0_log)
        ### 自动置钉完成 ###
        # 寻找最大/最小平均钉道位置并显示 #
        if len(self.screw_solution_value) == 0:
            return
        max_value = max(self.screw_solution_value)
        max_idx = self.screw_solution_value.index(max_value)
        min_value = min(self.screw_solution_value)
        min_idx = self.screw_solution_value.index(min_value)
        # (x_deg, y_deg) = self.screw_solution_deg[max_idx]
        # print("x_deg,y_deg:", x_deg, y_deg, "insert_Point:", self.picked_point)
        # self.screwCon.transform_x(x_deg)
        # self.screwCon.transform_y(y_deg)
        # self.automate_screw_in()
        # self.computeResult(x_deg=x_deg, y_deg=y_deg)
        # 推送最大数据结果页面 #
        avg = self.screw_solution_data[max_idx]
        x = np.arange(0, 100, 100/len(avg))
        self.sendChartDataSignal.emit(
            'max', self.screw_solution_deg[max_idx], x, avg)
        # 推送最小数据到结果页面 #
        avg = self.screw_solution_data[min_idx]
        x = np.arange(0, 100, 100/len(avg))
        self.sendChartDataSignal.emit(
            'min', self.screw_solution_deg[min_idx], x, avg)
        # 显示 最大结果角度及置钉点位置
        self.showDegAndPointSignal.emit(
            self.screw_solution_deg[max_idx], self.picked_point)

    # ------------------------------------------------------------------
    # [阶段0] 网格搜索日志：只写文件，不影响规划结果；任何异常都被吞掉
    # 输出 result/phase0/gui_grid_<时间>.csv，首行注释为进钉点与参数，
    # 之后每行 theta_x,theta_y,S（穿破或无结果记为 breach）
    # ------------------------------------------------------------------
    def _phase0_open_grid_log(self):
        try:
            import os
            import datetime
            out_dir = os.path.join('result', 'phase0')
            os.makedirs(out_dir, exist_ok=True)
            stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            path = os.path.join(out_dir, 'gui_grid_%s.csv' % stamp)
            f = open(path, 'w', encoding='utf-8')
            p = [float(v) for v in self.picked_point]
            f.write('# entry=%.6f %.6f %.6f length=%s x_range=%s y_range=%s step=%s\n' % (
                p[0], p[1], p[2], self.screwLength, self.X_Range, self.Y_Range,
                self.Planning_Precision))
            f.write('theta_x,theta_y,S_gui\n')
            print('[PHASE0] grid log:', path)
            return f
        except Exception as e:
            print('[PHASE0] grid log disabled:', e)
            return None

    def _phase0_write_grid_row(self, f, i, j, n_before):
        if f is None:
            return
        try:
            if len(self.screw_solution_value) > n_before:
                s = repr(float(self.screw_solution_value[-1]))
            else:
                s = 'breach'
            f.write('%s,%s,%s\n' % (float(i), float(j), s))
        except Exception as e:
            print('[PHASE0] grid log write failed:', e)

    def _phase0_close_grid_log(self, f):
        if f is None:
            return
        try:
            f.close()
        except Exception:
            pass

    def showSingleResultInView(self, xycomp: tuple):
        self.clearResult()
        self.screwCon.screw_reset()
        (x_deg, y_deg) = xycomp
        self.screwCon.transform_x(x_deg)
        self.screwCon.transform_y(y_deg)
        self.automate_screw_in(animation=True)
        self.computeResult(x_deg=x_deg, y_deg=y_deg, compute_graph=False)

    def computeResult(self, x_deg=0, y_deg=0,
                      compute_graph=True, send_graph=True, border_detection=True,
                      show_intersection_cell=False, show_intersection_points=False):
        self.clearResult()
        try:
            selected_Outside_Data = self.screwCon.screwModel.select_enclosed_points(
                self.boneModel, inside_out=True, tolerance=0.001)  # 0.6s
        except Exception as e:
            QMessageBox.critical(self, 'Error', str(e))
            return
        QCoreApplication.processEvents()
        Outside_data = self.screwCon.screwModel.extract_points(
            selected_Outside_Data['SelectedPoints'].view(bool), adjacent_cells=False)
        QCoreApplication.processEvents()
        # 螺钉打穿检测:使用连通性测试
        connectivityFilter = vtk.vtkConnectivityFilter()
        connectivityFilter.SetInputData(Outside_data)
        connectivityFilter.SetExtractionModeToAllRegions()
        connectivityFilter.Update()
        numberOfRegions = connectivityFilter.GetNumberOfExtractedRegions()
        QCoreApplication.processEvents()
        if numberOfRegions > 1 and border_detection:
            return  # 打穿了就返回

        # print("[Debug]x_deg,y_deg,regionNum:",x_deg,y_deg,numberOfRegions)
        # selected_Data = self.screwCon.screwModel.select_enclosed_points(
        #     self.boneModel) #
        # 选择的点储存在['SelectedPoints']中

        # 直接取反，节省选取点的时间
        self.selectedPoints = self.screwCon.screwModel.extract_points(
            ~selected_Outside_Data['SelectedPoints'].view(bool), adjacent_cells=False)
        # scale_selected_pts = self.selectedPoints.scale(
        #     (self.image_grid.spacing[0], self.image_grid.spacing[1],
        #      self.image_grid.spacing[2]), inplace=False)
        point = self.picked_point
        # 在三视图中显示的螺钉模型
        actor = self.imageViewpl.add_mesh(self.screwCon.screwModel, color='red',
                                          lighting=False)
        QCoreApplication.processEvents()
        self.rightView.XY_Canvas.setup_screwOnImage(actor, point)
        self.rightView.XZ_Canvas.setup_screwOnImage(actor, point)
        self.rightView.YZ_Canvas.setup_screwOnImage(actor, point)
        QCoreApplication.processEvents()
        result = self.selectedPoints.sample(self.image_grid, categorical=True)
        # Scale back to Physics Spacing (Remain Questioned)
        # result = scale_result.scale(
        #     (1/self.image_grid.spacing[0], 1/self.image_grid.spacing[1],
        #      1/self.image_grid.spacing[2]), inplace=False)
        if self.result_actor is not None:
            # 清除上次的计算结果
            self.pl.remove_actor(self.result_actor)
        if show_intersection_cell:
            # 螺纹展示方案2,先切片,最后显示点与网格相交效果
            # 测试数据 L3:142-154 Slice
            sitk_image_clip = self.sitk_image[200:310, 200:300, 142:154]
            vtk_image_clip = sitk2vtk(sitk_image_clip)
            image_clip = pv.ImageData(vtk_image_clip)
            image_clip.rename_array(image_clip.array_names[0], 'values')
            indice = image_clip.find_containing_cell(result.points)
            subset = image_clip.extract_cells(indice)

            sitk_image_clip2 = self.sitk_image[200:310, 200:300, 152:154]
            vtk_image_clip2 = sitk2vtk(sitk_image_clip2)
            image_clip2 = pv.ImageData(vtk_image_clip2)

            pl = pv.Plotter()
            pl.set_background('gray')
            pl.add_mesh(subset, color='r', show_edges=True)
            pl.add_mesh(image_clip2, opacity=0.6, cmap='gray',
                        show_edges=False, show_scalar_bar=False)  # Edge
            pl.add_axes()
            pl.camera_position = 'xy'
            pl.camera.roll += 180
            pl.camera.azimuth += 180  # 转到背面
            pl.show()
            return
            # 螺纹展示方案1,同李光辉学长效果
            pset = pv.PointSet(result)
            self.pset_actor = self.pl.add_points(
                pset, cmap='gray', point_size=10, show_scalar_bar=False)
            if self.screwModelActor is not None:
                self.screwModelActor.SetVisibility(False)
            return
        if show_intersection_points:
            # 螺纹展示方案2,先切片,最后显示点与网格相交效果
            # 测试数据 L3:142-154 Slice
            sitk_image_clip = self.sitk_image[200:310, 200:300, 152:154]
            vtk_image_clip = sitk2vtk(sitk_image_clip)
            image_clip = pv.ImageData(vtk_image_clip)
            image_clip.rename_array(image_clip.array_names[0], 'values')
            pl = pv.Plotter()
            pl.set_background('gray')
            pl.add_points(self.selectedPoints, color='r',
                          point_size=2, show_scalar_bar=False)
            pl.add_mesh(image_clip, opacity=0.6, cmap='gray',
                        show_edges=False, show_scalar_bar=False)  # Edge
            pl.add_axes()
            pl.camera_position = 'xy'
            pl.camera.roll += 180  # 转成正的
            pl.camera.azimuth += 180  # 转到背面
            pl.show()
            return
        self.result_actor = self.pl.add_mesh(result, scalar_bar_args={
            'title': "HU Value", 'shadow': False, 'fmt': "%.1f", 'color': 'black', 'font_family': 'times'}, cmap='jet', reset_camera=False)
        QCoreApplication.processEvents()

        if compute_graph:
            avg = self.calculateGraph(result)
            QCoreApplication.processEvents()
            self.screw_solution_deg.append((x_deg, y_deg))
            self.screw_solution_data.append(avg)
            self.screw_solution_value.append(sum(avg))
            if send_graph:
                x = np.arange(0, 100, 100/len(avg))
                self.sendChartDataSignal.emit('{0},{1}'.format(
                    x_deg, y_deg), (x_deg, y_deg), x, avg)
            return avg

    def calculateGraph(self, result: pv.UnstructuredGrid):
        # 使用JIT加速，性能2000倍
        # avg = calculateGraphJIT(result.bounds, result.n_points,
        #                         result.points, result.point_data['values'],
        #                         self.screwLength)
        self.mythread = WorkerThread()
        self.mythread.data = result
        self.mythread.length = self.screwLength
        self.mythread.resultReady.connect(self.getResultFromThread)
        self.mythread.finished.connect(self.mythread.deleteLater)
        self.getResult = False
        self.mythread.start()
        self.mythread.wait()
        while not self.getResult:
            QCoreApplication.processEvents()
        return self.threadResult

    def getResultFromThread(self, avg: np.ndarray):
        self.threadResult = avg
        self.getResult = True

    def clearResult(self):
        if self.result_actor is not None:
            self.pl.remove_actor(self.result_actor)
            del self.result_actor
            self.result_actor = None
        self.rightView.XY_Canvas.clearScrew()
        self.rightView.XZ_Canvas.clearScrew()
        self.rightView.YZ_Canvas.clearScrew()
        self.imageViewpl.clear()  # remove actor in fakeplotter

    def processDialogAutomationScrew(self, steps: int):
        self.Screw_progress = QProgressDialog(
            '置钉规划中...', '取消', 0, steps, self)
        self.Screw_progress.setWindowTitle('正在自动规划置钉,请等待......')
        self.Screw_progress.setFixedSize(400, 100)
        # self.Screw_progress.setWindowModality(Qt.WindowModal)
        self.Screw_progress.setWindowFlags(Qt.Dialog | Qt.WindowTitleHint)
        self.Screw_progress.show()
        QCoreApplication.processEvents()

    def toggle_pointpick(self, flag):
        print("Toggled,", flag)
        if flag:
            self.pl.enable_surface_picking(
                callback=self.pickpoint_callback,  # Pyvista库中iren.add_observer 有BUG 有时间帮忙修复一下
                left_clicking=True,
                show_message=False,
                show_point=False)
        else:
            self.pl.disable_picking()

    def pickpoint_callback(self, point):
        """Create a sphere at the click point."""
        if self.pickpoint_actor != None:
            self.pl.remove_actor(self.pickpoint_actor)
        roundPoint = [round(point[0], 2), round(
            point[1], 2), round(point[2], 2)]
        print('Picked_Point:{0},{1},{2}'.format(
            roundPoint[0], roundPoint[1], roundPoint[2]))
        point_mesh = pv.Sphere(center=point, radius=0.5)
        self.pickpoint_actor = self.pl.add_mesh(
            point_mesh, color='r', reset_camera=False, pickable=False)
        self.leftBar.setPointInfo(roundPoint)
        self.markReviewPoint("手选", roundPoint)

    def setPlanningParams(self, ParamList: list):
        (self.screwLength, self.X_Range, self.Y_Range,
         self.Planning_Precision) = ParamList
        QMessageBox.information(
            self, "参数更新", "规划参数更新成功！", QMessageBox.Ok, QMessageBox.Ok)
        print('规划参数更新成功！')

    def clear3DView(self):
        self.invalidateReview()
        self.pl.clear_actors()
        self.screwCon = None
        self.boneModel = None
        self.clearResult()

    def close(self):
        """Manage the close event."""
        self.pl.close()
        if self.leftBar.thresholdEditor is not None:
            self.leftBar.thresholdEditor.close()
        if self.rightView.isDicomWidgetSet:
            self.rightView.XZ_Canvas.close()
            self.rightView.XY_Canvas.close()
            self.rightView.YZ_Canvas.close()

    # 骨骼透明度new
    def setBoneOpacity(self, value):
        if self.boneModelActor is not None:
            self.boneModelActor.GetProperty().SetOpacity(value)
            self.pl.render()

    # 距离测量new
    # def toggleMeasurement(self, enabled):
    #     if enabled:
    #         self.measure_widget = self.pl.add_measurement_widget()
    #         print("测量工具已开启：请在3D视图中点击两点进行测量")
    #     else:
    #         self.pl.clear_measurement_widgets()
    #         print("测量工具已关闭")
    def addMeasurement(self):
        """添加一条新的测量"""
        widget = self.pl.add_measurement_widget(color='lime')
        self.measure_widgets_list.append(widget)
        print(f"开始测量: 当前第 {len(self.measure_widgets_list)} 条")

    def undoMeasurement(self):
        """撤销最后一次测量"""
        if len(self.measure_widgets_list) > 0:
            widget = self.measure_widgets_list.pop()
            try:
                widget.Off()
                widget.SetEnabled(0)
            except Exception as e:
                print("撤销测量时出错:", e)
            self.pl.render()
        else:
            print("没有可撤销的测量")

    def clearAllMeasurements(self):
        """清空所有测量"""
        self.pl.clear_measurement_widgets()
        self.measure_widgets_list = []
        self.pl.render()

    # 3D视图截图new
    def saveScreenshot(self):
        filename, _ = QFileDialog.getSaveFileName(
            self, "保存截图", "", "PNG Images (*.png);;All Files (*)")
        if filename:
            self.pl.screenshot(filename)
            QMessageBox.information(self, "截图", f"截图已保存至:\n{filename}")

    # 安全区域可视化new
    def toggleSafetyVisualization(self, enabled):
        # if self.screwModelActor is None or self.boneModel is None:
        #     return

        # if enabled:
        #     # --- 安全检测 ---
        #     # 获取螺钉变换后的位置
        #     current_screw = self.screwCon.screwModel
            
        #     # 计算螺钉到骨骼的距离
        #     try:
        #         dist_mesh = current_screw.distance(self.boneModel)
        #     except Exception as e:
        #         print(f"距离计算失败: {e}")
        #         return

        #     # 替换显示
        #     self.pl.remove_actor(self.screwModelActor)
            
        #     # 颜色映射
        #     self.screwModelActor = self.pl.add_mesh(
        #         dist_mesh, 
        #         scalars="Distance",
        #         cmap="RdYlGn",  # 红-->黄-->绿渐变
        #         clim=[0, 2],    # 参数可调
        #         scalar_bar_args={'title': "Dist to Bone (mm)"},
        #         reset_camera=False
        #     )
            
        # else:
        #     # --- 关闭安全检测 ---
        #     if self.screwCon and self.screwCon.screwModel:
        #         self.pl.remove_actor(self.screwModelActor)
        #         self.screwModelActor = self.pl.add_mesh(
        #             self.screwCon.screwModel, 
        #             color='red',
        #             reset_camera=False
        #         )
        if self.screwCon is None or self.boneModel is None:
            QMessageBox.warning(self, "提示", "请先加载骨骼和螺钉模型")
            self.leftBar.safetyBtn.setChecked(False)
            return

        if enabled:
            # --- 开启安全检测 ---
            self.processDialogCheckSafety()
            
            try:
                screw_poly = self.screwCon.screwModel
                bone_poly = self.boneModel

                # 筛选在骨骼“内部”的点
                select_res = screw_poly.select_enclosed_points(
                    bone_poly, 
                    check_surface=False, 
                    tolerance=0.001
                )
                
                # 提取在内部的点
                inside_mesh = select_res.threshold(0.5, scalars="SelectedPoints")
                
                if inside_mesh.n_points == 0:
                    print("螺钉完全在骨骼外部")
                    self.Safety_progress.close()
                    return

                # 剔除入钉点附近 3mm 的数据
                if self.picked_point:
                    points = inside_mesh.points
                    entry = np.array(self.picked_point)
                    dists_to_entry = np.linalg.norm(points - entry, axis=1)
                    inside_mesh["DistToEntry"] = dists_to_entry
                    max_dist = np.max(dists_to_entry)
                    valid_mesh = inside_mesh.threshold([15.0, max_dist], scalars="DistToEntry")
                else:
                    valid_mesh = inside_mesh

                if valid_mesh.n_points == 0:
                     print("有效骨内螺钉长度不足")
                     self.Safety_progress.close()
                     return

                # 计算到骨骼表面的距离
                safety_mesh = valid_mesh.distance(bone_poly)
                
                # 可视化
                self.pl.remove_actor(self.screwModelActor)
                
                # 设置颜色映射
                self.screwModelActor = self.pl.add_mesh(
                    safety_mesh, 
                    scalars="Distance",
                    cmap="RdYlGn", 
                    clim=[0, 0.5], # 可调
                    scalar_bar_args={'title': "Dist to Cortical (mm)", 'color':'white'},
                    reset_camera=False
                )
                if self.boneModelActor:
                    self.boneModelActor.GetProperty().SetOpacity(0.3)
                    
            except Exception as e:
                print(f"安全检测计算出错: {e}")
                import traceback
                traceback.print_exc()
            
            finally:
                if hasattr(self, 'Safety_progress'):
                    self.Safety_progress.close()

        else:
            # --- 关闭检测 ---
            if self.screwCon and self.screwCon.screwModel:
                self.pl.remove_actor(self.screwModelActor)
                self.screwModelActor = self.pl.add_mesh(
                    self.screwCon.screwModel, 
                    color='red',
                    reset_camera=False
                )
                # 恢复骨骼透明度
                if self.boneModelActor:
                    current_opacity = self.leftBar.opacitySlider.value() / 100.0
                    self.boneModelActor.GetProperty().SetOpacity(current_opacity)

    def processDialogCheckSafety(self):
        self.Safety_progress = QProgressDialog(
            '正在进行安全检测计算...', None, 0, 0, self)
        self.Safety_progress.setWindowTitle('请稍候')
        self.Safety_progress.setFixedSize(300, 100)
        self.Safety_progress.setWindowFlags(Qt.Dialog | Qt.WindowTitleHint)
        self.Safety_progress.setWindowModality(Qt.WindowModal)
        self.Safety_progress.show()
        QCoreApplication.processEvents()

    # AI自动置钉点预测new
    def predictEntryPoint(self):
        print("\n" + "=" * 80)
        print("AI BUTTON CLICKED - predictEntryPoint()")
        print("=" * 80)
        
        print("\n[STEP1] 检查CT图像")
        print(f"  self.sitk_image type: {type(self.sitk_image)}")
        print(f"  self.sitk_image is None: {self.sitk_image is None}")
        if self.sitk_image is not None:
            try:
                print(f"  sitk_image.GetSize(): {self.sitk_image.GetSize()}")
                print(f"  sitk_image.GetSpacing(): {self.sitk_image.GetSpacing()}")
                print(f"  sitk_image.GetOrigin(): {self.sitk_image.GetOrigin()}")
            except Exception as e:
                import traceback
                print(f"  ERROR reading sitk_image properties: {e}")
                traceback.print_exc()
        
        if self.sitk_image is None:
            print('CT_Data not found,Please Read CT data first!')
            QMessageBox.warning(
                self, "数据出错", "原始CT数据尚未读取", QMessageBox.Ok, QMessageBox.Ok)
            return
        
        print("\n[STEP2] 检查骨骼模型")
        print(f"  self.boneModel type: {type(self.boneModel)}")
        print(f"  self.boneModel is None: {self.boneModel is None}")
        if self.boneModel is not None:
            try:
                print(f"  boneModel.n_points: {self.boneModel.n_points}")
                print(f"  boneModel.n_cells: {self.boneModel.n_cells}")
            except Exception as e:
                import traceback
                print(f"  ERROR reading boneModel properties: {e}")
                traceback.print_exc()
        
        if self.boneModel is None:
            print('Bone Model not found,Please Load Bone Model first!')
            QMessageBox.warning(
                self, "数据出错", "骨骼3D模型尚未读取", QMessageBox.Ok, QMessageBox.Ok)
            return

        try:
            print("\n[STEP3] 调用 predict_entry_point()")
            print(f"  sitk_image type: {type(self.sitk_image)}")
            print(f"  boneModel type: {type(self.boneModel)}")
            
            try:
                point = predict_entry_point(self.sitk_image, self.boneModel)
            except Exception as e:
                import traceback
                print("[STEP3 ERROR] predict_entry_point failed:")
                traceback.print_exc()
                raise
            
            print(f"[STEP3 DONE] predict_entry_point returned: {point}")
            print(f"  point type: {type(point)}")
            print(f"  point length: {len(point) if hasattr(point, '__len__') else 'N/A'}")
            if hasattr(point, '__len__') and len(point) >= 3:
                print(f"  point[0]: {point[0]}, point[1]: {point[1]}, point[2]: {point[2]}")
            
            print("\n[STEP4] 保存预测点")
            self.aiPredictPoint = point
            print(f"  self.aiPredictPoint = {self.aiPredictPoint}")
            
            print("\n[STEP5] 显示AI预测点")
            print(f"  point: {point}")
            print(f"  point type: {type(point)}")
            
            try:
                self.showAIPoint(point)
            except Exception as e:
                import traceback
                print("[STEP5 ERROR] showAIPoint failed:")
                traceback.print_exc()
                raise
            
            print("[STEP5 DONE] showAIPoint completed")
            
            print("\n[STEP6] 更新左侧坐标显示")
            print(f"  original point: {point}")
            
            roundPoint = [round(point[0], 2), round(
                point[1], 2), round(point[2], 2)]
            print(f"  rounded point: {roundPoint}")
            
            try:
                self.leftBar.setPointInfo(roundPoint)
                self.markReviewPoint("AI 推荐", roundPoint)
            except Exception as e:
                import traceback
                print("[STEP6 ERROR] leftBar.setPointInfo failed:")
                traceback.print_exc()
                raise
            
            print("[STEP6 DONE] leftBar.setPointInfo completed")
            
            print("\n[STEP7] 检查自动加载螺钉")
            print(f"  self.AUTO_LOAD_SCREW: {self.AUTO_LOAD_SCREW}")
            print(f"  hasattr(self, 'screwModel'): {hasattr(self, 'screwModel')}")
            if hasattr(self, 'screwModel'):
                print(f"  self.screwModel is None: {self.screwModel is None}")
            
            if self.AUTO_LOAD_SCREW and hasattr(self, 'screwModel') and self.screwModel is not None:
                print("  AUTO_LOAD_SCREW enabled, calling transform_screw_to_insert_point")
                print(f"  point list: {list(point)}")
                
                try:
                    self.transform_screw_to_insert_point(list(point))
                except Exception as e:
                    import traceback
                    print("[STEP7 ERROR] transform_screw_to_insert_point failed:")
                    traceback.print_exc()
                    raise
                
                print("[STEP7 DONE] transform_screw_to_insert_point completed")
            else:
                print("  AUTO_LOAD_SCREW disabled or screwModel is None")
            
            print("\n[STEP8] 显示完成消息")
            QMessageBox.information(
                self, "AI预测", "AI置钉点预测完成！", QMessageBox.Ok, QMessageBox.Ok)
            print("[STEP8 DONE] predictEntryPoint completed successfully")

        except Exception as e:
            import traceback
            print("\n" + "=" * 80)
            print("AI PREDICTION FAILED")
            print("=" * 80)
            traceback.print_exc()
            QMessageBox.critical(
                self, "AI预测错误", f"预测过程出错:\n{str(e)}", QMessageBox.Ok, QMessageBox.Ok)

    def showAIPoint(self, point: tuple):
        if self.aiPredictActor is not None:
            self.pl.remove_actor(self.aiPredictActor)

        point_mesh = pv.Sphere(center=point, radius=1.0)
        self.aiPredictActor = self.pl.add_mesh(
            point_mesh, color='red', reset_camera=False, pickable=False)
        self.pl.render()


@jit(nopython=True, cache=True)
def calculateGraphJIT(bounds: tuple,
                      resultN_points: int,
                      resultPoints: np.ndarray,
                      resultPoint_data: np.ndarray,
                      shaftBounds: float):
    # Graph Plot
    xCenter = (bounds[0] + bounds[1])/2
    yCenter = (bounds[2] + bounds[3])/2
    zCenter = (bounds[4] + bounds[5])/2
    lowerBound = bounds[2]  # ymin
    pointConut = 100
    count = np.zeros(pointConut, dtype=np.int32)
    # number of points along the screw
    points = np.zeros(pointConut, dtype=np.int32)
    # sum of values in countQ[quadrant][longitudinalSection]
    countQ = np.zeros((4, pointConut), dtype=np.int32)
    # number of points in pointQ[quadrant][longitudinalSection]
    pointsQ = np.zeros((4, pointConut), dtype=np.int32)
    for i in range(0, resultN_points):
        pointxyz = resultPoints[i]
        point_data = resultPoint_data[i]
        longitudinalIndex = int(math.floor(
            (pointxyz[1]-lowerBound)/shaftBounds * pointConut))
        if longitudinalIndex < 0 or longitudinalIndex >= pointConut:
            continue
        if pointxyz[0] < xCenter and pointxyz[2] >= zCenter:
            quadrantIndex = 0
        elif pointxyz[0] >= xCenter and pointxyz[2] >= zCenter:
            quadrantIndex = 1
        elif pointxyz[0] < xCenter and pointxyz[2] < zCenter:
            quadrantIndex = 2
        else:
            quadrantIndex = 3
        count[longitudinalIndex] += point_data
        points[longitudinalIndex] += 1
        countQ[quadrantIndex][longitudinalIndex] += point_data
        pointsQ[quadrantIndex][longitudinalIndex] += 1
    # Calculate averages
    avgQuad = np.zeros((4, pointConut), dtype=np.int32)  # average in quadrants
    for quadrantIndex in range(4):
        for longitudinalIndex in range(pointConut):
            numSamples = pointsQ[quadrantIndex][longitudinalIndex]
            if numSamples == 0:
                continue
            avgQuad[quadrantIndex][longitudinalIndex] = float(
                countQ[quadrantIndex][longitudinalIndex] / numSamples)
            # if avgQuad[quadrantIndex][longitudinalIndex] <= 0:
            #     pass
            # return
    avg = np.zeros(pointConut, dtype=np.float64)  # average along the screw
    for longitudinalIndex in range(pointConut):
        if points[longitudinalIndex] > 0:
            avg[longitudinalIndex] = count[longitudinalIndex] / \
                points[longitudinalIndex]
    return avg


class MyInteractor(QtInteractor):
    changeViewSignal = pyqtSignal()
    clearViewSignal = pyqtSignal()

    def __init__(self, *args, **kargs):
        super().__init__(*args, **kargs)
        self.background_color = 'white'
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        # 创建QMenu信号事件
        self.contextMenu = QMenu(self)
        self.contextMenu.setStyleSheet("""
                                       QMenu::item{height:24px;}
                                       """)
        self.customContextMenuRequested.connect(
            lambda: self.contextMenu.exec_(QCursor.pos()))
        self.toggleView = self.contextMenu.addAction('变换视图')
        self.toggleView.setIcon(qta.icon('mdi6.grid-large', color='#B4B4B4'))
        self.toggleView.triggered.connect(self.changeViewSignal.emit)
        self.contextMenu.addSeparator()
        self.clearView = self.contextMenu.addAction('清空视图')
        self.clearView.setIcon(qta.icon('mdi6.trash-can', color='#B4B4B4'))
        self.clearView.triggered.connect(self.clearViewSignal.emit)


class WorkerThread(QThread):
    resultReady = pyqtSignal(np.ndarray)

    def __init__(self):
        super().__init__()
        self.data = None
        self.length = 0

    def run(self):
        result: pv.UnstructuredGrid = self.data
        length = self.length
        avg = calculateGraphJIT(result.bounds, result.n_points,
                                result.points, result.point_data['values'],
                                length)
        self.resultReady.emit(avg)
