import pyvista as pv
from pyvistaqt import QtInteractor
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QWidget, QDialog, QFrame,
                             QLabel, QGroupBox, QPushButton,
                             QDoubleSpinBox, QSpinBox,
                             QHBoxLayout, QVBoxLayout,
                             QSpacerItem, QSizePolicy)
from screwDesigner.screwSource import VtkPedicleScrewSource
import qtawesome as qta

MM = 1
IN = 25.4 * MM


class ScrewDesigner(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.frame = QFrame(self)
        self.pl = QtInteractor(self.frame)
        self.pl.add_axes(viewport=(0.8, 0.8, 1, 1))  # 右上角的坐标轴
        self.Subdivision = 40  # 每一圈螺纹细分数量
        self.TopR = 3.0  # 圆台顶部半径
        self.Length = 55.0  # 总长度
        self.V = 0.06  # 螺旋线前进速度
        self.D = 0.5  # 螺纹宽度
        self.BottomR = 1.0  # 圆台底部半径
        self.Chamfering = 0.3  # 螺纹倒角
        self.Ascending = 0.3  # 螺栓倒角
        self.GuideHeight = 80  # 引导线高度
        self.screw_obj = VtkPedicleScrewSource()
        self.screw_obj.RequestData()
        self.mesh = None
        self.screw_design_params = self.getScrewDesignParams()
        # self.genScrewUsingCadQuery()
        # self.pl.add_mesh(pvdata,color='white')
        self.setupUI()
        self.add_Screw()
        self.setWindowTitle("螺钉编辑器")
        self.resize(1024, 720)

    def setDefaultValue(self):
        self.Subdivision = 40  # 每一圈螺纹细分数量
        self.TopR = 3.0  # 圆台顶部半径
        self.Length = 55.0  # 总长度
        self.V = 0.06  # 螺旋线前进速度
        self.D = 0.5  # 螺纹宽度
        self.BottomR = 1.0  # 圆台底部半径
        self.Chamfering = 0.3  # 螺纹倒角
        self.Ascending = 0.3  # 螺栓倒角
        self.GuideHeight = 80  # 引导线高度
        self.Length_doubleSpinBox.setValue(self.Length)
        self.TopR_doubleSpinBox.setValue(self.TopR)
        self.BottomR_doubleSpinBox.setValue(self.BottomR)
        self.V_doubleSpinBox.setValue(self.V)
        self.Subdivision_SpinBox.setValue(self.Subdivision)
        self.D_doubleSpinBox.setValue(self.D)
        self.Ascending_doubleSpinBox.setValue(self.Ascending)
        self.Chamfering_doubleSpinBox.setValue(self.Chamfering)

    def getScrewDesignParams(self):
        """返回当前螺钉设计器参数，供有限元前处理导出使用。"""
        return {
            "Length": float(self.Length_doubleSpinBox.value()) if hasattr(self, "Length_doubleSpinBox") else float(self.Length),
            "TopR": float(self.TopR_doubleSpinBox.value()) if hasattr(self, "TopR_doubleSpinBox") else float(self.TopR),
            "BottomR": float(self.BottomR_doubleSpinBox.value()) if hasattr(self, "BottomR_doubleSpinBox") else float(self.BottomR),
            "V": float(self.V_doubleSpinBox.value()) if hasattr(self, "V_doubleSpinBox") else float(self.V),
            "Subdivision": int(self.Subdivision_SpinBox.value()) if hasattr(self, "Subdivision_SpinBox") else int(self.Subdivision),
            "D": float(self.D_doubleSpinBox.value()) if hasattr(self, "D_doubleSpinBox") else float(self.D),
            "Ascending": float(self.Ascending_doubleSpinBox.value()) if hasattr(self, "Ascending_doubleSpinBox") else float(self.Ascending),
            "Chamfering": float(self.Chamfering_doubleSpinBox.value()) if hasattr(self, "Chamfering_doubleSpinBox") else float(self.Chamfering),
            "parameter_source": "screw_designer",
        }

    def _attachDesignParamsToMesh(self):
        """把当前设计参数挂到 mesh 上；不改变螺钉几何生成结果。"""
        if self.mesh is None:
            return
        self.screw_design_params = self.getScrewDesignParams()
        try:
            self.mesh.screw_design_params = dict(self.screw_design_params)
        except Exception:
            pass
        try:
            for key, value in self.screw_design_params.items():
                if key == "parameter_source":
                    continue
                self.mesh.field_data["screw_design_{0}".format(key)] = [value]
        except Exception:
            pass

    def setupUI(self):
        self.setStyleSheet("""
                            QGroupBox{font-size:20px;font-weight:bold;}
                            QGroupBox::title{subcontrol-position: top center;}
                            QPushButton {font-size:20px;font-weight:bold;
                                        min-height:60px;qproperty-iconSize: 36px;}
                            QLabel {font-size:16px}
                            QSpinBox {min-height:20px;font-size:16px}
                            QDoubleSpinBox {min-height:20px;font-size:16px}
                            """)
        BasicParamBox = QGroupBox("基本参数", self)
        BasicParamBoxLayout = QVBoxLayout(BasicParamBox)

        LengthWidget = QWidget(BasicParamBox)
        Length_HBox = QHBoxLayout(LengthWidget)
        LengthLabel = QLabel("螺钉长度/mm(Length)")
        self.Length_doubleSpinBox = QDoubleSpinBox(LengthWidget)
        self.Length_doubleSpinBox.setSingleStep(0.5)
        Length_HBox.addWidget(LengthLabel)
        Length_HBox.addWidget(self.Length_doubleSpinBox)
        BasicParamBoxLayout.addWidget(LengthWidget)

        TopRWidget = QWidget(BasicParamBox)
        TopR_HBox = QHBoxLayout(TopRWidget)
        TopRLabel = QLabel("螺钉顶部半径/mm(TopR)")
        self.TopR_doubleSpinBox = QDoubleSpinBox(TopRWidget)
        self.TopR_doubleSpinBox.setSingleStep(0.5)
        TopR_HBox.addWidget(TopRLabel)
        TopR_HBox.addWidget(self.TopR_doubleSpinBox)
        BasicParamBoxLayout.addWidget(TopRWidget)

        BottomRWidget = QWidget(BasicParamBox)
        BottomR_HBox = QHBoxLayout(BottomRWidget)
        BottomRLabel = QLabel("螺钉底部半径(BottomR)")
        self.BottomR_doubleSpinBox = QDoubleSpinBox(BottomRWidget)
        self.BottomR_doubleSpinBox.setSingleStep(0.5)
        BottomR_HBox.addWidget(BottomRLabel)
        BottomR_HBox.addWidget(self.BottomR_doubleSpinBox)
        BasicParamBoxLayout.addWidget(BottomRWidget)

        V_Widget = QWidget(BasicParamBox)
        V_HBox = QHBoxLayout(V_Widget)
        V_Label = QLabel("螺旋线前进速度(V)")
        self.V_doubleSpinBox = QDoubleSpinBox(V_Widget)
        self.V_doubleSpinBox.setSingleStep(0.01)
        V_HBox.addWidget(V_Label)
        V_HBox.addWidget(self.V_doubleSpinBox)
        BasicParamBoxLayout.addWidget(V_Widget)

        SubdivisionWidget = QWidget(BasicParamBox)
        Subdivision_HBox = QHBoxLayout(SubdivisionWidget)
        SubdivisionLabel = QLabel("螺纹细分(Subdivision)")
        self.Subdivision_SpinBox = QSpinBox(SubdivisionWidget)
        Subdivision_HBox.addWidget(SubdivisionLabel)
        Subdivision_HBox.addWidget(self.Subdivision_SpinBox)
        BasicParamBoxLayout.addWidget(SubdivisionWidget)

        D_Widget = QWidget(BasicParamBox)
        D_HBox = QHBoxLayout(D_Widget)
        D_Label = QLabel("螺纹宽度/mm(D)")
        self.D_doubleSpinBox = QDoubleSpinBox(D_Widget)
        self.D_doubleSpinBox.setSingleStep(0.1)
        D_HBox.addWidget(D_Label)
        D_HBox.addWidget(self.D_doubleSpinBox)
        BasicParamBoxLayout.addWidget(D_Widget)

        ####################################################

        AdvanceParamBox = QGroupBox("高级参数", self)
        AdvanceParamBoxLayout = QVBoxLayout(AdvanceParamBox)

        AscendingWidget = QWidget(AdvanceParamBox)
        Ascending_HBox = QHBoxLayout(AscendingWidget)
        AscendingLabel = QLabel("螺栓倒角(Ascending)")
        self.Ascending_doubleSpinBox = QDoubleSpinBox(AscendingWidget)
        self.Ascending_doubleSpinBox.setSingleStep(0.1)
        Ascending_HBox.addWidget(AscendingLabel)
        Ascending_HBox.addWidget(self.Ascending_doubleSpinBox)
        AdvanceParamBoxLayout.addWidget(AscendingWidget)

        ChamferingWidget = QWidget(AdvanceParamBox)
        Chamfering_HBox = QHBoxLayout(ChamferingWidget)
        ChamferingLabel = QLabel("螺纹倒角(Chamfering)")
        self.Chamfering_doubleSpinBox = QDoubleSpinBox(ChamferingWidget)
        self.Chamfering_doubleSpinBox.setSingleStep(0.1)
        Chamfering_HBox.addWidget(ChamferingLabel)
        Chamfering_HBox.addWidget(self.Chamfering_doubleSpinBox)
        AdvanceParamBoxLayout.addWidget(ChamferingWidget)

        self.setDefaultValue()

        self.Length_doubleSpinBox.valueChanged.connect(self.update)
        self.TopR_doubleSpinBox.valueChanged.connect(self.update)
        self.BottomR_doubleSpinBox.valueChanged.connect(self.update)
        self.V_doubleSpinBox.valueChanged.connect(self.update)
        self.Subdivision_SpinBox.valueChanged.connect(self.update)
        self.D_doubleSpinBox.valueChanged.connect(self.update)
        self.Ascending_doubleSpinBox.valueChanged.connect(self.update)
        self.Chamfering_doubleSpinBox.valueChanged.connect(self.update)

        #########################################################

        spacer = QSpacerItem(20, 20, QSizePolicy.Minimum,
                             QSizePolicy.Expanding)
        resetParamsBtn = QPushButton("重置参数", self)
        resetParamsBtn.clicked.connect(self.setDefaultValue)
        resetParamsBtn.setIcon(qta.icon('mdi6.refresh'))
        genScrewBtn = QPushButton("生成螺钉", self)
        genScrewBtn.setIcon(qta.icon('fa5s.thumbs-up'))
        ParamWidget = QWidget(self)
        ParamWidgetLayout = QVBoxLayout(ParamWidget)
        ParamWidgetLayout.addWidget(BasicParamBox)
        ParamWidgetLayout.addWidget(AdvanceParamBox)
        ParamWidgetLayout.addSpacerItem(spacer)
        ParamWidgetLayout.addWidget(resetParamsBtn)
        ParamWidgetLayout.addWidget(genScrewBtn)
        ParamWidgetLayout.setContentsMargins(0, 0, 0, 0)

        layout = QHBoxLayout(self)
        layout.addWidget(ParamWidget)
        layout.addWidget(self.pl)

    def genScrewUsingCadQuery(self):
        import cadquery as cq
        import timeit
        from cq_warehouse.thread import (
            IsoThread,
            AcmeThread,
            MetricTrapezoidalThread,
            PlasticBottleThread,
        )
        starttime = timeit.default_timer()
        iso_external_thread = IsoThread(
            major_diameter=5 * MM,
            pitch=2.5 * MM,
            length=50 * MM,
            external=True,
            end_finishes=("fade", "square"),
            hand="left",
        )
        elapsed_time = timeit.default_timer() - starttime
        print(elapsed_time)

        iso_external_core = (
            cq.Workplane("XY")
            .circle(iso_external_thread.min_radius)
            .extrude(iso_external_thread.length)
        )
        iso_external = iso_external_thread.cq_object.fuse(
            iso_external_core.val())
        print(f"{iso_external.isValid()=}")
        iso_external_rotate = iso_external.rotate((0, 0, 0), (1, 0, 0), -90)
        iso_external_rotate.exportStl("A.stl")

    def update(self):
        ui = self
        self.screw_obj.Length = ui.Length_doubleSpinBox.value()
        self.screw_obj.TopR = ui.TopR_doubleSpinBox.value()
        self.screw_obj.BottomR = ui.BottomR_doubleSpinBox.value()
        self.screw_obj.V = ui.V_doubleSpinBox.value()
        self.screw_obj.Subdivision = ui.Subdivision_SpinBox.value()
        self.screw_obj.D = ui.D_doubleSpinBox.value()

        self.screw_obj.Ascending = ui.Ascending_doubleSpinBox.value()
        self.screw_obj.Chamfering = ui.Chamfering_doubleSpinBox.value()
        self.screw_obj.RequestData()
        self.mesh.copy_from(self.screw_obj.mesh)
        self._attachDesignParamsToMesh()
        self.pl.reset_camera()  # Camera坐标归位

    def add_Screw(self):
        """ add a screw to the pyqt frame """
        self.mesh = self.screw_obj.mesh
        self._attachDesignParamsToMesh()
        self.pl.add_mesh(self.mesh, show_edges=False, name="screw")
        self.pl.reset_camera()  # Camera坐标归位
        self.pl.view_xz()  # 视图归位

    def reset_Camera(self):
        self.pl.reset_camera()
        self.pl.view_xz()

    def closeEvent(self, event):
        # self.rwi.close()
        self.pl.close()
        return super().closeEvent(event)
