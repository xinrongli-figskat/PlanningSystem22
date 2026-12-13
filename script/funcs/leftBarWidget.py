import pyvista as pv
# from PyQt5.QtWidgets import (
#     QWidget, QLabel, QPushButton, QLineEdit,
#     QSpacerItem, QFrame, QSizePolicy,
#     QTableWidget, QTableWidgetItem, QAbstractItemView,
#     QHeaderView, QMenu, QMessageBox, QSpinBox, QDoubleSpinBox)
from PyQt5.QtWidgets import (
    QWidget, QLabel, QPushButton, QLineEdit,
    QSpacerItem, QFrame, QSizePolicy,
    QTableWidget, QTableWidgetItem, QAbstractItemView,
    QHeaderView, QMenu, QMessageBox, QSpinBox, QDoubleSpinBox, 
    QSlider, QFileDialog, QTextEdit)
from PyQt5.QtCore import Qt, pyqtSignal, QProcess
from PyQt5.QtGui import QCursor
from funcs import qt_objects as QtO
from funcs.helpers import get_OS
from funcs.thresholdSegmentationEditor import ThresholdSegmentationEditor
from screwDesigner.screwDesignerDialog import ScrewDesigner
import os
import qtawesome as qta


class LeftBarWidget(QWidget):
    togglePointSelectSignal = pyqtSignal(bool)
    screwLoadedSignal = pyqtSignal(str)
    automationSignal = pyqtSignal()
    loadScrewtoViewSignal = pyqtSignal(str, list)
    manualLoadScrewtoViewSignal = pyqtSignal(str)
    manualScrewCellCubeResultSignal = pyqtSignal()
    manualScrewPointsResultSignal = pyqtSignal()
    manualCalcSignal = pyqtSignal()
    updatePlanningParamsSignal = pyqtSignal(list)
    passMeshtoPlotterSignal = pyqtSignal(pv.PolyData)
    opacitySignal = pyqtSignal(float)      # 透明度信号new
    # measureSignal = pyqtSignal(bool)       # 测量开关信号new
    addMeasureSignal = pyqtSignal()
    undoMeasureSignal = pyqtSignal()
    clearMeasureSignal = pyqtSignal()      # 三个测量开关信号new
    screenshotSignal = pyqtSignal()        # 截图信号new
    safetyCheckSignal = pyqtSignal(bool)   # 安全检测信号new
    aiPredictSignal = pyqtSignal()       # AI预测置钉点信号new

    mechanicalStabilitySignal = pyqtSignal()
    pulloutSurrogateSignal = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.screwDBDir = os.path.join(
            os.getcwd(), 'MODELDB', 'SCREWDB')  # TODO
        self.screwPathList = []
        self.screwDBWidget = ScrewDBWidget()
        self.screwDBWidget.deleteFileSignal.connect(self.refreshScrewDB)
        self.screwDBWidget.itemSelectionChanged.connect(self.setScrewPath)
        self.selectedScrewPath = ''
        self.img = None
        self.thresholdEditor = None
        self.setupUI()
        # UI设置完成后，初始化参数设置
        self.refreshScrewDB()

    def setupUI(self):
        self.setStyleSheet(
            """
            QPushButton {min-height:36px;font-size:18px;font-weight:bold;qproperty-iconSize: 36px;}
            QSpinBox {min-height:30px;font-size:18px;font-weight:bold}
            QDoubleSpinBox {min-height:30px;font-size:18px;font-weight:bold}
            QLineEdit{min-height:36px;font-size:18px;font-weight:bold}
            QLabel {font-size:16px;}
            """)
        titleStyleSheet = "font-size:24px;font-weight:bold;font-family:Times New Roman;"
        self.patientInfoTitle = QLabel("患者信息")
        self.patientInfoTitle.setAlignment(Qt.AlignCenter)
        self.patientInfoTitle.setStyleSheet(titleStyleSheet)
        self.patientInfoDate = QLabel("研究日期:")
        self.patientInfoName = QLabel("患者姓名:")
        self.patientInfoDescribe = QLabel("影像描述:")
        self.openSegmentEditorBtn = QPushButton('打开阈值分割面板')
        self.openSegmentEditorBtn.setIcon(
            qta.icon('fa5s.adjust', color='#B4B4B4'))
        self.openSegmentEditorBtn.setEnabled(False)
        self.openSegmentEditorBtn.clicked.connect(
            self.openThresholdSegmentationEditor)
        vline0 = QFrame()
        vline0.setFrameShape(QFrame.HLine)
        self.leftBarlayout = QtO.new_layout(self, "V", margins=0)
        QtO.add_widgets(self.leftBarlayout, [
                        self.patientInfoTitle,
                        self.patientInfoDate,
                        self.patientInfoName,
                        self.patientInfoDescribe,
                        self.openSegmentEditorBtn,
                        vline0])
        # === 【新增功能】 ===
        toolsBox = QtO.new_widget()
        toolsLayout = QtO.new_layout(toolsBox, "V", margins=0)
        
        # 骨骼透明度滑块new
        opacityLabel = QLabel("骨骼透明度")
        self.opacitySlider = QSlider(Qt.Horizontal)
        self.opacitySlider.setRange(0, 100)
        self.opacitySlider.setValue(100) # 默认不透明
        self.opacitySlider.valueChanged.connect(
            lambda val: self.opacitySignal.emit(val / 100.0))
        
        # 功能按钮组new
        # btnLayout = QtO.new_layout(orient="H", no_spacing=False)
        measureLabel = QLabel("距离测量工具")
        measureBtnLayout = QtO.new_layout(orient="H", no_spacing=False)
        
        self.addMeasureBtn = QPushButton("+")
        self.addMeasureBtn.setToolTip("新增一条测量")
        self.addMeasureBtn.setFixedWidth(40)
        self.addMeasureBtn.clicked.connect(self.addMeasureSignal.emit)

        self.undoMeasureBtn = QPushButton("撤销")
        self.undoMeasureBtn.setToolTip("删除上一条测量")
        self.undoMeasureBtn.setFixedWidth(50)
        self.undoMeasureBtn.clicked.connect(self.undoMeasureSignal.emit)

        self.clearMeasureBtn = QPushButton("清空")
        self.clearMeasureBtn.setToolTip("清空所有测量")
        self.clearMeasureBtn.setFixedWidth(50)
        self.clearMeasureBtn.clicked.connect(self.clearMeasureSignal.emit)
        
        QtO.add_widgets(measureBtnLayout, [self.addMeasureBtn, self.undoMeasureBtn, self.clearMeasureBtn])
        
        # 测量按钮new
        # self.measureBtn = QPushButton("测量")
        # self.measureBtn.setCheckable(True)
        # self.measureBtn.clicked.connect(self.toggleMeasurement)
        # self.measureBtn.setStyleSheet("QPushButton:checked {background-color: lime; color: black;}")
        
        # 截图按钮new
        otherBtnLayout = QtO.new_layout(orient="H", no_spacing=False)
        self.screenShotBtn = QPushButton("截图")
        self.screenShotBtn.clicked.connect(self.screenshotSignal.emit)
        
        # 安全检测按钮new
        self.safetyBtn = QPushButton("安全色")
        self.safetyBtn.setCheckable(True)
        self.safetyBtn.clicked.connect(self.toggleSafetyView)
        self.safetyBtn.setStyleSheet("QPushButton:checked {background-color: yellow; color: black;}")

        # QtO.add_widgets(btnLayout, [self.measureBtn, self.screenShotBtn, self.safetyBtn])
        QtO.add_widgets(otherBtnLayout, [self.screenShotBtn, self.safetyBtn])
        # QtO.add_widgets(toolsLayout, [opacityLabel, self.opacitySlider, btnLayout])
        QtO.add_widgets(toolsLayout, [
            opacityLabel, self.opacitySlider, 
            measureLabel, measureBtnLayout, 
            otherBtnLayout
        ])
        
        toolLine = QFrame()
        toolLine.setFrameShape(QFrame.HLine)

        self.leftBarlayout.addWidget(toolsBox)
        self.leftBarlayout.addWidget(toolLine)
        # === 【新增功能】 ===
        ######################################################
        TitleLabel = QLabel("螺钉模型选择")
        TitleLabel.setAlignment(Qt.AlignCenter)
        TitleLabel.setStyleSheet(titleStyleSheet)
        refreshDBBtn = QPushButton("刷新数据库")
        refreshDBBtn.setIcon(
            qta.icon('mdi6.database-refresh-outline', color='#B4B4B4'))
        refreshDBBtn.clicked.connect(self.refreshScrewDB)
        openScrewDesignerBtn = QPushButton("螺钉设计器")
        openScrewDesignerBtn.setIcon(
            qta.icon('mdi6.screw-flat-top', color='#B4B4B4'))
        openScrewDesignerBtn.clicked.connect(self.openScrewDesigner)
        screwDBBtnGroup = QtO.new_widget()
        screwDBBtnGroupLayout = QtO.new_layout(screwDBBtnGroup, "H", margins=0)
        QtO.add_widgets(screwDBBtnGroupLayout, [
                        openScrewDesignerBtn, refreshDBBtn])
        QtO.add_widgets(self.leftBarlayout,
                        [TitleLabel, self.screwDBWidget, screwDBBtnGroup])
        ######################################################
        vline3 = QFrame()
        vline3.setFrameShape(QFrame.HLine)
        self.leftBarlayout.addWidget(vline3)
        ################################################
        manualPlacementWidget = QtO.new_widget()
        manualPlacementWidgetLayout = QtO.new_layout(
            manualPlacementWidget, "V", margins=0)
        manualPlacementeTitle = QLabel('手动置钉面板(Mimic导出)')
        manualPlacementeTitle.setAlignment(Qt.AlignCenter)
        manualPlacementeTitle.setStyleSheet(titleStyleSheet)
        self.manualLoadBtn = QPushButton("加载螺钉")
        self.manualLoadBtn.setIcon(
            qta.icon('mdi6.screw-flat-top', color='#B4B4B4'))
        self.manualLoadBtn.clicked.connect(
            lambda: self.manualLoadScrewtoViewSignal.emit(self.selectedScrewPath))
        self.manualResultCellCubeBtn = QPushButton("Cell风格结果")
        self.manualResultCellCubeBtn.setIcon(
            qta.icon('mdi6.cube-outline', color='#B4B4B4'))
        self.manualResultCellCubeBtn.clicked.connect(
            self.manualScrewCellCubeResultSignal.emit)
        self.manualResultPointsBtn = QPushButton("Points风格结果")
        self.manualResultPointsBtn.setIcon(
            qta.icon('mdi6.dots-grid', color='#B4B4B4'))
        self.manualResultPointsBtn.clicked.connect(
            self.manualScrewPointsResultSignal.emit)
        
        self.manualCalcBtn = QPushButton("计算结果")
        self.manualCalcBtn.setIcon(
            qta.icon('mdi6.calculator', color='#B4B4B4'))
        self.manualCalcBtn.clicked.connect(self.manualCalcSignal.emit)

        self.mechanicalStabilityBtn = QPushButton("生物力学稳定性评分")
        self.mechanicalStabilityBtn.setIcon(
            qta.icon('mdi6.chart-line', color='#B4B4B4'))
        self.mechanicalStabilityBtn.clicked.connect(
            self.mechanicalStabilitySignal.emit)

        self.pulloutSurrogateBtn = QPushButton("实验数据驱动抗拔出力估算")
        self.pulloutSurrogateBtn.setIcon(
            qta.icon('mdi6.chart-bell-curve', color='#B4B4B4'))
        self.pulloutSurrogateBtn.clicked.connect(
            self.pulloutSurrogateSignal.emit)

        manualCalcDisplayWidget = QWidget()
        manualCalcDisplayLayout = QtO.new_layout(
            manualCalcDisplayWidget, "H", margins=0)
        manualCalcResultLabel = QLabel("平均CT值:")
        self.manualCalcResultField = QLineEdit()
        self.manualCalcResultField.setReadOnly(True)
        manualCalcClearResultBtn = QPushButton("清除")
        manualCalcClearResultBtn.setIcon(
            qta.icon('mdi6.trash-can-outline', color='#B4B4B4'))
        manualCalcClearResultBtn.clicked.connect(
            self.manualCalcResultField.clear)
        QtO.add_widgets(manualCalcDisplayLayout,
                        [manualCalcResultLabel,
                         self.manualCalcResultField,
                         manualCalcClearResultBtn])

        self.mechanicalStabilityResultText = QTextEdit()
        self.mechanicalStabilityResultText.setReadOnly(True)
        self.mechanicalStabilityResultText.setMinimumHeight(150)
        self.mechanicalStabilityResultText.setPlaceholderText("生物力学稳定性评分结果")

        QtO.add_widgets(manualPlacementWidgetLayout,
                        [manualPlacementeTitle,
                         self.manualLoadBtn,
                         self.manualResultPointsBtn,
                         self.manualResultCellCubeBtn,
                         self.manualCalcBtn,
                         manualCalcDisplayWidget,
                         self.mechanicalStabilityBtn,
                         self.pulloutSurrogateBtn,
                         self.mechanicalStabilityResultText])
        self.leftBarlayout.addWidget(manualPlacementWidget)
        ##############################################################
        insertPositionTitle = QLabel('入钉点选择')
        insertPositionTitle.setAlignment(Qt.AlignCenter)
        insertPositionTitle.setStyleSheet(
            titleStyleSheet)
        self.insertPositionCordLabel = QLabel('点坐标:x,y,z')
        self.insertPositionbtn = QPushButton('开启交互选点', self)
        self.insertPositionbtn.setIcon(qta.icon('msc.target', color='black'))
        self.insertPositionbtn.setStyleSheet(
            "background-color:lime;color:black")  # 绿色
        self.insertPositionbtn.clicked.connect(
            self.toggleInteractivePointSelection)
        self.PointPickEnabled = False
        self.pointPicked = []
        loadScrewBtn = QPushButton('加载螺钉')
        loadScrewBtn.setIcon(qta.icon('mdi6.plus-thick', color='#B4B4B4'))
        loadScrewBtn.clicked.connect(
            lambda: self.loadScrewtoViewSignal.emit(self.selectedScrewPath, self.pointPicked))
        autoPlanningBtn = QPushButton('自动置钉')
        autoPlanningBtn.setIcon(qta.icon('mdi6.auto-fix', color='#B4B4B4'))
        autoPlanningBtn.clicked.connect(self.automationSignal.emit)

        aiPredictBtn = QPushButton('AI预测')
        print("AI Button Created")
        aiPredictBtn.setIcon(qta.icon('fa5s.brain', color='#B4B4B4'))
        aiPredictBtn.clicked.connect(self.aiPredictSignal.emit)

        vline1 = QFrame()
        vline1.setFrameShape(QFrame.HLine)
        leftMidWidget = QWidget()
        leftMidLayout = QtO.new_layout(leftMidWidget, "V", margins=0)
        QtO.add_widgets(leftMidLayout, [
                        insertPositionTitle,
                        self.insertPositionCordLabel,
                        self.insertPositionbtn,
                        loadScrewBtn,
                        autoPlanningBtn,
                        aiPredictBtn])
        print(leftMidLayout.count())

        self.leftBarlayout.addWidget(vline1)
        self.leftBarlayout.addWidget(leftMidWidget)
        vline2 = QFrame()
        vline2.setFrameShape(QFrame.HLine)
        self.leftBarlayout.addWidget(vline2)
        ######################################################
        # self.bestTitleLabel = QLabel('最优置钉方案')
        # self.bestTitleLabel.setAlignment(Qt.AlignCenter)
        # self.bestTitleLabel.setStyleSheet(titleStyleSheet)
        # self.bestHorizonalLabel = QLabel('矢状位角度：')
        # self.bestHorizonalLabel.setStyleSheet(normalStyleSheet)
        # self.bestVerticalLabel = QLabel('轴状位角度：')
        # self.bestVerticalLabel.setStyleSheet(normalStyleSheet)
        lengthMesurementUnit = "mm"
        degreeMesurementUnit = "度"
        screwParamTitle = QLabel('置钉参数设置')
        screwParamTitle.setAlignment(Qt.AlignCenter)
        screwParamTitle.setStyleSheet(titleStyleSheet)
        screwParam_ValidLength = QLabel('有效长度:')
        self.screwParam_ValidLengthSpinBox = QSpinBox()
        self.screwParam_ValidLengthSpinBox.setValue(40)
        validLine = QtO.new_layout(orient="H", margins=0)
        QtO.add_widgets(validLine, [
                        screwParam_ValidLength, self.screwParam_ValidLengthSpinBox, QLabel(lengthMesurementUnit)])
        screwParam_XRange = QLabel('矢状位范围:')
        self.screwParam_XRangeSpinBox = QSpinBox()
        self.screwParam_XRangeSpinBox.setValue(10)
        xrangeLine = QtO.new_layout(orient="H", margins=0)
        QtO.add_widgets(xrangeLine, [
                        screwParam_XRange, self.screwParam_XRangeSpinBox, QLabel(degreeMesurementUnit)])
        screwParam_YRange = QLabel('轴状位范围:')
        self.screwParam_YRangeSpinBox = QSpinBox()
        self.screwParam_YRangeSpinBox.setValue(10)
        yrangeLine = QtO.new_layout(orient="H", margins=0)
        QtO.add_widgets(yrangeLine, [
                        screwParam_YRange, self.screwParam_YRangeSpinBox, QLabel(degreeMesurementUnit)])
        screwParam_Precision = QLabel('规划角度精度:')
        self.screwParam_PrecisionSpinBox = QDoubleSpinBox()
        self.screwParam_PrecisionSpinBox.setValue(1.0)
        self.screwParam_PrecisionSpinBox.setSingleStep(0.5)
        precisionLine = QtO.new_layout(orient="H", margins=0)
        QtO.add_widgets(precisionLine, [
                        screwParam_Precision, self.screwParam_PrecisionSpinBox, QLabel(degreeMesurementUnit)])
        applyParamBtn = QPushButton("应用置钉参数")
        applyParamBtn.setIcon(
            qta.icon('mdi6.hammer-screwdriver', color='#B4B4B4'))
        applyParamBtn.clicked.connect(self.updatePlanningParams)
        leftDownWidget = QWidget()
        leftDownLayout = QtO.new_layout(leftDownWidget, "V", margins=0)
        QtO.add_widgets(leftDownLayout, [
                        screwParamTitle,
                        validLine,
                        xrangeLine,
                        yrangeLine,
                        precisionLine,
                        applyParamBtn])

        self.leftBarlayout.addWidget(leftDownWidget)
        vline4 = QFrame()
        vline4.setFrameShape(QFrame.HLine)
        self.leftBarlayout.addWidget(vline4)
        spacer2 = QSpacerItem(20, 20, QSizePolicy.Minimum,
                              QSizePolicy.Expanding)
        self.leftBarlayout.addItem(spacer2)
        ######################################################
        # self.resultTitle = QLabel('螺纹周围密度值:')
        # self.resultTitle.setAlignment(Qt.AlignLeft)
        # self.resultTitle.setStyleSheet(normalStyleSheet)
        # self.leftBarlayout.addWidget(self.resultTitle)
        # self.resultFrame = QFrame()
        # self.resultFrame.setMaximumHeight(150)
        # self.resultFrame.setStyleSheet('background-color: darkgrey')
        # self.leftBarlayout.addWidget(self.resultFrame)

    def setManualResult(self, result: str):
        self.manualCalcResultField.setText(result)

    def setMechanicalStabilityResult(self, result: str):
        self.mechanicalStabilityResultText.setPlainText(result)

    def appendMechanicalStabilityResult(self, text: str):
        self.mechanicalStabilityResultText.append(text)

    def toggleInteractivePointSelection(self):
        self.PointPickEnabled = not self.PointPickEnabled
        if self.PointPickEnabled is True:
            self.insertPositionbtn.setText("关闭交互选点")
            self.insertPositionbtn.setStyleSheet(
                "background-color:red;color:white")
            self.insertPositionbtn.setIcon(
                qta.icon('msc.target', color='white'))
        else:
            self.insertPositionbtn.setText("开启交互选点")
            self.insertPositionbtn.setStyleSheet(
                "background-color:lime;color:black")
            self.insertPositionbtn.setIcon(
                qta.icon('msc.target', color='black'))
        self.togglePointSelectSignal.emit(self.PointPickEnabled)

    def setPointInfo(self, point: list):
        self.pointPicked = point
        self.insertPositionCordLabel.setText(
            "点坐标:x:{0},y:{1},z:{2}".format(point[0], point[1], point[2]))

    def setMetaData(self, metaData: list):
        '''
        # 2023/03/04 meta格式
        metaData = [StudyDate, PatientName,        # 0,1
                    RequestedProcedureDescription, # 2
                    Modality, ImagesInAcquisition, # 3,4
                    PatientSex, PatientBirthDate,  # 5,6
                    PatientID, SeriesInstanceUID, root] #7,8,9
        '''
        self.patientInfoDate.setText("研究日期:"+str(metaData[0]))
        self.patientInfoName.setText("患者姓名:"+str(metaData[1]))
        self.patientInfoDescribe.setText("影像描述:"+str(metaData[2]))

    def refreshScrewDB(self):
        self.screwPathList = []
        self.screwDBWidget.clear_line()  # 清空之前表中数据
        fileLists = os.listdir(self.screwDBDir)
        for filename in fileLists:
            path = os.path.join(self.screwDBDir, filename)
            if not os.path.isfile(path):
                continue
            metaData = [filename]
            self.screwDBWidget.insert_line(metaData)  # 向表格中添加一行数据
            self.screwPathList.append(path)
        self.screwDBWidget.screwPathList = self.screwPathList
        self.screwDBWidget.setCurrentCell(0, 0)
        print("螺钉数据库更新成功！")

    def setScrewPath(self):
        currentRow = self.screwDBWidget.currentRow()
        if currentRow < 0:
            return
        if len(self.screwPathList) == 0:
            return
        self.selectedScrewPath = self.screwPathList[currentRow]

    def openScrewDesigner(self):
        self.screwDesigner = ScrewDesigner()
        self.screwDesigner.show()

    def setInputImg(self, img):
        self.img = img
        self.openSegmentEditorBtn.setEnabled(True)

    def openThresholdSegmentationEditor(self):
        if self.img is None:
            return
        self.thresholdEditor = ThresholdSegmentationEditor(None)
        self.thresholdEditor.setupImage(self.img)
        self.thresholdEditor.sendMeshSignal.connect(
            self.passMeshtoPlotterSignal.emit)
        self.thresholdEditor.show()

    def updatePlanningParams(self):
        params = [self.screwParam_ValidLengthSpinBox.value(),
                  self.screwParam_XRangeSpinBox.value(),
                  self.screwParam_YRangeSpinBox.value(),
                  self.screwParam_PrecisionSpinBox.value()]
        self.updatePlanningParamsSignal.emit(params)

    # 按钮回调逻辑new
    # def toggleMeasurement(self):
    #     self.measureSignal.emit(self.measureBtn.isChecked())

    def toggleSafetyView(self):
        self.safetyCheckSignal.emit(self.safetyBtn.isChecked())



class ScrewDBWidget(QTableWidget):
    deleteFileSignal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setShowGrid(False)
        self.setSelectionBehavior(QTableWidget.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setEditTriggers(QTableWidget.NoEditTriggers)

        self.verticalHeader().hide()
        self.horizontalHeader().setMinimumSectionSize(75)

        self.setFixedHeight(160)

        self.init_default()

        self.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.verticalHeader().setDefaultSectionSize(40)

        # 自定义菜单
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        # 创建QMenu信号事件
        self.customContextMenuRequested.connect(self.showMenu)
        self.contextMenu = QMenu(self)
        self.openFolderAction = self.contextMenu.addAction('打开文件位置')
        self.openFolderAction.triggered.connect(self.openFile)
        self.deleteFolderAction = self.contextMenu.addAction('删除数据')
        self.deleteFolderAction.triggered.connect(self.deleteFile)
        self.screwPathList = []

    def init_default(self):
        header = ["文件名"]
        self.set_format(1, [20], header)
        return

    def set_format(self, column_count, widths, header):
        # Add columns, column info, and column size
        self.setWordWrap(False)  # 关闭自动换行,不然显示不全
        self.setColumnCount(0)
        self.setColumnCount(column_count)
        for i in range(column_count):
            self.setColumnWidth(i, widths[i])

        self.setHorizontalHeaderLabels(header)
        self.horizontalHeader().setSectionsMovable(True)

        delegate = QtO.AlignLeftDelegate(self)
        for i in range(self.columnCount()):
            self.setItemDelegateForColumn(i, delegate)
            self.horizontalHeader().setSectionResizeMode(i, QHeaderView.Stretch)

    def insert_line(self, datalist: list):
        self.insertRow(self.rowCount())
        for i, data in enumerate(datalist):
            item = QTableWidgetItem(str(data))
            self.setItem(self.rowCount()-1, i, item)

    def clear_line(self):
        for _ in range(self.rowCount()):
            self.removeRow(0)

    def showMenu(self):
        # pos 鼠标位置
        # 菜单显示前,将它移动到鼠标点击的位置
        self.contextMenu.exec_(QCursor.pos())  # 在鼠标位置显示

    def openFile(self):
        if self.currentRow() < 0:
            return
        path = self.screwPathList[self.currentRow()]
        if get_OS() == "Windows":
            args = "/select," + path
            # 默认应该是有explorer(桌面环境)
            QProcess.startDetached("explorer.exe"+" "+args)
        print("Opened Screw")

    def deleteFile(self):
        if self.currentRow() < 0:
            return
        reply = QMessageBox.warning(
            self, "数据删除警告", "即将删除选中数据(同时从硬盘中移除)，要继续吗？", QMessageBox.Ok | QMessageBox.Cancel, QMessageBox.Cancel)
        if reply == QMessageBox.Cancel:
            return
        os.remove(self.screwPathList[self.currentRow()])
        self.deleteFileSignal.emit()
        print("Deleted Screw")
