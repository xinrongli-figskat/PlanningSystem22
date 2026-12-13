from PyQt5.QtWidgets import (QWidget,
                             QLabel,
                             QFileDialog,
                             QTableWidget,
                             QTableWidgetItem,
                             QAbstractItemView,
                             QHeaderView,
                             QProgressDialog,
                             QMenu,
                             QMessageBox)
from PyQt5.QtCore import (Qt,
                          QCoreApplication,
                          QUrl,
                          QProcess,
                          pyqtSignal)
from PyQt5.QtGui import (QCursor,
                         QDesktopServices)
from PyQt5.QtCore import (Qt, QCoreApplication, QUrl, QProcess, pyqtSignal)
import funcs.qt_objects as QtO
import os
import SimpleITK as sitk
import shutil
from pydicom.filereader import dcmread
from pydicom import config as pydicom_conf
from funcs.helpers import get_dir, get_OS
import qtawesome as qta
import pyvista as pv

pydicom_conf.settings.reading_validation_mode = pydicom_conf.IGNORE


class DataLoadPage(QWidget):
    dicomLoadedSignal = pyqtSignal(sitk.SimpleITK.Image, list)
    modelLoadedSignal = pyqtSignal(pv.PolyData)
    pickleLoadedSignal = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)       # 拖拽支持new
        self.pageLayout = QtO.new_layout(self, orient="V")
        self.dicomPath = os.path.normpath(get_dir("Desktop"))  # TODO
        self.dicomPathLine = QtO.new_line_edit(self.dicomPath, locked=True)
        self.dicomDBDir = os.path.join(os.getcwd(), 'DICOMDB')  # TODO
        if not os.path.exists(self.dicomDBDir):
            os.mkdir(self.dicomDBDir)
        self.dicomDBWidget = DICOMDBWidget()
        self.dicomDBWidget.deleteFolderSignal.connect(self.refreshDICOMDB)

        self.modelPath = os.path.normpath(get_dir("Desktop"))  # TODO
        self.modelPathLine = QtO.new_line_edit(self.modelPath, locked=True)
        self.modelDBDir = os.path.join(os.getcwd(), 'MODELDB')  # TODO
        if not os.path.exists(self.modelDBDir):
            os.mkdir(self.modelDBDir)
        self.modelDBWidget = ModelDBWidget()
        self.modelDBWidget.deleteFileSignal.connect(self.refreshModelDB)

        self.dicomPathList = []
        self.dicomMetaList = []
        self.modelPathList = []
        self.pklPath = os.path.normpath(get_dir("Desktop"))  # TODO
        self.setupUI()

    def setupUI(self):
        # 加载 Dicom 影像
        self.setStyleSheet("""
                           QPushButton{min-height:36px;min-width:110px;
                           font-size:14px;font-weight:bold;qproperty-iconSize: 36px;} 
                           QLineEdit{min-height:36px;font-size:18px;font-weight:bold}
                           QLabel{font-size:18px}
                           """)
        dicomDBSettingsButton = QtO.new_button("设置数据库路径", None, width=120)
        dicomDBSettingsButton.setEnabled(False)
        dicomTitle = QLabel("DICOM数据库")
        dicomTitle.setAlignment(Qt.AlignCenter)
        dicomTitle.setStyleSheet("font-size:20px;font-weight:bold;")
        dicomFolderHeader = QLabel("Dicom路径:")
        dicomFolderLine = QtO.new_widget()
        dicomFolderLayout = QtO.new_layout(dicomFolderLine)
        dicomChangeFolder = QtO.new_button(
            "浏览...", self.set_dicomFolder)
        dicomChangeFolder.setIcon(
            qta.icon('mdi6.folder-open-outline', color='#B4B4B4'))
        dicomLoadButton = QtO.new_button("导入", self.import_DICOM)
        dicomLoadButton.setIcon(
            qta.icon('mdi6.database-import-outline', color='#B4B4B4'))
        QtO.add_widgets(
            dicomFolderLayout, [dicomDBSettingsButton, dicomFolderHeader,
                                self.dicomPathLine, dicomChangeFolder, dicomLoadButton]
        )

        dicomDBButtonGroupWidget = QtO.new_widget()
        dicomDBRefreshButton = QtO.new_button("刷新数据库", self.refreshDICOMDB)
        dicomDBRefreshButton.setIcon(
            qta.icon('mdi6.database-refresh-outline', color='#B4B4B4'))
        dicomDBLoadButton = QtO.new_button("加载到视图", self.load_DICOM_fromDB)
        dicomDBLoadButton.setIcon(qta.icon('mdi6.plus', color='#B4B4B4'))
        dicomImportLayout = QtO.new_layout(
            dicomDBButtonGroupWidget, orient="H")
        spacer = QtO.new_spacer("H")
        dicomImportLayout.addSpacerItem(spacer)
        QtO.add_widgets(dicomImportLayout, [
                        dicomDBRefreshButton, dicomDBLoadButton])

        dicomGroupWidget = QtO.new_widget()
        dicomGroupLayout = QtO.new_layout(
            dicomGroupWidget, orient="V", no_spacing=True)
        QtO.add_widgets(dicomGroupLayout, [
                        dicomTitle, dicomFolderLine, self.dicomDBWidget, dicomDBButtonGroupWidget])

        # 加载 3D 模型
        modelDBSettingsButton = QtO.new_button("设置模型库路径", None, width=120)
        modelDBSettingsButton.setEnabled(False)
        modelTitle = QLabel("选择使用Mimics等医学影像软件三维重建后,导出的目标骨骼3D模型(STL格式)")
        modelTitle.setAlignment(Qt.AlignCenter)
        modelTitle.setStyleSheet("font-size:20px;font-weight:bold;")
        modelFolderHeader = QLabel("3D模型路径:")
        modelFolderLine = QtO.new_widget()
        modelFolderLayout = QtO.new_layout(modelFolderLine)
        modelChangeFolder = QtO.new_button(
            "浏览...", self.set_modelFile)
        modelChangeFolder.setIcon(
            qta.icon('mdi6.folder-open-outline', color='#B4B4B4'))
        modelLoadButton = QtO.new_button(
            "导入", self.import_model)
        modelLoadButton.setIcon(
            qta.icon('mdi6.database-import-outline', color='#B4B4B4'))
        QtO.add_widgets(
            modelFolderLayout, [modelDBSettingsButton, modelFolderHeader,
                                self.modelPathLine, modelChangeFolder, modelLoadButton]
        )
        modelDBButtonGroupWidget = QtO.new_widget()
        modelDBRefreshButton = QtO.new_button("刷新模型库", self.refreshModelDB)
        modelDBRefreshButton.setIcon(
            qta.icon('mdi6.database-refresh-outline', color='#B4B4B4'))
        modelDBLoadButton = QtO.new_button("加载到3D", self.load_model_fromDB)
        modelDBLoadButton.setIcon(qta.icon('mdi6.plus', color='#B4B4B4'))
        modelImportLayout = QtO.new_layout(
            modelDBButtonGroupWidget, orient="H")
        spacer = QtO.new_spacer("H")
        modelImportLayout.addSpacerItem(spacer)
        QtO.add_widgets(modelImportLayout, [
                        modelDBRefreshButton, modelDBLoadButton])
        modelGroupWidget = QtO.new_widget()
        modelGroupLayout = QtO.new_layout(
            modelGroupWidget, orient="V", no_spacing=True)
        QtO.add_widgets(modelGroupLayout,
                        [modelTitle, modelFolderLine, self.modelDBWidget, modelDBButtonGroupWidget])
        # 加载pickle文件按钮
        pickleLoadWidget = QtO.new_widget()
        pickleLoadLayout = QtO.new_layout(pickleLoadWidget, orient="H")
        spacer2 = QtO.new_spacer("H")
        pickleLoadLayout.addSpacerItem(spacer2)
        loadPickleButton = QtO.new_button(
            "加载Pickle数据文件", self.load_PickleFile, width=200)
        QtO.add_widgets(pickleLoadLayout, [loadPickleButton])
        # 总布局
        QtO.add_widgets(self.pageLayout, [
                        dicomGroupWidget, modelGroupWidget, pickleLoadWidget])

        self.refreshDICOMDB()  # 初始化后刷新一次数据库
        self.refreshModelDB()  # 初始化后刷新一次数据库

    ######################
    ### Parse DICOMDIR ###
    ######################
    def set_dicomFolder(self):
        dicom_dir = QFileDialog.getExistingDirectory(
            None, "选择DICOM文件夹", ""
        )
        if dicom_dir == '':
            return
        self.dicomPath = os.path.normpath(dicom_dir)
        self.dicomPathLine.setText(self.dicomPath)
        #  Update our stored results folder location.
        # if results_dir:
        #     update_results_cache(results_dir)

    def import_DICOM(self):  # 解决中文路径问题，建立数据库
        path = self.dicomPath
        pathReader = sitk.ImageSeriesReader()
        series_IDs = pathReader.GetGDCMSeriesIDs(path)
        if len(series_IDs) == 0:
            QMessageBox.warning(
                self, "导入DICOM序列", "未找到影像序列，请检查目录", QMessageBox.Ok, QMessageBox.Ok)
            return

        DICOM_import_progress = QProgressDialog(
            'CT数据读取中...', None, 0, len(series_IDs), self)
        DICOM_import_progress.setWindowTitle('正在读取CT,请等待......')
        DICOM_import_progress.setFixedSize(400, 100)
        DICOM_import_progress.setWindowModality(Qt.WindowModal)
        DICOM_import_progress.setWindowFlags(
            Qt.Dialog | Qt.WindowTitleHint)
        DICOM_import_progress.show()
        QCoreApplication.processEvents()

        DICOM_Count = 0
        for series_ID in series_IDs:
            series_file_names = pathReader.GetGDCMSeriesFileNames(
                path, series_ID)
            seriesDBPath = os.path.join(self.dicomDBDir, series_ID)
            if not os.path.exists(seriesDBPath):
                os.mkdir(seriesDBPath)
                # 多序列分割解决方案:
                # https://github.com/pyushkevich/itksnap/blob/master/Common/MultiFrameDicomSeriesSorter.cxx
                # 中的 MFGroupByIPP2Strategy Implementation
                # 使用map
                for series_file in series_file_names:
                    shutil.copy(series_file, seriesDBPath)
            DICOM_Count += 1
            DICOM_import_progress.setValue(DICOM_Count)
            QCoreApplication.processEvents()
        QMessageBox.information(
            self, "导入DICOM序列", "影像序列导入成功！", QMessageBox.Ok, QMessageBox.Ok)
        self.refreshDICOMDB()

    def load_DICOM_fromDB(self):
        currentRow = self.dicomDBWidget.currentRow()
        if currentRow < 0:
            return
        self.processDialogReadCT()
        self.CT_progress.setValue(1)
        series_reader = sitk.ImageSeriesReader()
        seriesDBPathNames = series_reader.GetGDCMSeriesFileNames(
            self.dicomPathList[currentRow])
        # 通过之前获取到的序列的切片路径来读取该序列
        sliceLocationArray = []
        for idx, dcm_path in enumerate(seriesDBPathNames):
            ds = dcmread(dcm_path, stop_before_pixels=True)
            sliceLocation = ds.SliceLocation if hasattr(
                ds, 'SliceLocation') else '0.0'
            sliceLocationArray.append((idx, float(sliceLocation)))
        sortedLocationArray = sorted(sliceLocationArray, key=lambda x: x[1])
        sortedPath = []
        for loc in sortedLocationArray:
            sortedPath.append(seriesDBPathNames[loc[0]])
        self.CT_progress.setValue(2)
        # sitk_image = sitk.GetImageFromArray(sortedImageArray)
        # RefDs = sitk.ReadImage(seriesDBPathNames[0])
        # sitk_image.SetOrigin(RefDs.GetOrigin()) # 坐标原点
        # sitk_image.SetSpacing(RefDs.GetSpacing()) # 像素间距
        # sitk_image.SetDirection(RefDs.GetDirection()) # 方向
        series_reader.SetFileNames(sortedPath)
        # 获取该序列对应的3D图像
        sitk_image = series_reader.Execute()
        self.CT_progress.setValue(3)
        metaData = self.dicomMetaList[currentRow]
        self.dicomLoadedSignal.emit(sitk_image, metaData)

    def refreshDICOMDB(self):
        self.dicomPathList = []
        self.dicomMetaList = []
        self.dicomDBWidget.clear_line()  # 清空之前表中数据
        for dirs in os.listdir(self.dicomDBDir):
            for root, _, files in os.walk(os.path.join(self.dicomDBDir, dirs)):
                first_file_path = os.path.join(
                    root, files[0])  # 选择目录下第一个文件进行读取
                ds = dcmread(first_file_path)
                # Check if Attribute presents
                StudyDate = ds.StudyDate if hasattr(ds, 'StudyDate') else ''
                PatientName = ds.PatientName if hasattr(
                    ds, 'PatientName') else ''
                RequestedProcedureDescription = ds.RequestedProcedureDescription if hasattr(
                    ds, 'RequestedProcedureDescription') else ''
                Modality = ds.Modality if hasattr(ds, 'Modality') else ''
                ImagesInAcquisition = ds.ImagesInAcquisition if hasattr(
                    ds, 'ImagesInAcquisition') else len(files)
                PatientSex = ds.PatientSex if hasattr(ds, 'PatientSex') else ''
                PatientBirthDate = ds.PatientBirthDate if hasattr(
                    ds, 'PatientBirthDate') else ''
                PatientID = ds.PatientID if hasattr(ds, 'PatientID') else ''
                SeriesInstanceUID = ds.SeriesInstanceUID if hasattr(
                    ds, 'SeriesInstanceUID') else ''
                # Check end
                metaData = [StudyDate, PatientName,
                            RequestedProcedureDescription,
                            Modality, ImagesInAcquisition,
                            PatientSex, PatientBirthDate,
                            PatientID, SeriesInstanceUID, root]
                self.dicomDBWidget.insert_line(metaData)  # 向表格中添加一行数据
                self.dicomPathList.append(root)
                self.dicomMetaList.append(metaData)
            self.dicomDBWidget.setCurrentCell(0, 0)  # 设置第一项选中
        self.dicomDBWidget.dicomPathList = self.dicomPathList
        print("DICOM数据库更新成功！")

    ##############################
    ### Parse 3D Model (*.STL) ###
    ##############################

    def set_modelFile(self):
        modelFileName, _ = QFileDialog.getOpenFileName(
            None, "选择模型文件", "", "3D Model Files (*.stl);;All Files (*.*)"
        )
        if modelFileName == '':
            return
        self.modelPath = os.path.normpath(modelFileName)
        self.modelPathLine.setText(self.modelPath)

    def import_model(self):
        path = self.modelPath
        if not os.path.isfile(path):
            return
        _, filename = os.path.split(path)
        if not os.path.exists(os.path.join(self.modelDBDir, filename)):
            shutil.copy(path, self.modelDBDir)
        self.refreshModelDB()

    def load_model_fromDB(self):
        currentRow = self.modelDBWidget.currentRow()
        if currentRow < 0:
            return
        modelData = pv.read(self.modelPathList[currentRow])
        self.modelLoadedSignal.emit(modelData)

    def refreshModelDB(self):
        self.modelPathList = []
        self.modelDBWidget.clear_line()  # 清空之前表中数据
        fileLists = os.listdir(self.modelDBDir)
        count = 0
        for filename in fileLists:
            path = os.path.join(self.modelDBDir, filename)
            if not os.path.isfile(path):
                continue
            count += 1
            filenameOnly, _ = os.path.splitext(filename)
            metaData = [count, filenameOnly, path]
            self.modelDBWidget.insert_line(metaData)  # 向表格中添加一行数据
            self.modelPathList.append(path)
        self.modelDBWidget.modelPathList = self.modelPathList
        self.modelDBWidget.setCurrentCell(0, 0)
        print("模型数据库更新成功！")

    def processDialogReadCT(self):
        steps = 3
        self.CT_progress = QProgressDialog(
            'CT数据读取中...', None, 0, steps, self)
        self.CT_progress.setWindowTitle('正在读取CT,请等待......')
        self.CT_progress.setFixedSize(400, 100)
        self.CT_progress.setWindowModality(Qt.WindowModal)
        self.CT_progress.setWindowFlags(
            Qt.Dialog | Qt.WindowTitleHint)
        self.CT_progress.show()
        QCoreApplication.processEvents()

    ####################################
    ### Load Pickle DataFile (*.pkl) ###
    ####################################

    def load_PickleFile(self):
        pklFileName, _ = QFileDialog.getOpenFileName(
            None, "选择数据文件", "", "Pickle DataFile (*.pkl);;All Files (*.*)"
        )
        if pklFileName == '':
            return
        self.pklPath = os.path.normpath(pklFileName)
        self.pickleLoadedSignal.emit(self.pklPath)

    # 处理拖拽new
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if not urls:
            return
        
        file_path = urls[0].toLocalFile()
        if not os.path.exists(file_path):
            return

        # 判断是文件夹（DICOM）还是文件（STL）
        if os.path.isdir(file_path):
            self.dicomPath = os.path.normpath(file_path)
            self.dicomPathLine.setText(self.dicomPath)
            self.import_DICOM()
        elif file_path.lower().endswith('.stl'):
            self.modelPath = os.path.normpath(file_path)
            self.modelPathLine.setText(self.modelPath)
            self.import_model()
        elif file_path.lower().endswith('.pkl'):
            self.pklPath = os.path.normpath(file_path)
            self.pickleLoadedSignal.emit(self.pklPath)
        else:
            QMessageBox.warning(self, "类型错误", "不支持的文件类型，请拖入文件夹、STL或PKL文件。")


class DICOMDBWidget(QTableWidget):
    deleteFolderSignal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setShowGrid(False)

        self.setSelectionBehavior(QTableWidget.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setEditTriggers(QTableWidget.NoEditTriggers)

        self.verticalHeader().hide()
        self.horizontalHeader().setMinimumSectionSize(75)

        self.setMinimumWidth(400)

        self.init_default()

        self.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.verticalHeader().setDefaultSectionSize(75)

        # 自定义菜单
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        # 创建QMenu信号事件
        self.customContextMenuRequested.connect(self.showMenu)
        self.contextMenu = QMenu(self)
        self.openFolderAction = self.contextMenu.addAction('打开文件夹')
        self.openFolderAction.triggered.connect(self.openFolder)
        self.deleteFolderAction = self.contextMenu.addAction('删除数据')
        self.deleteFolderAction.triggered.connect(self.deleteFolder)
        self.dicomPathList = []
        # self.setStyleSheet("background-color:#2D2D30")

    def init_default(self):
        header = ["研究日期", "患者姓名", "影像描述", "模态", "影像数量",
                  "性别", "出生日期", "患者ID", "系列ID", "路径"]
        self.set_format(10, [20, 20, 20, 20, 10, 10, 10, 20, 20, 200], header)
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

        # Left align text for the file names
        delegate = QtO.AlignLeftDelegate(self)
        for i in range(self.columnCount()):
            self.setItemDelegateForColumn(i, delegate)
            self.horizontalHeader().setSectionResizeMode(i, QHeaderView.Interactive)
        self.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeToContents)  # Date
        self.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeToContents)  # Name
        self.horizontalHeader().setSectionResizeMode(
            6, QHeaderView.ResizeToContents)  # BirthDate
        self.horizontalHeader().setSectionResizeMode(
            7, QHeaderView.ResizeToContents)  # PatientID
        return

    def insert_line(self, datalist: list):
        self.insertRow(self.rowCount())
        for i, data in enumerate(datalist):
            item = QTableWidgetItem(str(data))
            self.setItem(self.rowCount()-1, i, item)

    def clear_line(self):
        for _ in range(self.rowCount()):
            self.removeRow(0)

    # 显示右键菜单
    def showMenu(self):
        # pos 鼠标位置
        # 菜单显示前,将它移动到鼠标点击的位置
        self.contextMenu.exec_(QCursor.pos())  # 在鼠标位置显示

    def openFolder(self):
        if self.currentRow() < 0:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(
            self.dicomPathList[self.currentRow()]))
        print("Opened Folder")

    def deleteFolder(self):
        if self.currentRow() < 0:
            return
        reply = QMessageBox.warning(
            self, "数据删除警告", "即将删除选中数据(同时从硬盘中移除)，要继续吗？", QMessageBox.Ok | QMessageBox.Cancel, QMessageBox.Cancel)
        if reply == QMessageBox.Cancel:
            return
        shutil.rmtree(self.dicomPathList[self.currentRow()])
        self.deleteFolderSignal.emit()
        print("Deleted Folder")


class ModelDBWidget(QTableWidget):
    deleteFileSignal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setShowGrid(False)
        self.setSelectionBehavior(QTableWidget.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setEditTriggers(QTableWidget.NoEditTriggers)

        self.verticalHeader().hide()
        self.horizontalHeader().setMinimumSectionSize(75)

        self.setMinimumWidth(400)

        self.init_default()

        self.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.verticalHeader().setDefaultSectionSize(75)

        # 自定义菜单
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        # 创建QMenu信号事件
        self.customContextMenuRequested.connect(self.showMenu)
        self.contextMenu = QMenu(self)
        self.openFolderAction = self.contextMenu.addAction('打开文件位置')
        self.openFolderAction.triggered.connect(self.openFile)
        self.deleteFolderAction = self.contextMenu.addAction('删除数据')
        self.deleteFolderAction.triggered.connect(self.deleteFile)
        self.modelPathList = []
        # self.setStyleSheet("background-color:#2D2D30")

    def init_default(self):
        header = ["预览图", "名称", "路径"]
        self.set_format(3, [20, 20, 20], header)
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
            self.horizontalHeader().setSectionResizeMode(i, QHeaderView.ResizeToContents)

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
        path = self.modelPathList[self.currentRow()]
        if get_OS() == "Windows":
            args = "/select," + path
            # 默认应该是有explorer(桌面环境)
            QProcess.startDetached("explorer.exe"+" "+args)
        print("Opened File")

    def deleteFile(self):
        if self.currentRow() < 0:
            return
        reply = QMessageBox.warning(
            self, "数据删除警告", "即将删除选中数据(同时从硬盘中移除)，要继续吗？", QMessageBox.Ok | QMessageBox.Cancel, QMessageBox.Cancel)
        if reply == QMessageBox.Cancel:
            return
        os.remove(self.modelPathList[self.currentRow()])
        self.deleteFileSignal.emit()
        print("Deleted File")
