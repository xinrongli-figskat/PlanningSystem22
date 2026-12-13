from PyQt5.QtWidgets import (QWidget,
                             QDialog,
                             QSlider,
                             QPushButton,
                             QLabel,
                             QSpinBox,
                             QProgressDialog)
from PyQt5.QtCore import Qt, pyqtSignal, QCoreApplication
from funcs.dicomWidget import DicomWidget
import funcs.qt_objects as QtO
import vtkmodules.all as vtk
import pyvista as pv
from pyvistaqt import QtInteractor
# import pymeshfix as mf
# from vtk.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor


class ThresholdSegmentationEditor(QDialog):
    sendMeshSignal = pyqtSignal(pv.PolyData)

    def __init__(self, parent):
        super().__init__(parent=parent)
        self.setWindowTitle('阈值分割面板')
        self.setStyleSheet("""
                            QPushButton {min-height:20px;min-width:75px}
                            QLabel {font-size:16px}
                            QSpinBox {min-height:20px;font-size:16px}
                            """)
        self.setMinimumSize(1000, 400)
        self.resize(1280, 500)
        self.XY = DicomWidget("XY")
        self.XZ = DicomWidget("XZ")
        self.YZ = DicomWidget("YZ")
        imageViewWidget = QWidget()
        imageView_layout = QtO.new_layout(imageViewWidget, "H")
        QtO.add_widgets(imageView_layout, [self.XY, self.XZ, self.YZ])
        self.rangeLow = QLabel()
        self.rangeHigh = QLabel()
        layout = QtO.new_layout(self, "V",no_spacing=True)
        self.thresholdSlider = QSlider()
        self.thresholdSlider.setOrientation(Qt.Horizontal)
        self.currentValueSpinBox = QSpinBox()
        self.previewBtn = QPushButton('3D预览')
        self.previewBtn.clicked.connect(self.showVolumeRender)
        self.previewBtn.setEnabled(False)
        self.generateBtn = QPushButton('生成Mesh')
        self.generateBtn.setEnabled(False)
        self.generateBtn.clicked.connect(self.sendMesh)
        toolWidget = QWidget()
        toolLayout = QtO.new_layout(toolWidget, "H")
        QtO.add_widgets(
            toolLayout, [
                self.rangeLow, self.thresholdSlider,
                self.rangeHigh, self.currentValueSpinBox,
                self.previewBtn, self.generateBtn])
        QtO.add_widgets(layout, [imageViewWidget, toolWidget])
        # 设置伪彩色
        self.pColorTable = vtk.vtkLookupTable()
        self.pColorTable.SetRange(0.0, 255.0)
        self.pColorTable.SetNumberOfColors(2)
        # SetTableValue(ColorIndex,RGBA)
        self.pColorTable.SetTableValue(0, 0, 0, 1, 0.0)  # Blue,alpha = 0
        self.pColorTable.SetTableValue(1, 0, 1, 0, 1.0)  # Green,alpha = 1
        self.pColorTable.Build()
        self.threshold_img = None
        self.volumeRenderWindow = None
        self.mesh = None
        self.Inited = False

    def setupImage(self, img):
        self.img = img
        self.XY.setup_screen(self.img)
        self.XZ.setup_screen(self.img)
        self.YZ.setup_screen(self.img)

        (range_min, range_max) = self.img.GetScalarRange()
        self.rangeLow.setText(str(range_min))
        self.rangeHigh.setText(str(range_max))
        self.thresholdSlider.setRange(range_min, range_max)
        currentValue = int((range_min+range_max)/2)
        self.thresholdSlider.setValue(currentValue)
        self.thresholdSlider.valueChanged.connect(self.threshold_image)
        self.currentValueSpinBox.setRange(range_min, range_max)
        self.currentValueSpinBox.setValue(currentValue)
        self.currentValueSpinBox.valueChanged.connect(self.threshold_image)

    def threshold_image(self, value):
        if not self.Inited:
            self.XY.image_viewer.GetImageActor().GetProperty().SetLookupTable(self.pColorTable)
            self.XZ.image_viewer.GetImageActor().GetProperty().SetLookupTable(self.pColorTable)
            self.YZ.image_viewer.GetImageActor().GetProperty().SetLookupTable(self.pColorTable)
            self.previewBtn.setEnabled(True)
            self.generateBtn.setEnabled(True)
            self.Inited = True
        # On Slider Value Changed
        self.currentValueSpinBox.setValue(value)
        self.thresholdSlider.setValue(value)
        thresholder = vtk.vtkImageThreshold()
        thresholder.SetInputData(self.img)
        thresholder.ThresholdByUpper(value)
        thresholder.SetInValue(255)
        thresholder.SetOutValue(0)
        thresholder.Update()
        self.threshold_img = thresholder.GetOutput()
        self.XY.image_viewer.SetInputData(self.threshold_img)
        self.XZ.image_viewer.SetInputData(self.threshold_img)
        self.YZ.image_viewer.SetInputData(self.threshold_img)
        self.XY.image_viewer.Render()
        self.XZ.image_viewer.Render()
        self.YZ.image_viewer.Render()
        self.mesh = None

    def generateMesh(self):
        if self.threshold_img is None:
            return
        gMeshPbar = QProgressDialog('正在生成Mesh,请稍候', None, 0, 5, self)
        gMeshPbar.setWindowTitle('生成Mesh')
        gMeshPbar.setFixedSize(400, 100)
        gMeshPbar.setWindowModality(Qt.WindowModal)
        gMeshPbar.setWindowFlags(
            Qt.Dialog | Qt.WindowTitleHint)
        gMeshPbar.setValue(0)
        gMeshPbar.show()
        QCoreApplication.processEvents()
        thresh = pv.ImageData(self.threshold_img)
        gMeshPbar.setValue(1)
        # Closing - erode then dilate.
        gMeshPbar.setLabelText("正在进行闭运算...")
        QCoreApplication.processEvents()
        erode = thresh.image_dilate_erode(kernel_size=(
            5, 5, 3), erode_value=0, dilate_value=255)
        closed = erode.image_dilate_erode(kernel_size=(
            5, 5, 3), erode_value=255, dilate_value=0)
        gMeshPbar.setValue(2)
        # 中值滤波
        gMeshPbar.setLabelText("正在进行中值滤波...")
        QCoreApplication.processEvents()
        median_smoothed = closed.median_smooth(kernel_size=(11, 11, 5))
        gMeshPbar.setValue(3)
        # 保留最大部分即腰椎部分
        gMeshPbar.setLabelText("正在过滤最大相连区域...")
        QCoreApplication.processEvents()
        largest = median_smoothed.contour([255.0]).connectivity(largest=True)
        gMeshPbar.setValue(4)
        # 光滑模型
        gMeshPbar.setLabelText("正在光滑模型...")
        QCoreApplication.processEvents()
        smoothed_largest = largest.smooth(10, relaxation_factor=1)
        gMeshPbar.setValue(5)
        QCoreApplication.processEvents()
        gMeshPbar.close()
        return smoothed_largest

    def showVolumeRender(self):
        if self.threshold_img is None:
            return
        self.volumeRenderWindow = VolumeRenderWindow(self)
        if self.mesh is None:
            self.mesh = self.generateMesh()
        self.volumeRenderWindow.setupVolume(self.mesh)
        self.volumeRenderWindow.show()

    def sendMesh(self):
        if self.mesh is None:
            self.mesh = self.generateMesh()
        self.sendMeshSignal.emit(self.mesh)
        self.close()

    def closeEvent(self, event):
        if self.volumeRenderWindow is not None:
            self.volumeRenderWindow.close()
        self.XY.close()
        self.XZ.close()
        self.YZ.close()
        return super().closeEvent(event)


class VolumeRenderWindow(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setWindowTitle('3D预览')
        self.resize(1000, 500)
        # self.rwi = QVTKRenderWindowInteractor(self)
        self.pl = QtInteractor(self)
        layout = QtO.new_layout(self, "V", no_spacing=True)
        layout.addWidget(self.pl)

    def setupVolume2(self, img):
        return
        volumeMapper = vtk.vtkGPUVolumeRayCastMapper()
        volumeMapper.SetInputData(img)
        volumeMapper.SetSampleDistance(
            volumeMapper.GetSampleDistance()/2)  # 设置光线采样距离
        # volumeMapper->SetAutoAdjustSampleDistances(0) # 设置图像采样步长
        # volumeMapper->SetImageSampleDistance(4)
        ####################################################
        volumeProperty = vtk.vtkVolumeProperty()
        volumeProperty.SetInterpolationTypeToLinear()
        volumeProperty.ShadeOn()  # 打开或者关闭阴影测试
        volumeProperty.SetAmbient(0.4)
        volumeProperty.SetDiffuse(0.6)  # 漫反射
        volumeProperty.SetSpecular(0.2)  # 镜面反射
        # 设置不透明度
        compositeOpacity = vtk.vtkPiecewiseFunction()
        compositeOpacity.AddPoint(50, 0.00)
        compositeOpacity.AddPoint(120, 0.5)
        compositeOpacity.AddPoint(200, 1.0)
        volumeProperty.SetScalarOpacity(compositeOpacity)  # 设置不透明度传输函数
        # 设置梯度不透明属性
        volumeGradientOpacity = vtk.vtkPiecewiseFunction()
        volumeGradientOpacity.AddPoint(120, 0.0)
        volumeGradientOpacity.AddPoint(150, 0.5)
        volumeGradientOpacity.AddPoint(180, 1.0)
        volumeProperty.SetGradientOpacity(
            volumeGradientOpacity)  # 设置梯度不透明度效果对比
        # 设置颜色属性
        color = vtk.vtkColorTransferFunction()
        color.AddRGBPoint(0.000, 0.00, 0.00, 0.00)
        color.AddRGBPoint(64.00, 1.00, 0.52, 0.30)
        color.AddRGBPoint(190.0, 1.00, 1.00, 1.00)
        color.AddRGBPoint(220.0, 0.20, 0.20, 0.20)
        volumeProperty.SetColor(color)
        #####################################################
        volume = vtk.vtkVolume()
        volume.SetMapper(volumeMapper)
        volume.SetProperty(volumeProperty)
        ren = vtk.vtkRenderer()
        ren.SetBackground(0, 0, 0)
        ren.AddVolume(volume)
        self.rwi.GetRenderWindow().AddRenderer(ren)
        ren.Render()
        self.rwi.Start()

    def setupVolume(self, mesh):
        self.pl.add_mesh(mesh, color='yellow',
                         show_scalar_bar=False, smooth_shading=True)

    def closeEvent(self, event):
        # self.rwi.close()
        self.pl.close()
        return super().closeEvent(event)
