from PyQt5.QtWidgets import QWidget, QFrame, QSizePolicy, QVBoxLayout
from PyQt5.QtGui import QMouseEvent, QWheelEvent
from PyQt5.QtCore import Qt
import vtkmodules.all as vtk
from vtk.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor


class DicomWidget(QFrame):
    def __init__(self, Orientation="XZ"):
        super().__init__()  # 继承父类构造函数
        self.vtkWidget = MyVTKRenderWindowInteractor(self)
        self.vtkWidget.setSizePolicy(QSizePolicy.Expanding,
                                     QSizePolicy.Expanding)
        self.VBoxlayout = QVBoxLayout(self)
        self.VBoxlayout.addWidget(self.vtkWidget)
        self.VBoxlayout.setContentsMargins(0, 0, 0, 0)
        self.image_viewer = None
        self.orientation_text_mapper = None
        self.slice_text_mapper = None
        self.ren_win = None
        self.screwActor = None
        self.Orientation = Orientation
        self.setStyleSheet("background-color:cyan;")
        self.m_pressIndex = [0.0, 0.0, 0.0]
        self.img = None
        self.contours = []

    def setup_screen(self, img:vtk.vtkImageData):
        self.clear_comparison()
        if self.image_viewer is not None:
            self.iren.RemoveObserver(self.key_observer)
            self.ren_win.RemoveRenderer(self.image_viewer.GetRenderer())
        # vtkImageViewer2 slices are axis-aligned in index space. Keep the
        # physical CT intact for LPS conversion even with oblique acquisitions.
        self.physical_image = img
        self.img = vtk.vtkImageData()
        self.img.ShallowCopy(img)
        aligned = vtk.vtkMatrix3x3()
        aligned.Identity()
        self.img.SetDirectionMatrix(aligned)
        self.image_viewer = vtk.vtkImageViewer2()
        # self.image_viewer = vtk.vtkResliceImageViewer()
        # self.image_viewer.SetResliceModeToAxisAligned()
        min_val, max_val = self.img.GetScalarRange()
        self.image_viewer.SetColorLevel(int((min_val+max_val)/2)) # 窗位
        self.image_viewer.SetColorWindow(int(max_val-min_val)) # 窗宽
        self.image_viewer.OffScreenRenderingOn()  # 防止闪过弹窗
        self.spacing = self.img.GetSpacing()
        self.origin = self.img.GetOrigin()
        if self.Orientation == "XZ":
            self.image_viewer.SetSliceOrientationToXZ()  # default
        if self.Orientation == "XY":
            self.image_viewer.SetSliceOrientationToXY()
        if self.Orientation == "YZ":
            self.image_viewer.SetSliceOrientationToYZ()
        self.image_viewer.SetInputData(self.img)
        self.ren_win = self.vtkWidget.GetRenderWindow()

        self.ren_win.AddRenderer(self.image_viewer.GetRenderer())
        self.image_viewer.SetRenderWindow(self.ren_win)
        self.iren = self.image_viewer.GetRenderWindow().GetInteractor()
        self.interactorStyle = vtk.vtkInteractorStyleImage()
        self.iren.SetInteractorStyle(self.interactorStyle)
        self.key_observer = self.iren.AddObserver('KeyPressEvent', self.keypress_callback, 1.0)

        self.image_viewer.SetSlice(round(self.image_viewer.GetSliceMax()/2))

        # rcw = self.image_viewer.GetResliceCursorWidget()
        # rep = rcw.GetRepresentation()
        # if self.Orientation == "YZ":
        #     rep.GetResliceCursorActor().GetCursorAlgorithm().SetReslicePlaneNormal(2)
        # if self.Orientation == "XZ":
        #     rep.GetResliceCursorActor().GetCursorAlgorithm().SetReslicePlaneNormal(1)
        # if self.Orientation == "XY":
        #     rep.GetResliceCursorActor().GetCursorAlgorithm().SetReslicePlaneNormal(0)
        # self.image_viewer.GetRenderer().AddActor(rep)
        text_prop = vtk.vtkTextProperty()
        text_prop.SetFontFamilyToCourier()
        text_prop.SetFontSize(20)
        text_prop.SetVerticalJustificationToBottom()
        text_prop.SetJustificationToLeft()

        self.orientation_text_mapper = vtk.vtkTextMapper()
        orientation_msg = self.Orientation
        self.orientation_text_mapper.SetInput(orientation_msg)
        self.orientation_text_mapper.SetTextProperty(text_prop)

        self.slice_text_mapper = vtk.vtkTextMapper()
        slice_msg = f"{self.image_viewer.GetSlice()} / {self.image_viewer.GetSliceMax()}"
        self.slice_text_mapper.SetInput(slice_msg)
        self.slice_text_mapper.SetTextProperty(text_prop)

        orientation_text_actor = vtk.vtkActor2D()
        orientation_text_actor.SetMapper(self.orientation_text_mapper)
        orientation_text_actor.SetPosition(15, 20)

        slice_text_actor = vtk.vtkActor2D()
        slice_text_actor.SetMapper(self.slice_text_mapper)
        slice_text_actor.SetPosition(15, 0)

        self.image_viewer.GetRenderer().AddActor2D(orientation_text_actor)
        self.image_viewer.GetRenderer().AddActor2D(slice_text_actor)
        self.image_viewer.GetRenderer().ResetCamera()
        self.image_viewer.GetRenderer().GetActiveCamera().SetViewAngle(15)
        #     self.image_viewer.GetRenderer().GetActiveCamera().SetParallelProjection(True)
        self.image_viewer.Render()
        self.iren.Initialize()
        self.m_picker = vtk.vtkPointPicker()
        self.m_picker.PickFromListOn()
        self.imageActor = self.image_viewer.GetImageActor()
        self.m_picker.AddPickList(self.imageActor)

        if self.Orientation == "XY":
            camera = self.image_viewer.GetRenderer().GetActiveCamera()
            camera.SetRoll(180)  # 上下反转

    def clear_comparison(self):
        if self.contours:
            for actor, _, _ in self.contours:
                self.image_viewer.GetRenderer().RemoveActor2D(actor)
            self.contours = []
            self.image_viewer.Render()

    def show_comparison(self, meshes, focus):
        """Contours of the physical screws at the current CT index, above the image."""
        self.clear_comparison()
        axis = self.image_viewer.GetSliceOrientation()
        index = [0.] * 3
        self.physical_image.TransformPhysicalPointToContinuousIndex(focus, index)
        self.image_viewer.SetSlice(int(round(index[axis])))
        # Fit the slice after changing from the single-plotter view to the grid.
        self.image_viewer.GetRenderer().ResetCamera()
        # Map LPS to the axis-aligned display using CT direction, origin and spacing.
        matrix = vtk.vtkMatrix4x4()
        vtk.vtkMatrix4x4.Multiply4x4(self.img.GetIndexToPhysicalMatrix(),
                                   self.physical_image.GetPhysicalToIndexMatrix(), matrix)
        transform = vtk.vtkTransform()
        transform.SetMatrix(matrix)
        for mesh, color, width in meshes:
            display = vtk.vtkTransformPolyDataFilter()
            display.SetTransform(transform)
            display.SetInputData(mesh)
            plane = vtk.vtkPlane()
            plane.SetNormal(*(int(i == axis) for i in range(3)))
            cut = vtk.vtkCutter()
            cut.SetInputConnection(display.GetOutputPort())
            cut.SetCutFunction(plane)
            coords = vtk.vtkCoordinate()
            coords.SetCoordinateSystemToWorld()
            mapper = vtk.vtkPolyDataMapper2D()
            mapper.SetTransformCoordinate(coords)
            mapper.SetInputConnection(cut.GetOutputPort())
            mapper.ScalarVisibilityOff()
            actor = vtk.vtkActor2D()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*color)
            actor.GetProperty().SetLineWidth(width)
            self.image_viewer.GetRenderer().AddActor2D(actor)
            self.contours.append((actor, plane, cut))
        self.updateMsg()

    def setup_screwOnImage(self, screwActor, point):
        if self.image_viewer is None:
            print("Plz,InitImageViewerFirst!")
        self.screwActor = screwActor
        self.image_viewer.GetRenderer().AddActor(self.screwActor)
        self.locate_screw(point)
        self.updateMsg()

    def locate_screw(self, point):
        if self.Orientation == 'XY':
            self.image_viewer.SetSlice(
                int((point[2]-self.origin[2])/self.spacing[2]))
        if self.Orientation == 'XZ':
            self.image_viewer.SetSlice(
                int((point[1]-self.origin[1])/self.spacing[1]))
        if self.Orientation == 'YZ':
            self.image_viewer.SetSlice(
                int((point[0]-self.origin[0])/self.spacing[0]))

    def clearScrew(self):
        if self.screwActor is not None:
            self.image_viewer.GetRenderer().RemoveActor(self.screwActor)
            self.screwActor = None
        self.image_viewer.Render()

    def keypress_callback(self, obj, ev):
        key = obj.GetKeySym()
        if key == 'Up':
            cur_slice = self.image_viewer.GetSlice()
            if cur_slice < self.image_viewer.GetSliceMax():
                self.image_viewer.SetSlice(cur_slice + 1)
        if key == 'Down':
            cur_slice = self.image_viewer.GetSlice()
            if cur_slice > self.image_viewer.GetSliceMin():
                self.image_viewer.SetSlice(cur_slice - 1)
        self.updateMsg()

    def calculateImageIndex(self, image_cordinate: list[int]):
        renderer = self.image_viewer.GetRenderer()
        image = self.image_viewer.GetInput()

        interactor = self.iren
        clickPos = interactor.GetEventPosition()
        self.m_picker.Pick(clickPos[0], clickPos[1], 0.0, renderer)

        pos = self.m_picker.GetPickPosition()
        spacing = image.GetSpacing()
        origin = image.GetOrigin()

        image_cordinate[0] = pos[0] - origin[0]
        image_cordinate[1] = pos[1] - origin[1]
        image_cordinate[2] = pos[2] - origin[2]

        for i in range(0, 3):
            index = int(image_cordinate[i] / spacing[i])
            deltaX = image_cordinate[i] - index * spacing[i]
            if (deltaX > spacing[i]/2.0):
                index += 1
            image_cordinate[i] = index
        return

    def get_coordinatesIndex(self, image_cordinate: list):
        renderer = self.image_viewer.GetRenderer()
        image = self.image_viewer.GetInput()

        interactor = self.iren
        clickPos = interactor.GetEventPosition()
        self.m_picker.Pick(clickPos[0], clickPos[1], 0.0, renderer)

        pos = self.m_picker.GetPickPosition()
        spacing = image.GetSpacing()

        for i in range(0, 3):
            image_cordinate[i] = pos[i] / spacing[i]
        return

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            print(self.Orientation, end=':')
            self.calculateImageIndex(self.m_pressIndex)
            # self.get_coordinatesIndex(self.m_pressIndex) # 真实选择坐标
            print(self.m_pressIndex)
        # return super().mousePressEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.angleDelta().y() > 0:
            cur_slice = self.image_viewer.GetSlice()
            if cur_slice < self.image_viewer.GetSliceMax():
                self.image_viewer.SetSlice(cur_slice + 1)
        else:
            cur_slice = self.image_viewer.GetSlice()
            if cur_slice > self.image_viewer.GetSliceMin():
                self.image_viewer.SetSlice(cur_slice - 1)
        self.updateMsg()

    def updateMsg(self):
        if self.contours:
            axis = self.image_viewer.GetSliceOrientation()
            origin = list(self.img.GetOrigin())
            origin[axis] += self.img.GetSpacing()[axis] * self.image_viewer.GetSlice()
            for _, plane, _ in self.contours:
                plane.SetOrigin(*origin)
        slice_msg = f"{self.image_viewer.GetSlice()} / {self.image_viewer.GetSliceMax()}"
        self.slice_text_mapper.SetInput(slice_msg)
        self.image_viewer.Render()

    def close(self):
        self.image_viewer.GetRenderWindow().Finalize()


class MyVTKRenderWindowInteractor(QVTKRenderWindowInteractor):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.parent().mousePressEvent(event)
        return super().mousePressEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        self.parent().wheelEvent(event)
        event.accept()
