from PyQt5.QtWidgets import(
    QWidget, QLabel, QGridLayout
)
from PyQt5.QtCore import Qt
from funcs.dicomWidget import DicomWidget


class ImageViewWidget(QWidget):
    def __init__(self, plotter):
        super().__init__()  # 继承父类构造函数
        self.plotter = plotter
        view3Style = 'background-color: black;color:white;font-size:30px;font-weight:bold'
        self.ax_label = QLabel('横断面')
        self.ax_label.setAlignment(Qt.AlignCenter)
        self.ax_label.setStyleSheet(view3Style)
        self.cor_label = QLabel('冠状面')
        self.cor_label.setAlignment(Qt.AlignCenter)
        self.cor_label.setStyleSheet(view3Style)
        self.sag_label = QLabel('矢状面')
        self.sag_label.setAlignment(Qt.AlignCenter)
        self.sag_label.setStyleSheet(view3Style)

        self.widgetList = [[self.ax_label, self.plotter.interactor],
                            [self.cor_label, self.sag_label]]
        self.gridLayout = QGridLayout(self)
        for idx, rowWidgets in enumerate(self.widgetList):
            for jdx,columnWidget in enumerate(rowWidgets):
                self.gridLayout.addWidget(columnWidget, idx, jdx)
                self.gridLayout.setColumnStretch(jdx, 1)
            self.gridLayout.setRowStretch(idx, 1)
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.gridLayout.setSpacing(2)

        self.XZ_Canvas = None
        self.XY_Canvas = None
        self.YZ_Canvas = None
        self.isDicomWidgetSet = False
        self.plotterOnly = False

    def setup_DicomWidget(self):
        if self.isDicomWidgetSet:
            return
        self.XZ_Canvas = DicomWidget("XZ")
        self.XY_Canvas = DicomWidget("XY")
        self.YZ_Canvas = DicomWidget("YZ")
        self.gridLayout.replaceWidget(self.ax_label, self.XZ_Canvas)
        self.gridLayout.replaceWidget(self.cor_label, self.XY_Canvas)
        self.gridLayout.replaceWidget(self.sag_label, self.YZ_Canvas)
        self.widgetList[0][0] = self.XZ_Canvas
        self.widgetList[1][0] = self.XY_Canvas
        self.widgetList[1][1] = self.YZ_Canvas
        self.ax_label.setVisible(False)
        self.cor_label.setVisible(False)
        self.sag_label.setVisible(False)
        self.isDicomWidgetSet = True

    def toggleView(self):
        self.plotterOnly = not self.plotterOnly
        if self.plotterOnly:
            for _ in range(self.gridLayout.count()):
                self.gridLayout.itemAt(0).widget().setParent(None)
            for idx, rowWidgets in enumerate(self.widgetList):
                for jdx,columnWidget in enumerate(rowWidgets):
                    self.gridLayout.setColumnStretch(jdx, 0)
                self.gridLayout.setRowStretch(idx, 0)
            self.gridLayout.addWidget(self.plotter.interactor, 0, 0)
        else:
            for idx, rowWidgets in enumerate(self.widgetList):
                for jdx,columnWidget in enumerate(rowWidgets):
                    self.gridLayout.addWidget(columnWidget, idx, jdx)
                    self.gridLayout.setColumnStretch(jdx, 1)
                self.gridLayout.setRowStretch(idx, 1)
