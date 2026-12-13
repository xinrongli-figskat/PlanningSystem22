from PyQt5.QtWidgets import (QWidget,
                             QLabel,
                             QTreeView,
                             QPushButton)
from PyQt5.QtCore import Qt, QModelIndex, pyqtSignal
from PyQt5.QtGui import QStandardItemModel, QStandardItem
import pyvista as pv
import numpy as np
from pyvistaqt import QtInteractor
import funcs.qt_objects as QtO
import qtawesome as qta
from funcs.review_inputs import REVIEW_ROOT, list_reviews


class ResultPage(QWidget):
    sendXYCompToViewSignal = pyqtSignal(tuple)

    openReviewSignal = pyqtSignal(str)

    def __init__(self, review_root=REVIEW_ROOT):
        super().__init__()
        self.review_root = review_root
        self.selectedReview = None
        self.setStyleSheet("""
                           QPushButton {min-height:36px;font-size:18px;
                           font-weight:bold;qproperty-iconSize: 36px;}
                          """)
        self.resultDisplayLine = QLabel('暂无结果')
        self.resultDisplayLine.setStyleSheet(
            "font-size:32px;font-weight:bold;")
        self.resultDisplayLine.setAlignment(Qt.AlignCenter)
        self.resultDisplayLine.setWordWrap(True)
        self.chart = None
        self.resultpl = QtInteractor()
        showWidget = QtO.new_widget()
        showLayout = QtO.new_layout(showWidget, "V", margins=0)
        QtO.add_widgets(
            showLayout, [self.resultpl.interactor, self.resultDisplayLine])
        resultListGroup = QtO.new_widget(fixed_width=200)
        resultListGroupLayout = QtO.new_layout(resultListGroup, "V", margins=0)

        self.resultList = ResultList()
        self.resultList.OnResultSelectedSignal.connect(self.showChart)
        self.resultList.OnResultSelectedSignal[bool].connect(self.clearPlotter)
        self.resultList.removeAllChartSignal.connect(self.clearPlotter)
        self.resultList.setDisplayLine.connect(self.resultDisplayLine.setText)

        self.viewResultInImageViewBtn = QPushButton("查看结果")
        self.viewResultInImageViewBtn.setIcon(
            qta.icon('mdi6.video-3d', color='#B4B4B4'))
        self.viewResultInImageViewBtn.clicked.connect(self.showResultInView)
        self.viewResultInImageViewBtn.setEnabled(False)
        self.resultList.setShowResultInImageViewBtnSignal.connect(
            self.setViewResultInImageViewBtnData)
        self.resultList.setShowResultInImageViewBtnSignal[bool].connect(
            self.setViewResultInImageViewBtnState)
        self.resultList.reviewSelected.connect(self.selectReview)
        self.clearBtn = QPushButton("清除规划图表")
        self.clearBtn.setIcon(
            qta.icon('mdi6.trash-can-outline', color='#B4B4B4'))
        self.clearBtn.clicked.connect(self.clearAllResult)
        QtO.add_widgets(resultListGroupLayout, [
                        self.resultList, self.viewResultInImageViewBtn, self.clearBtn])
        hlayout = QtO.new_layout(self, "H")
        QtO.add_widgets(hlayout, [resultListGroup, showWidget])
        self.selectedResultXYComp = None

        self.refreshReviews()

    def refreshReviews(self):
        node = self.resultList.itemModel.item(3)
        node.removeRows(0, node.rowCount())
        if self.selectedReview:
            self.setViewResultInImageViewBtnState(False)
            self.clearPlotter()
        for _, label, path in list_reviews(self.review_root):
            item = QStandardItem(label)
            item.setToolTip(label)
            item.setData(str(path), Qt.UserRole + 3)
            node.appendRow(item)

    def selectReview(self, path, title):
        self.clearPlotter()
        self.selectedResultXYComp = None
        self.selectedReview = path
        self.resultDisplayLine.setText(title)
        self.viewResultInImageViewBtn.setText("查看复核包")
        self.viewResultInImageViewBtn.setEnabled(True)

    def showChart(self, v_chart: pv.Chart2D):
        if self.chart is not None:
            self.resultpl.remove_chart(self.chart)  # Clear Previous Chart
        self.chart = v_chart
        self.resultpl.add_chart(self.chart)

    def addResultChartToList(self, name: str, xycomp: tuple, x_data: np.ndarray, y_data: np.ndarray):
        chart_x = 1
        chart_y = 1
        v_chart = pv.Chart2D(
            size=(chart_x, chart_y), loc=(0, 1-chart_y), x_label="Percent%", y_label="CT value"
        )
        v_chart.line(x_data, y_data)
        v_chart.background_color = (1.0, 1.0, 1.0, 1.0)
        avg = np.mean(y_data, dtype=np.float64)
        if name == 'max':
            self.resultList.addChartDataToMax(v_chart, xycomp, avg)
            return
        if name == 'min':
            self.resultList.addChartDataToMin(v_chart, xycomp, avg)
            return
        self.resultList.addChartDataToNode(name, v_chart, xycomp, avg)

    def showDegAndPoint(self, xycomp: tuple, point: list):
        (x_deg, y_deg) = xycomp
        resultStr = '位于坐标点{0}的最佳置钉角度:矢状位{1}度，轴状位{2}度'.format(
            point, x_deg, y_deg)
        self.resultDisplayLine.setText(resultStr)

    # 在规划视图中显示规划结果
    def showResultInView(self):
        if self.selectedReview:
            self.openReviewSignal.emit(self.selectedReview)
            return
        if self.selectedResultXYComp is None:
            return
        self.sendXYCompToViewSignal.emit(self.selectedResultXYComp)

    def setViewResultInImageViewBtnData(self, state: bool, xycomp):
        self.selectedReview = None
        self.viewResultInImageViewBtn.setText("查看结果")
        self.viewResultInImageViewBtn.setEnabled(state)
        self.selectedResultXYComp = xycomp

    def setViewResultInImageViewBtnState(self, state: bool):
        self.selectedReview = None
        self.viewResultInImageViewBtn.setText("查看结果")
        self.viewResultInImageViewBtn.setEnabled(state)
        self.selectedResultXYComp = None

    def clearAllResult(self):
        self.viewResultInImageViewBtn.setEnabled(False)
        self.setViewResultInImageViewBtnState(False)
        self.resultList.removeAllChartData()

    def clearPlotter(self):
        if self.chart is not None:
            self.resultpl.remove_chart(self.chart)  # Clear Previous Chart
            del self.chart
            self.chart = None
        self.resultDisplayLine.setText('暂无结果')

    def close(self):
        self.resultpl.close()


class ResultList(QTreeView):
    # 重载信号
    OnResultSelectedSignal = pyqtSignal([pv.Chart2D], [bool])
    removeAllChartSignal = pyqtSignal()
    reviewSelected = pyqtSignal(str, str)
    # 重载信号
    setShowResultInImageViewBtnSignal = pyqtSignal([bool, tuple], [bool])
    setDisplayLine = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.itemModel = QStandardItemModel()
        self.itemModel.setHorizontalHeaderLabels(["置钉结果选择"])
        self.setEditTriggers(QTreeView.NoEditTriggers)  # 文本不可编辑
        self.setModel(self.itemModel)
        self.addTopNode()
        self.selectionModel().currentChanged.connect(self.OnClicked)
        self.setStyleSheet("QTreeView::item { height:30px;}")

    def addTopNode(self):
        self.itemModel.setItem(0, 0, QStandardItem("钉道最大值"))
        self.itemModel.setItem(1, 0, QStandardItem("钉道最小值"))
        self.itemModel.setItem(2, 0, QStandardItem("全部规划结果"))
        self.itemModel.setItem(3, 0, QStandardItem("钉道复核记录"))

    def addChartDataToNode(self, name: str, chart: pv.Chart2D, xycomp: tuple, avg: np.float64):
        item = QStandardItem(name)
        item.setData(chart, Qt.UserRole)
        item.setData(xycomp, Qt.UserRole+1)
        item.setData(avg, Qt.UserRole+2)
        self.itemModel.item(2, 0).appendRow(item)  # 添加到全部规划结果节点下

    def addChartDataToMax(self, chart: pv.Chart2D, xycomp: tuple, avg: np.float64):
        self.itemModel.item(0, 0).setData(chart, Qt.UserRole)
        self.itemModel.item(0, 0).setData(xycomp, Qt.UserRole+1)
        self.itemModel.item(0, 0).setData(avg, Qt.UserRole+2)

    def addChartDataToMin(self, chart: pv.Chart2D, xycomp: tuple, avg: np.float64):
        self.itemModel.item(1, 0).setData(chart, Qt.UserRole)
        self.itemModel.item(1, 0).setData(xycomp, Qt.UserRole+1)
        self.itemModel.item(1, 0).setData(avg, Qt.UserRole+2)

    def removeAllChartData(self):
        # 清除最大/最小结果
        self.itemModel.item(0, 0).setData(None, Qt.UserRole)
        self.itemModel.item(0, 0).setData(None, Qt.UserRole+1)
        self.itemModel.item(1, 0).setData(None, Qt.UserRole)
        self.itemModel.item(1, 0).setData(None, Qt.UserRole+1)
        # 清除全部规划结果
        rowCount = self.itemModel.item(2, 0).rowCount()
        self.itemModel.item(2, 0).removeRows(0, rowCount)
        self.removeAllChartSignal.emit()

    def OnClicked(self, index: QModelIndex, previous=None):
        if not index.isValid():
            self.setShowResultInImageViewBtnSignal[bool].emit(False)
            return
        item = self.itemModel.itemFromIndex(index)
        path = item.data(Qt.UserRole + 3)
        if path:
            self.reviewSelected.emit(path, item.text())
            return
        chart = item.data(Qt.UserRole)
        if chart is None:
            # Disable Btn
            self.setShowResultInImageViewBtnSignal[bool].emit(False)
            # To ClearPlotter
            self.OnResultSelectedSignal[bool].emit(False)
            return
        xycomp = self.itemModel.itemFromIndex(index).data(Qt.UserRole+1)
        avg = self.itemModel.itemFromIndex(index).data(Qt.UserRole+2)
        # Set DisplayLine
        self.setDisplayLine.emit("平均骨密度：{0}".format(avg))
        # Enable Btn and Set Data
        self.setShowResultInImageViewBtnSignal.emit(True, xycomp)
        # Show Chart
        self.OnResultSelectedSignal.emit(chart)
