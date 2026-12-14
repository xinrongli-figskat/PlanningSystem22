from PyQt5.QtWidgets import (QWidget,
                             QLabel,
                             QTreeView,
                             QPushButton, QVBoxLayout, QScrollArea)
from PyQt5.QtCore import Qt, QModelIndex, pyqtSignal
from PyQt5.QtGui import QStandardItemModel, QStandardItem
import pyvista as pv
import numpy as np
from pyvistaqt import QtInteractor
import funcs.qt_objects as QtO
import qtawesome as qta
from funcs.review_inputs import REVIEW_ROOT, list_reviews


def _risk(value):
    return "未评分" if value is None else f"{value:.2%}"


class RiskCard(QWidget):
    """Shared by planning and results. The optimization session owns both cards."""

    def __init__(self):
        super().__init__()
        box = QVBoxLayout(self)
        box.setSpacing(10)
        title = QLabel("风险优化对比")
        title.setStyleSheet("font-size:20px;font-weight:bold")
        self.notice = QLabel()
        self.notice.setStyleSheet("color:#ffca65;font-weight:bold")
        self.risks = QLabel()
        self.risks.setStyleSheet("font-size:19px;font-weight:bold")
        self.details = QLabel()
        self.apply = QPushButton("一键应用优化方案")
        self.restore = QPushButton("恢复经验方案")
        self.navigate = QPushButton()
        for item in (title, self.notice, self.risks, self.details,
                     self.apply, self.restore, self.navigate):
            if isinstance(item, QLabel):
                item.setWordWrap(True)
                item.setTextFormat(Qt.PlainText)
            box.addWidget(item)
        box.addStretch()
        self.hide()

    def present(self, result, synthetic, applied):
        p, q = result.empirical, result.selected
        status = {"grid_selected": "已应用" if applied else "方案预览",
                  "no_improvement": "无改善，保留经验方案",
                  "no_safe_candidate": "没有通过硬约束的候选",
                  "no_scorable_candidate": "通过硬约束的候选均无法评分"}[result.status]
        tag = "合成体模 · " if synthetic else ""
        tag += "未训练占位模型 · " if result.is_placeholder else ""
        self.notice.setText(tag + "仅供研究\n" + result.model_version)
        self.risks.setText(f"{_risk(p.risk)}   →   {_risk(result.risk_optimized) if q else '无方案'}")
        state = {"pass": "通过", "flagged": "未通过", "indeterminate": "无法判定"}
        base = "经验（黄）" if result.status == "grid_selected" and not applied else "经验"
        lines = [f"{p.plan.level}  {p.plan.side}   ·   {status}",
                 base + "  " + state[p.geometry_status] + "  " + ", ".join(p.violations),
                 f"原规格  Ø {p.plan.outer_diameter:.2f} × {p.plan.length:.2f} mm"]
        if p.risk_error:
            lines.append(p.risk_error)
        if p.geometry_status == "indeterminate":
            lines.append(p.qc_flags)
        if q:
            label = "优化（绿）" if q is not p else "保留经验"
            lines.append(f"{label}  {state[q.geometry_status]}")
            change = result.risk_reduction_absolute
            relative = result.risk_reduction_relative
            lines.extend(["", "绝对降幅   " + (f"{100*change:+.3f} 个百分点" if change is not None else "—"),
                          "相对降幅   " + (f"{relative:+.2%}" if relative is not None else "—"),
                          f"入点偏移   {result.entry_offset_mm:.2f} mm",
                          "LPS  (" + ", ".join(f"{n:+.2f}" for n in result.entry_offset_vector_mm) + ") mm",
                          f"内倾 Δθy   {result.delta_theta_y_deg:+.2f}°",
                          f"头尾 Δθx   {result.delta_theta_x_deg:+.2f}°",
                          f"选用规格   Ø {q.plan.outer_diameter:g} × {q.plan.length:.2f} mm"])
        if q and q.qc_flags:
            lines.append(q.qc_flags)
        if result.status == "no_improvement":
            best = result.grid_best
            lines.append(f"网格最优 {_risk(best.risk)}，降幅 {100*(p.risk-best.risk):+.3f} 个百分点")
        c = result.counts
        lines.extend(["", f"候选 {c.total}   通过 {c.safe}   评分 {c.scored}"])
        if c.score_errors:
            lines.append(next(iter(c.score_errors)))
        if result.status == "grid_selected":
            lines.append("绿色外径包络为参数化示意模型")
            if result.is_placeholder and not synthetic:
                lines.append("占位模型仅允许在体模上应用")
        self.details.setText("\n".join(lines))
        self.apply.setVisible(not applied and result.status == "grid_selected")
        self.apply.setEnabled(q is not None and q.geometry_status == "pass" and
                              (synthetic or not result.is_placeholder))
        self.restore.setVisible(applied)
        self.show()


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
        self.riskCard = RiskCard()
        self.riskCard.navigate.setText("返回三维对比")
        self.riskPane = QScrollArea()
        self.riskPane.setWidgetResizable(True)
        self.riskPane.setFixedWidth(344)
        self.riskPane.setWidget(self.riskCard)
        self.riskPane.hide()
        hlayout.addWidget(self.riskPane)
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
