from PyQt5.QtCore import Qt, QEvent, pyqtSignal, QPoint
from PyQt5.QtWidgets import (
    QMainWindow, QAction, QToolBar
)
from PyQt5.QtGui import QCursor, QMouseEvent, QEnterEvent
import qtawesome as qta
from funcs import qt_objects as QtO
from funcs.left_menu import LeftMenu
from funcs.data_load_page import DataLoadPage
from funcs.review_inputs import REVIEW_ROOT
from funcs.result_page import ResultPage
from funcs.optimization_panel import OptimizationPanel
from funcs.imageView_page import ImageViewPage
from funcs.titleBarWidget import QCustomTitleBar


class MainWindow(QMainWindow):
    signal_close = pyqtSignal()

    def __init__(self, parent=None, review_root=REVIEW_ROOT):
        super().__init__(parent)
        self.setWindowTitle('北京工业大学生物力学实验室\n基于生物力学稳定性评估的椎弓根螺钉智能辅助规划系统')
        self.setStyleSheet('QMainWindow{Background-color:#07a3d1}')
        # self.setContentsMargins(1, 32, 1, 1)
        self.resize(1280, 800)
        self.setWindowState(Qt.WindowMaximized)
        self.page1 = DataLoadPage()
        self.page2 = ImageViewPage(review_root)
        # 连接 page1 和 page2
        self.page1.dicomLoadedSignal.connect(self.page2.loadCTtoView)
        self.page1.modelLoadedSignal.connect(self.page2.loadModeltoView)
        self.page1.pickleLoadedSignal.connect(
            self.page2.loadArchivePickletoView)
        self.signal_close.connect(self.page2.close)
        self.page3 = ResultPage(review_root)
        self.page2.reviewPanel.recordsChanged.connect(self.page3.refreshReviews)
        self.page3.openReviewSignal.connect(self.openReview)
        self.page2.sendChartDataSignal.connect(self.page3.addResultChartToList)
        self.page2.showDegAndPointSignal.connect(self.page3.showDegAndPoint)
        self.page3.sendXYCompToViewSignal.connect(self.switchToPage2)
        self.page3.sendXYCompToViewSignal.connect(
            self.page2.showSingleResultInView)
        self.signal_close.connect(self.page3.close)
        self.pageStack = QtO.new_stacked([self.page1, self.page2, self.page3])
        # Connect sour left menu to our pages.
        self.leftMenu = LeftMenu('v1.0.0')
        self.leftMenu.pageTabs.currentRowChanged.connect(
            self.pageStack.setCurrentIndex)
        self.leftMenu.pageTabs.currentRowChanged.connect(self.navigationChanged)
        self.leftMenu.pageTabs.setCurrentRow(0)
        self.leftMenu.infoStrip.openMenuSig.connect(self.page2.switchImgMenu)
        self.centerWidget = QtO.new_widget()
        self.setCentralWidget(self.centerWidget)
        self.centralLayout = QtO.new_layout(
            self.centerWidget, "H", no_spacing=True)
        QtO.add_widgets(self.centralLayout, [self.leftMenu, self.pageStack])
        self.optimization = OptimizationPanel(self)
        self.setup_MenuBar_ToolBar()
        titleBar = QCustomTitleBar(self)
        self.titleBarHeight = titleBar.DEFAULT_TITILE_BAR_HEIGHT
        self.m_flag = False
        self.setMouseTracking(True)
        self._move_drag = False
        self._corner_drag = False
        self._bottom_drag = False
        self._right_drag = False
        self.centralWidget().installEventFilter(self)  # 为中央Widget安装Eventfilter
        self.show()  # QT MainWindow show

    def eventFilter(self, obj, event):
        # 事件过滤器,用于解决鼠标进入其它控件后还原为标准鼠标样式
        if isinstance(event, QEnterEvent):
            self.setCursor(Qt.ArrowCursor)
        return super().eventFilter(obj, event)  # 注意 ,MyWindow是所在类的名称

    def mousePressEvent(self, event: QMouseEvent):
        # 重写鼠标点击的事件
        if (event.button() == Qt.LeftButton) and (event.pos() in self._corner_rect):
            # 鼠标左键点击右下角边界区域
            self._corner_drag = True
            event.accept()
        elif (event.button() == Qt.LeftButton) and (event.pos() in self._right_rect):
            # 鼠标左键点击右侧边界区域
            self._right_drag = True
            event.accept()
        elif (event.button() == Qt.LeftButton) and (event.pos() in self._bottom_rect):
            # 鼠标左键点击下侧边界区域
            self._bottom_drag = True
            event.accept()
        elif (event.button() == Qt.LeftButton) and (event.y() < self.titleBarHeight):
            if not self.isMaximized():
                # 鼠标左键点击标题栏区域
                self._move_drag = True
                self.move_DragPosition = event.globalPos() - self.pos()
            event.accept()

    def mouseMoveEvent(self, mouse_event: QMouseEvent):
        # 判断鼠标位置切换鼠标手势
        if mouse_event.pos() in self._corner_rect:
            self.setCursor(Qt.SizeFDiagCursor)
        elif mouse_event.pos() in self._bottom_rect:
            self.setCursor(Qt.SizeVerCursor)
        elif mouse_event.pos() in self._right_rect:
            self.setCursor(Qt.SizeHorCursor)

        # 当鼠标左键点击不放及满足点击区域的要求后，分别实现不同的窗口调整
        # 没有定义左方和上方相关的5个方向，主要是因为实现起来不难，但是效果很差，拖放的时候窗口闪烁，再研究研究是否有更好的实现
        if Qt.LeftButton and self._right_drag:
            # 右侧调整窗口宽度
            self.resize(mouse_event.pos().x(), self.height())
            mouse_event.accept()
        elif Qt.LeftButton and self._bottom_drag:
            # 下侧调整窗口高度
            self.resize(self.width(), mouse_event.pos().y())
            mouse_event.accept()
        elif Qt.LeftButton and self._corner_drag:
            #  由于我窗口设置了圆角,这个调整大小相当于没有用了
            # 右下角同时调整高度和宽度
            self.resize(mouse_event.pos().x(), mouse_event.pos().y())
            mouse_event.accept()
        elif Qt.LeftButton and self._move_drag:
            # 标题栏拖放窗口位置
            self.move(mouse_event.globalPos() - self.move_DragPosition)
            mouse_event.accept()

    def mouseReleaseEvent(self, mouse_event: QMouseEvent):
        self.m_flag = False
        self.setCursor(QCursor(Qt.ArrowCursor))
        # 鼠标释放后，各扳机复位
        self._move_drag = False
        self._corner_drag = False
        self._bottom_drag = False
        self._right_drag = False

    def resizeEvent(self, QResizeEvent):
        # 自定义窗口调整大小事件
        # 改变窗口大小的三个坐标范围
        self._right_rect = [QPoint(x, y) for x in range(self.width() - 2, self.width() + 1)
                            for y in range(1, self.height() - 2)]
        self._bottom_rect = [QPoint(x, y) for x in range(1, self.width() - 2)
                             for y in range(self.height() - 2, self.height() + 1)]
        self._corner_rect = [QPoint(x, y) for x in range(self.width() - 2, self.width() + 1)
                             for y in range(self.height() - 2, self.height() + 1)]

    def setup_MenuBar_ToolBar(self):
        # 数据文件菜单
        mainMenu = self.menuBar()
        mainMenu.setVisible(False)
        fileMenu = mainMenu.addMenu('文件(File)')
        fileIcon = qta.icon('mdi6.folder-open')
        readCTButton = QAction(fileIcon, '读取原始CT数据', self)
        readCTButton.setShortcut('Ctrl+O')
        # readCTButton.triggered.connect(self.readCT)
        exitIcon = qta.icon('mdi6.exit-to-app')
        exitButton = QAction(exitIcon, '退出', self)
        exitButton.setShortcut('Ctrl+Q')
        exitButton.triggered.connect(self.close)
        fileMenu.addAction(readCTButton)
        fileMenu.addAction(exitButton)

        self.tool_bar = self.addToolBar('File')
        self.tool_bar.setVisible(False)
        self.tool_bar.setFixedHeight(50)
        self.tool_bar.addAction(readCTButton)
        self.tool_bar.addAction(exitButton)

        # 置钉菜单
        screw_in_Icon = qta.icon('mdi6.screw-flat-top')
        screw_out_Icon = qta.icon('mdi6.screw-flat-top', 'fa5s.ban',
                                  options=[{'scale_factor': 1},
                                           {'color': 'red'}])
        screwMenu = mainMenu.addMenu('置钉(Screw)')
        screw_in_Button = QAction(screw_in_Icon, '自动入钉', self)
        # screw_in_Button.triggered.connect(self.screw_in)
        screw_out_Button = QAction(screw_out_Icon, '自动拔钉', self)
        # screw_out_Button.triggered.connect(self.screw_out)
        # eyeIcon = qta.icon('mdi6.eye')
        # screw_show_Button = QAction(eyeIcon, '切换螺钉显示状态', self)
        # screw_show_Button.triggered.connect(self.showHideScrewInMenu)
        sliderIcon = qta.icon('ph.sliders-horizontal-fill')
        screw_slider_Button = QAction(sliderIcon, '切换滑动条显示状态', self)
        # screw_slider_Button.triggered.connect(self.showHideSliders)
        screwMenu.addAction(screw_in_Button)
        screwMenu.addAction(screw_out_Button)
        # screwMenu.addAction(screw_show_Button)
        screwMenu.addAction(screw_slider_Button)

        screwToolBar = QToolBar("Screw", self)
        screwToolBar.setFixedHeight(50)
        screwToolBar.setVisible(False)
        self.addToolBar(screwToolBar)
        screwToolBar.addAction(screw_in_Button)
        screwToolBar.addAction(screw_out_Button)
        # screwToolBar.addAction(screw_show_Button)
        screwToolBar.addAction(screw_slider_Button)

        # 结果菜单
        resultMenu = mainMenu.addMenu('结果(Result)')
        computeIcon = qta.icon('mdi.expansion-card')
        compute_result_action = QAction(computeIcon, '计算结果', self)
        # compute_result_action.triggered.connect(self.computeResult)

        clearIcon = qta.icon('mdi.expansion-card', 'fa5s.ban',
                             options=[{'scale_factor': 1},
                                      {'color': 'red'}])
        clear_result_action = QAction(clearIcon, '清除结果', self)
        # clear_result_action.triggered.connect(self.clearResult)

        show_adjust_slice_action = QAction('调整图像层', self)
        # show_adjust_slice_action.triggered.connect(self.showAdjustSlice)

        resultMenu.addAction(compute_result_action)
        resultMenu.addAction(clear_result_action)
        # resultMenu.addAction(show_adjust_slice_action)

        resultToolBar = QToolBar("Result", self)
        resultToolBar.setVisible(False)
        resultToolBar.setFixedHeight(50)
        self.addToolBar(resultToolBar)
        resultToolBar.addAction(compute_result_action)
        resultToolBar.addAction(clear_result_action)

        # 自动化菜单
        autoMenu = mainMenu.addMenu('自动化(Auto)')
        autoIcon = qta.icon('fa.android')
        screw_automation_action = QAction(autoIcon, '自动置钉', self)
        # screw_automation_action.triggered.connect(self.automationScrew)
        autoMenu.addAction(screw_automation_action)

        autoToolBar = QToolBar("Automation", self)
        autoToolBar.setVisible(False)
        autoToolBar.setFixedHeight(50)
        self.addToolBar(autoToolBar)
        autoToolBar.addAction(screw_automation_action)

        testIcon = qta.icon('msc.debug')
        test_action = QAction(testIcon, '测试', self)
        # test_action.triggered.connect(self.page2.test)
        autoMenu.addAction(test_action)
        autoToolBar.addAction(test_action)

    def navigationChanged(self, row):
        if row != 1:
            self.page2.returnToPlanning()
        if row == 2:
            self.page3.refreshReviews()

    def openReview(self, path):
        self.switchToPage2()
        self.page2.openReviewRecord(path)

    def switchToPage2(self):
        self.leftMenu.pageTabs.setCurrentRow(1)

    def closeEvent(self, event: QEvent) -> None:
        """Manage the close event."""
        if self.optimization.job:
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.information(self, "轨迹优化", "优化正在运行，请在完成后关闭。")
            event.ignore()
            return
        if self.page2.reviewPanel.job:
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.information(self, "钉道复核", "当前复核任务正在写入，请在完成后关闭。")
            event.ignore()
            return
        self.signal_close.emit()
