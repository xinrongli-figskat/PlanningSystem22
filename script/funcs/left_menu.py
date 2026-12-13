import datetime

from funcs import qt_objects as QtO, stylesheets

from PyQt5.QtCore import QSize, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QDialog,
    QFrame,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class LeftMenu(QFrame):
    def __init__(self, version):
        super().__init__()

        self.setFixedWidth(90)
        self.setStyleSheet(stylesheets.MenuBackground)

        menuLayout = QtO.new_layout(self, "V", no_spacing=True)

        # Page tabs
        self.pageTabs = QListWidget()
        self.pageTabs.setStyleSheet(stylesheets.MenuSheet)
        self.pageTabs.setFrameShape(QListWidget.NoFrame)
        self.pageTabs.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.pageTabs.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.pageTabs.setWordWrap(True)

        # Add menu items to our list.
        menu_items = ["病例数据", "智能规划", "规划结果"]
        for item in menu_items:
            item = QListWidgetItem(str(item), self.pageTabs)
            item.setSizeHint(QSize(1, 70))
            item.setTextAlignment(Qt.AlignCenter)

        self.infoStrip = InfoStrip(version)

        QtO.add_widgets(menuLayout, [self.pageTabs, self.infoStrip, 20])


class InfoStrip(QWidget):
    openMenuSig = pyqtSignal(bool)

    def __init__(self, version):
        super().__init__()
        self.version = version
        self.setStyleSheet(stylesheets.MenuBackground)
        stripLayout = QtO.new_layout(self, "V")

        self.img_menu_btn = QtO.new_button(">>", self.toggleImgMenu, width=60)
        self.img_menu_btn.setFixedHeight(60)
        self.img_menu_btn.setStyleSheet('''QPushButton{
                                        font-size: 24px;font-weight: bold;}''')
        self.img_menu_open = False
        # Top row
        firstRow = QtO.new_widget()
        firstRowLayout = QtO.new_layout(firstRow, no_spacing=True)

        appVersion = QLabel(version[:-2])
        appVersion.setStyleSheet("color: white; font-weight: bold;")

        infoClick = QtO.new_button("?", self.infoclick, width=30)
        infoClick.setStyleSheet(stylesheets.InfoPush)

        QtO.add_widgets(firstRowLayout, [appVersion, 7, infoClick])

        now = datetime.datetime.now()
        year = str(now.year)
        cc = "©" + " " + year
        ccLabel = QLabel(cc)
        ccLabel.setStyleSheet("color: white; font-weight: bold;")

        QtO.add_widgets(
            stripLayout, [self.img_menu_btn, firstRow, 5, ccLabel], "Center")

    def infoclick(self):
        text = f"""<center>
                    <b>基于CT影像的经皮椎弓根螺钉内固定术智能手术规划系统</b><br><br>
                    <b>Version {self.version[1:]}</b><br><br>
                    北京工业大学 生物力学实验室 研发<br><br>
                    指导老师：杨海胜老师<br><br>
                    作者：刘聿轩<br><br>
                    完成日期：2023年3月15日<br><br>
                    """

        msgBox = QDialog()
        msgBox.setFixedSize(500, 275)
        msgBox.setWindowModality(Qt.NonModal)
        msgLayout = QVBoxLayout()
        msgBox.setWindowTitle("关于系统")
        msgBox.setLayout(msgLayout)

        message = QLabel(text)
        message.setWordWrap(True)
        message.setOpenExternalLinks(True)
        msgLayout.addWidget(message)

        okButton = QPushButton("OK", msgBox)
        okButton.clicked.connect(msgBox.close)

        msgLayout.addWidget(okButton, alignment=Qt.AlignRight)

        msgBox.exec_()

    def toggleImgMenu(self):
        if self.img_menu_open is False:
            self.img_menu_btn.setText('<<')
            self.img_menu_open = True
        else:
            self.img_menu_btn.setText('>>')
            self.img_menu_open = False
        self.openMenuSig.emit(self.img_menu_open)
