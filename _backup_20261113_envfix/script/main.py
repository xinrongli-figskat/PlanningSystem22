print("THIS IS MY MODIFIED MAIN.PY")
from funcs.mainWindow import MainWindow
import sys
from PyQt5.QtWidgets import QApplication,QSplashScreen
from PyQt5.QtCore import QCoreApplication, Qt
from PyQt5.QtGui import QIcon,QPixmap
import qdarktheme

qdarktheme.enable_hi_dpi()
# QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
app = QApplication(sys.argv)
splash = QSplashScreen(QPixmap('./icon/splash.png'))
splash.show()
qdarktheme.setup_theme("dark")
app.setAttribute(Qt.AA_DontCreateNativeWidgetSiblings)
app.setWindowIcon(QIcon('./icon/BJUT.png'))
main_app = MainWindow()
splash.finish(main_app)  # 隐藏启动界面
splash.deleteLater()
sys.exit(app.exec_())
