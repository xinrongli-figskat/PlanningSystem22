# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# [env-fix 2026-11-13] 运行环境自检与路径设置
# 本项目的第三方库（site-packages）是为 Python 3.9 编译的，只能用自带的
# runtime\python.exe 运行。用其他版本的 Python 启动会出现 numpy / PyQt5 等
# “版本不兼容 / DLL load failed”之类的报错，所以这里提前给出明确提示。
# 同时把 script 和 site-packages 放到 sys.path 最前面，并切换到项目根目录，
# 这样无论从哪里启动（start.bat、AAA.exe、IDE），用到的都是同一套库。
# ---------------------------------------------------------------------------
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if sys.version_info[:2] != (3, 9):
    sys.stderr.write(
        '\n[PlanningSystem22] 当前解释器是 Python %d.%d：%s\n'
        '本项目只能用自带的 Python 3.9 运行。请双击项目根目录下的 start.bat，\n'
        '或在命令行里用 py39.bat 代替 python，例如：py39 script\\main.py\n\n'
        % (sys.version_info[0], sys.version_info[1], sys.executable))
    sys.exit(1)
for _p in (os.path.join(_ROOT, 'site-packages'), os.path.join(_ROOT, 'script')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.chdir(_ROOT)
_qt_plugins = os.path.join(_ROOT, 'site-packages', 'PyQt5', 'Qt5', 'plugins')
if os.path.isdir(_qt_plugins):
    os.environ.setdefault('QT_QPA_PLATFORM_PLUGIN_PATH', os.path.join(_qt_plugins, 'platforms'))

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
if sys.argv[1:2] == ["--verify-optimization"]:
    from tests.verify_optimization_gui import schedule_check
    schedule_check(main_app)
sys.exit(app.exec_())
