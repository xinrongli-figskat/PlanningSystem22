@echo off
rem PlanningSystem22 launcher. Always uses the bundled Python 3.9 in runtime\
rem and the folder this file lives in (no hard-coded path).
setlocal
cd /d "%~dp0"
set "PYTHONPATH="
set "PYTHONHOME="
if not exist "runtime\python.exe" (
    echo [ERROR] runtime\python.exe not found next to start.bat
    pause
    exit /b 1
)
"runtime\python.exe" "script\main.py" %*
if errorlevel 1 (
    echo.
    echo [start.bat] The program exited with an error. See the messages above.
    pause
)
endlocal
