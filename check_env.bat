@echo off
rem Environment self-check. Writes result\env_report.txt
setlocal
cd /d "%~dp0"
set "PYTHONPATH="
set "PYTHONHOME="
"runtime\python.exe" "script\tools\check_env.py"
echo.
pause
endlocal
