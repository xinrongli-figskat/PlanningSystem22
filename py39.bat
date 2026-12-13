@echo off
rem Run the bundled Python 3.9 with any arguments, from any folder.
rem   py39 -m tests.run_tests
rem   py39 -m planning.regression --pkl case.pkl --entry 1 2 3 --out result\phase0\case01
rem   py39 script\main.py
setlocal
set "PYTHONPATH="
set "PYTHONHOME="
"%~dp0runtime\python.exe" %*
endlocal & exit /b %ERRORLEVEL%
