@echo off
cd /d "D:\bone displantSys backup\PlanningSystem22-update\PlanningSystem22"
set PYTHONPATH=%CD%\script;%CD%\site-packages
.\runtime\python.exe script\main.py