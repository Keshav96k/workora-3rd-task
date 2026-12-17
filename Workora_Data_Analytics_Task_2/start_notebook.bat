@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run run_task2.bat first to create the environment and install packages.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m notebook notebooks\churn_analysis_completed.ipynb
