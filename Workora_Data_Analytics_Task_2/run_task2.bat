@echo off
setlocal
cd /d "%~dp0"
echo ================================================
echo Workora Data Analytics - Task 2: Churn Analysis
echo ================================================
if not exist ".venv\Scripts\python.exe" (
    echo Creating project virtual environment...
    py -m venv .venv
    if errorlevel 1 goto error
)
echo Installing required Python packages...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto error
echo Running churn analysis and generating PDF report...
".venv\Scripts\python.exe" run_analysis.py
if errorlevel 1 goto error
echo.
echo SUCCESS. Open outputs\Workora_Task_2_Customer_Churn_Analytics_Report.pdf
echo.
pause
exit /b 0
:error
echo.
echo The run did not complete. Read the error printed above.
pause
exit /b 1
