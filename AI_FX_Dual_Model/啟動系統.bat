@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title AI FX Dual-Model Decision Support

echo ==========================================
echo AI FX Dual-Model Decision Support
echo ==========================================
echo Project folder: %CD%
echo.

if not exist "app.py" (
    echo ERROR: app.py is not in this folder.
    echo Please open the AI_FX_Dual_Model folder that contains app.py.
    pause
    exit /b 1
)
if not exist "requirements.txt" (
    echo ERROR: requirements.txt is not in this folder.
    pause
    exit /b 1
)

where py >nul 2>nul
if not errorlevel 1 (
    set "PYTHON=py -3"
) else (
    where python >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON=python"
    ) else (
        echo ERROR: Python 3 was not found. Install Python and enable Add Python to PATH.
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment...
    %PYTHON% -m venv .venv
    if errorlevel 1 (
        echo ERROR: Could not create virtual environment.
        echo Try moving this project to a short English path such as C:\FXProjectDual.
        pause
        exit /b 1
    )
)

echo [2/3] Installing required packages...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Package installation failed. Check internet connection.
    pause
    exit /b 1
)

echo [3/3] Starting web application...
echo Open http://127.0.0.1:5000 in your browser.
".venv\Scripts\python.exe" app.py
echo.
echo Application stopped.
pause
endlocal
