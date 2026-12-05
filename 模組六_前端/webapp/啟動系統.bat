@echo off
title Cardiac MRI Webapp
cd /d "%~dp0"

rem Use the virtual environment in the package root (.venv). Do NOT fall back to global python:
rem the global python has no scipy/torch, so U-Net and the 17-segment analysis would fail.
set "PY=%~dp0..\..\.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo [ERROR] Project virtual environment not found:
    echo   %PY%
    echo Run the root-folder script to rebuild it, then try again.
    pause
    exit /b 1
)

echo ============================================================
echo   Cardiac MRI Webapp  (project .venv)
echo ============================================================
echo.
"%PY%" -c "import flask, numpy, nibabel, scipy, torch, fpdf" >nul 2>nul
if errorlevel 1 (
    echo [ERROR] A required package is missing in .venv ^(flask / numpy / nibabel / scipy / torch / fpdf2^).
    echo Rebuild the environment, then try again.
    pause
    exit /b 1
)

echo   The browser will open in 3 seconds.
echo   Press Ctrl + C in this window to stop the server.
echo.

start "" /b cmd /c "timeout /t 3 /nobreak >nul & start "" http://127.0.0.1:5000"

"%PY%" app.py

echo.
echo   Server stopped.
pause
