@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"

echo ============================================================
echo   PhenoStress Windows Setup (Virtual Environment + Packages)
echo ============================================================

cd /d "%~dp0\.."

where python >nul 2>&1
set "EXIT_CODE=%ERRORLEVEL%"
if %EXIT_CODE% NEQ 0 (
    echo [ERROR] Python 3.11+ was not found in PATH.
    exit /b %EXIT_CODE%
)

if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Creating isolated virtual environment in .venv ...
    python -m venv .venv
    set "EXIT_CODE=%ERRORLEVEL%"
    if %EXIT_CODE% NEQ 0 (
        echo [ERROR] Failed to create virtual environment. Exit code: %EXIT_CODE%
        exit /b %EXIT_CODE%
    )
)

echo [INFO] Upgrading pip inside .venv ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
set "EXIT_CODE=%ERRORLEVEL%"
if %EXIT_CODE% NEQ 0 (
    echo [ERROR] pip upgrade failed. Exit code: %EXIT_CODE%
    exit /b %EXIT_CODE%
)

echo [INFO] Installing locked requirements from requirements.txt ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
set "EXIT_CODE=%ERRORLEVEL%"
if %EXIT_CODE% NEQ 0 (
    echo [ERROR] Dependency installation failed. Exit code: %EXIT_CODE%
    exit /b %EXIT_CODE%
)

echo [INFO] Installing PhenoStress package in editable mode ...
".venv\Scripts\python.exe" -m pip install --no-build-isolation --no-deps -e .
set "EXIT_CODE=%ERRORLEVEL%"
if %EXIT_CODE% NEQ 0 (
    echo [ERROR] Editable install failed. Exit code: %EXIT_CODE%
    exit /b %EXIT_CODE%
)

echo [INFO] Running initial startup diagnostics ...
".venv\Scripts\python.exe" scripts\diagnose_launch.py --log PhenoStress_startup.log
set "EXIT_CODE=%ERRORLEVEL%"
if %EXIT_CODE% NEQ 0 (
    echo [ERROR] Startup diagnostics detected a problem. See PhenoStress_startup.log. Exit code: %EXIT_CODE%
    exit /b %EXIT_CODE%
)

echo [SUCCESS] Setup completed cleanly.
exit /b 0
