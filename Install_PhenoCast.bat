@echo off
setlocal EnableDelayedExpansion
title PhenoCast Auto-Installer & Launcher
cd /d "%~dp0"

echo ============================================================
echo   PhenoCast -- Automatic Setup ^& Launcher (Windows)
echo   Digital Phenotyping ^& Psychological Forecasting
echo ============================================================
echo.

REM ------------------------------------------------------------
REM 1. Check if existing .venv already works
REM ------------------------------------------------------------
if exist ".venv\Scripts\python.exe" (
    echo [OK] Existing virtual environment found (.venv).
    goto :check_deps
)

REM ------------------------------------------------------------
REM 2. Find an installed Python 3.10+ interpreter
REM ------------------------------------------------------------
set "PY_CMD="

for %%P in ("py -3.11" "py -3.12" "py -3.10" "python") do (
    %%~P -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if !errorlevel! equ 0 (
        set "PY_CMD=%%~P"
        goto :python_found
    )
)

if exist "%LocalAppData%\Programs\Python\Python311\python.exe" (
    set "PY_CMD="%LocalAppData%\Programs\Python\Python311\python.exe""
    goto :python_found
)

REM ------------------------------------------------------------
REM 3. Python 3.10+ not found -> Auto-install Python 3.11
REM ------------------------------------------------------------
echo [INFO] Python 3.10+ was not found on this system.
echo [INFO] Attempting automatic installation of Python 3.11...
echo.

where winget >nul 2>&1
if %errorlevel% equ 0 (
    echo [INFO] Installing Python 3.11 via Windows winget...
    winget install -e --id Python.Python.3.11 --scope user --accept-package-agreements --accept-source-agreements
) else (
    echo [INFO] winget not available. Downloading official Python 3.11.9 installer...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe' -OutFile '%TEMP%\python-3.11.9-amd64.exe'"
    if exist "%TEMP%\python-3.11.9-amd64.exe" (
        echo [INFO] Running silent Python 3.11.9 installation (this may take 1-2 minutes)...
        "%TEMP%\python-3.11.9-amd64.exe" /quiet InstallAllUsers=0 PrependPath=1 Include_test=0
        del "%TEMP%\python-3.11.9-amd64.exe" >nul 2>&1
    )
)

REM Locate newly installed Python 3.11
if exist "%LocalAppData%\Programs\Python\Python311\python.exe" (
    set "PY_CMD="%LocalAppData%\Programs\Python\Python311\python.exe""
    goto :python_found
)

py -3.11 -c "import sys" >nul 2>&1
if %errorlevel% equ 0 (
    set "PY_CMD=py -3.11"
    goto :python_found
)

echo.
echo [ERROR] Automatic Python installation could not be verified.
echo Please install Python 3.11 manually from https://www.python.org/downloads/
echo (Check "Add Python to PATH" during installation) and run this script again.
pause
exit /b 1

:python_found
echo [OK] Using Python interpreter: %PY_CMD%
echo [INFO] Creating isolated virtual environment (.venv)...
%PY_CMD% -m venv .venv
if %errorlevel% neq 0 (
    echo [ERROR] Failed to create .venv virtual environment.
    pause
    exit /b 1
)

:check_deps
if not exist ".venv\.phenocast_deps_installed" (
    echo [INFO] Upgrading pip and installing PhenoCast dependencies (first run only)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo [ERROR] Dependency installation failed. Check your internet connection and retry.
        pause
        exit /b 1
    )
    if exist "pyproject.toml" (
        ".venv\Scripts\python.exe" -m pip install -e . --no-deps >nul 2>&1
    )
    echo installed > ".venv\.phenocast_deps_installed"
    echo [OK] All dependencies installed successfully!
)

echo.
echo [OK] Launching PhenoCast...
".venv\Scripts\python.exe" run_phenocast.py
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] PhenoCast exited with an error.
    pause
)
endlocal
