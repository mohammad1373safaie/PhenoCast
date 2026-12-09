@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"

cd /d "%~dp0\.."

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Run scripts\setup_windows.bat first.
    exit /b 1
)

echo [INFO] Running isolated startup diagnostics (no package reinstall)...
".venv\Scripts\python.exe" scripts\diagnose_launch.py --log PhenoStress_startup.log
set "EXIT_CODE=%ERRORLEVEL%"
if %EXIT_CODE% NEQ 0 (
    echo [ERROR] Startup diagnostics failed with exit code %EXIT_CODE%.
    echo [ERROR] Inspect PhenoStress_startup.log before proceeding.
    exit /b %EXIT_CODE%
)

echo [INFO] Launching PhenoStress synthetic reference run...
".venv\Scripts\python.exe" -m phenostress.cli run-synthetic --config configs\default_synthetic_config.json --scenario small --workspace workspace
set "EXIT_CODE=%ERRORLEVEL%"
if %EXIT_CODE% NEQ 0 (
    echo [ERROR] PhenoStress exited with non-zero code: %EXIT_CODE%
    exit /b %EXIT_CODE%
)

echo [SUCCESS] Launch finished cleanly.
exit /b 0
