@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"

cd /d "%~dp0\.."

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Run scripts\setup_windows.bat first.
    exit /b 1
)

echo [INFO] Running pre-build isolated diagnostics...
".venv\Scripts\python.exe" scripts\diagnose_launch.py --log PhenoStress_startup.log
set "EXIT_CODE=%ERRORLEVEL%"
if %EXIT_CODE% NEQ 0 (
    echo [ERROR] Pre-build diagnostics failed with exit code %EXIT_CODE%. See PhenoStress_startup.log.
    exit /b %EXIT_CODE%
)

echo [INFO] Building PyInstaller onedir bundle on target Windows machine...
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean --onedir --name PhenoStress --paths src src\phenostress\cli.py
set "EXIT_CODE=%ERRORLEVEL%"
if %EXIT_CODE% NEQ 0 (
    echo [ERROR] PyInstaller build failed with exit code %EXIT_CODE%.
    exit /b %EXIT_CODE%
)

echo [SUCCESS] Build artifact written to dist\PhenoStress\PhenoStress.exe
echo [NOTE] Test on a clean Windows machine without Python and in a Persian/space path (WIN01/WIN02).
exit /b 0
