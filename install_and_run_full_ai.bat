@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Please run build_exe.bat once first to initialize .venv.
    pause
    exit /b 1
)
echo [1/2] Installing MONAI and TotalSegmentator into .venv (may take several minutes)...
".venv\Scripts\python.exe" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --prefer-binary monai TotalSegmentator
echo [2/2] Starting Med-Harness Workstation from .venv ...
".venv\Scripts\python.exe" -m med_harness.cli web
