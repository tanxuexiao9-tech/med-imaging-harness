@echo off
cd /d "%~dp0"

echo [0/5] Stopping old med-harness.exe and clearing build cache...
taskkill /F /IM med-harness.exe >nul 2>nul
if exist "build" rmdir /s /q "build"
if exist "dist\med-harness.exe" del /f /q "dist\med-harness.exe"

set "PY_CMD="
where python >nul 2>nul && set "PY_CMD=python"
if not defined PY_CMD (
    where py >nul 2>nul && set "PY_CMD=py -3"
)
if not defined PY_CMD (
    echo [ERROR] Python 3.10+ not found in PATH.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/5] Creating isolated .venv ...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
)

set "VENV_PY=.venv\Scripts\python.exe"

echo [2/5] Installing core dependencies, PyInstaller and pywebview...
"%VENV_PY%" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --prefer-binary --upgrade -e . pyinstaller pywebview
if errorlevel 1 (
    echo [ERROR] pip install failed.
    pause
    exit /b 1
)

echo [3/5] Installing native medical imaging libs (SimpleITK, OpenSlide)...
"%VENV_PY%" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --prefer-binary SimpleITK openslide-python openslide-bin
if errorlevel 1 (
    echo [WARN] Some optional native libs did not match current Python wheel, fallback engine remains active.
)

echo [4/5] Clean-compiling standalone dist\med-harness.exe (Med-Harness Workstation)...
"%VENV_PY%" -m PyInstaller --clean --noconfirm med-harness.spec
if errorlevel 1 (
    echo [ERROR] PyInstaller build failed.
    pause
    exit /b 1
)

echo [5/5] Verifying and launching latest dist\med-harness.exe ...
if not exist "dist\med-harness.exe" (
    echo [ERROR] dist\med-harness.exe was not created.
    pause
    exit /b 1
)

echo.
echo [SUCCESS] Med-Harness Workstation ready! Launching now...
start "" "dist\med-harness.exe"
