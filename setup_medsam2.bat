@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo   Med-Harness: Zero-Compile MedSAM2 Setup (No Git / No MSVC)
echo ============================================================
echo.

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
    ".venv\Scripts\python.exe" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --prefer-binary -e . pywebview
)

set "VENV_PY=.venv\Scripts\python.exe"
set "PIP_MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple"

echo [2/5] Detecting GPU and installing PyTorch ...
nvidia-smi >nul 2>nul
if %errorlevel%==0 (
    echo [INFO] NVIDIA GPU detected! Installing CUDA 12.1 PyTorch...
    "%VENV_PY%" -m pip install --prefer-binary torch torchvision --index-url https://download.pytorch.org/whl/cu121
) else (
    echo [INFO] No NVIDIA GPU detected, installing CPU PyTorch...
    "%VENV_PY%" -m pip install -i %PIP_MIRROR% --prefer-binary torch torchvision
)

echo [3/5] Installing SAM2 / MedSAM2 dependencies (Pure Python, no C++ compile)...
"%VENV_PY%" -m pip install -i %PIP_MIRROR% --prefer-binary hydra-core iopath timm tqdm huggingface_hub omegaconf antlr4-python3-runtime

REM 关键：跳过 Windows 上极易报错的 CUDA/MSVC C++ 扩展编译，纯 PyTorch 运行！
set "SAM2_BUILD_CUDA=0"
set "SAM2_BUILD_ALLOW_ERRORS=1"

"%VENV_PY%" -c "import sam2" >nul 2>nul
if errorlevel 1 (
    echo [INFO] Installing sam2 from PyPI wheel / GitHub zip (no git required)...
    "%VENV_PY%" -m pip install -i %PIP_MIRROR% --prefer-binary --no-build-isolation SAM-2
)
"%VENV_PY%" -c "import sam2" >nul 2>nul
if errorlevel 1 (
    echo [INFO] Trying MedSAM2 GitHub zip archive directly...
    "%VENV_PY%" -m pip install --no-deps --no-build-isolation "https://github.com/bowang-lab/MedSAM2/archive/refs/heads/main.zip"
)
"%VENV_PY%" -c "import sam2" >nul 2>nul
if errorlevel 1 (
    echo [INFO] Trying China GitHub proxy zip archive...
    "%VENV_PY%" -m pip install --no-deps --no-build-isolation "https://ghfast.top/https://github.com/bowang-lab/MedSAM2/archive/refs/heads/main.zip"
)

echo [4/5] Downloading MedSAM2_latest.pt (156 MB) into models\MedSAM2_latest.pt ...
if not exist "models" mkdir "models"
if not exist "models\MedSAM2_latest.pt" (
    echo [INFO] Trying fast China mirror (hf-mirror.com) ...
    curl -L --fail --retry 2 -o "models\MedSAM2_latest.pt" "https://hf-mirror.com/wanglab/MedSAM2/resolve/main/MedSAM2_latest.pt"
    if errorlevel 1 (
        echo [INFO] Mirror failed, trying official HuggingFace ...
        curl -L --fail --retry 2 -o "models\MedSAM2_latest.pt" "https://huggingface.co/wanglab/MedSAM2/resolve/main/MedSAM2_latest.pt"
    )
) else (
    echo [INFO] models\MedSAM2_latest.pt already exists, skipping download.
)

if not exist "models\MedSAM2_latest.pt" (
    echo [WARN] curl failed, trying Python downloader fallback ...
    "%VENV_PY%" -c "import urllib.request; urllib.request.urlretrieve('https://hf-mirror.com/wanglab/MedSAM2/resolve/main/MedSAM2_latest.pt', 'models/MedSAM2_latest.pt')"
)

echo [5/5] Verifying MedSAM2 activation status ...
set "MEDSAM2_CHECKPOINT=%~dp0models\MedSAM2_latest.pt"
"%VENV_PY%" -c "from med_harness.adapters.medsam2_adapter import MedSAM2Adapter; m = MedSAM2Adapter(); print('MedSAM2 Available:', m.is_available, '| Backend:', m.status().backend)"

echo.
echo [DONE] Launching Med-Harness Desktop Workstation ...
"%VENV_PY%" -m med_harness.cli web
pause
