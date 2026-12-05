@echo off
REM Mini ANPR - Windows installer. Usage: install.bat [--gpu]
setlocal
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% -c "import sys; assert sys.version_info >= (3,9)" 2>nul || (echo Python 3.9+ is required: https://www.python.org/downloads/ & exit /b 1)
if not exist .venv (
  echo Creating virtual environment...
  %PY% -m venv .venv || exit /b 1
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if /I "%1"=="--gpu" (
  echo Installing PyTorch with CUDA 12.1 support...
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 || exit /b 1
) else (
  echo Installing PyTorch CPU build ^(use install.bat --gpu for NVIDIA GPUs^)...
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || exit /b 1
)
pip install -r requirements.txt || exit /b 1
REM ultralytics/easyocr may pull the GUI OpenCV wheel; keep exactly one OpenCV
pip uninstall -y opencv-python opencv-python-headless >nul 2>nul
pip install opencv-python-headless || exit /b 1
if not exist config.json copy config.example.json config.json >nul
echo Downloading models (first run only)...
python scripts\download_models.py || echo WARNING: model download failed - they will be fetched on first start.
echo.
echo Done. Start the app with run.bat and open http://localhost:8000
endlocal
