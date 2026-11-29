@echo off
REM Run the local QR ControlNet generator.
REM First run downloads ~5 GB of models — one time only.
REM NOTE: torch MUST be installed from the CUDA index first, and the
REM requirements file is pinned so pip never replaces it with a CPU build.
setlocal
python -m venv venv 2>nul
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
python check_gpu.py
python generate.py --url https://qrazy.onrender.com/?qr=900 %*
pause
