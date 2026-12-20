@echo off
REM ==============================================================================
REM Verification & Launch Script — DermaCDSS Two-Way Clinical Portal (v2.9)
REM ==============================================================================
set PYTHONPATH=%CD%

echo ==============================================================================
echo   [1/3] Verifying Python, PyTorch, and CUDA Environment...
echo ==============================================================================
python scripts/check_env.py
if errorlevel 1 (
    echo [ERROR] Environment check failed!
    pause
    exit /b 1
)

if not exist "experiments\checkpoints\best_convnext384_v25_visual.pt" (
    echo [ERROR] Missing experiments\checkpoints\best_convnext384_v25_visual.pt
    echo         Download the .pt assets from the GitHub v2.9 Release into experiments\checkpoints\
    pause
    exit /b 1
)
if not exist "experiments\checkpoints\best_swin384_v26_visual.pt" (
    echo [ERROR] Missing experiments\checkpoints\best_swin384_v26_visual.pt
    echo         Download the .pt assets from the GitHub v2.9 Release into experiments\checkpoints\
    pause
    exit /b 1
)

echo ==============================================================================
echo   [2/3] Starting FastAPI Backend on http://127.0.0.1:8000 ...
echo ==============================================================================
start "DermaCDSS Backend API" cmd /k "cd /d %CD% && uvicorn api.main:app --host 127.0.0.1 --port 8000"

echo ==============================================================================
echo   [3/3] Starting React Two-Way Portal on http://localhost:5173 ...
echo ==============================================================================
cd frontend
if not exist "node_modules" (
    call npm install
)
call npm run dev
