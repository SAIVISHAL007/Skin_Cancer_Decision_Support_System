@echo off
REM ==============================================================================
REM Complete Training, Verification & Launch Script — Skin Cancer CDSS
REM ==============================================================================
set PYTHONPATH=%CD%

echo ==============================================================================
echo   [1/4] Verifying Python, PyTorch, and RTX 3050 CUDA Environment...
echo ==============================================================================
python scripts/check_env.py
if errorlevel 1 (
    echo [ERROR] Environment check failed!
    pause
    exit /b 1
)

echo ==============================================================================
echo   [2/4] Running Automated Unit Test Suite...
echo ==============================================================================
pytest tests/unit/
if errorlevel 1 (
    echo [ERROR] Unit tests failed!
    pause
    exit /b 1
)

if not exist "experiments\checkpoints\best_cdss_model_fold0.pt" (
    echo ==============================================================================
    echo   [3/4] No Trained Checkpoint Found! Training Multimodal Model on HAM10000...
    echo         (Class-Balanced Sampling across all 7 skin cancer categories)
    echo ==============================================================================
    python scripts/train_multimodal.py --epochs 4 --max_train_batches 120
) else (
    echo ==============================================================================
    echo   [3/4] Trained Checkpoint Found: experiments\checkpoints\best_cdss_model_fold0.pt
    echo ==============================================================================
)

echo ==============================================================================
echo   [4/4] Launching Clinical Decision Support Dashboard...
echo ==============================================================================
streamlit run ui/app.py
