@echo off
REM CommuniGate ISL - One-Command Setup for Windows
REM
REM Usage:
REM   setup.bat
REM
REM This script:
REM 1. Creates Python 3.11 virtual environment
REM 2. Installs all dependencies from requirements.txt
REM 3. Verifies model files are present
REM 4. Tests that everything works
REM 5. Prints next steps

setlocal enabledelayedexpansion

echo.
echo ================================================================
echo    CommuniGate ISL - Setup Script (Windows)
echo ================================================================
echo.

REM Check if Python 3.11 is available
echo Checking for Python 3.11...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found
    echo.
    echo Install Python 3.11 first:
    echo   1. Download from https://www.python.org/downloads/
    echo   2. During installation, check "Add Python to PATH"
    echo   3. Run this script again
    pause
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo [OK] Found Python %PYTHON_VERSION%
echo.

REM Create virtual environment
echo Creating virtual environment...
if exist ".venv" (
    echo     Virtual environment already exists (.venv\)
) else (
    python -m venv .venv
    echo [OK] Virtual environment created
)
echo.

REM Activate virtual environment
echo Activating virtual environment...
call .venv\Scripts\activate.bat
echo [OK] Activated
echo.

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip --quiet
echo [OK] pip upgraded
echo.

REM Install requirements
echo Installing dependencies from requirements.txt...
pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)
echo [OK] Dependencies installed
echo.

REM Verify model files
echo Verifying model files...
setlocal enabledelayedexpansion
set MISSING=0

if exist "models\saved\lstm_model.keras" (
    for %%A in ("models\saved\lstm_model.keras") do (
        echo [OK] models\saved\lstm_model.keras (%%~zA bytes^)
    )
) else (
    echo [MISSING] models\saved\lstm_model.keras
    set MISSING=1
)

if exist "models\saved\scaler.npz" (
    for %%A in ("models\saved\scaler.npz") do (
        echo [OK] models\saved\scaler.npz (%%~zA bytes^)
    )
) else (
    echo [MISSING] models\saved\scaler.npz
    set MISSING=1
)

if exist "models\saved\phrase_mapping.json" (
    for %%A in ("models\saved\phrase_mapping.json") do (
        echo [OK] models\saved\phrase_mapping.json (%%~zA bytes^)
    )
) else (
    echo [MISSING] models\saved\phrase_mapping.json
    set MISSING=1
)

echo.

if !MISSING! equ 1 (
    echo ERROR: Some model files are missing!
    echo.
    echo Run training to generate model files:
    echo   python src\training\train_sequence_model.py
    pause
    exit /b 1
)

REM Run quick tests
echo Running verification tests...
echo.

echo   Testing MediaPipe...
python -c "import mediapipe as mp; print('    [OK] MediaPipe')" 2>nul || echo [FAILED]

echo   Testing OpenCV...
python -c "import cv2; print('    [OK] OpenCV')" 2>nul || echo [FAILED]

echo   Testing TensorFlow...
python -c "import tensorflow as tf; print(f'    [OK] TensorFlow {tf.__version__}')" 2>nul || echo [FAILED]

echo   Testing model loading...
python -c "from src.prediction.sequence_predictor import SequencePredictor; p = SequencePredictor(); print('    [OK] Model loaded')" 2>nul
if errorlevel 1 (
    echo [FAILED] to load model
    pause
    exit /b 1
)

echo.
echo ================================================================
echo [SUCCESS] SETUP COMPLETE!
echo ================================================================
echo.
echo Next steps:
echo.
echo   1. Run the application:
echo      python run.py
echo.
echo   2. Controls:
echo      SPACE  - Start/stop recording gesture
echo      C      - Clear ^& reset
echo      Q      - Quit
echo.
echo ================================================================
echo.
pause
