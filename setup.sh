#!/bin/bash
# CommuniGate ISL - One-Command Setup for macOS/Linux
#
# Usage:
#   bash setup.sh
#
# This script:
# 1. Creates Python 3.11 virtual environment
# 2. Installs all dependencies from requirements.txt
# 3. Verifies model files are present
# 4. Tests that everything works
# 5. Prints next steps

set -e  # Exit on error

echo "════════════════════════════════════════════════════════════════"
echo "   CommuniGate ISL - Setup Script (macOS/Linux)"
echo "════════════════════════════════════════════════════════════════"
echo ""

# Color codes
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check if Python 3.11 is available
echo "Checking for Python 3.11..."
if ! command -v python3.11 &> /dev/null; then
    echo -e "${RED}❌ Python 3.11 not found${NC}"
    echo ""
    echo "Install Python 3.11 first:"
    echo "  macOS (Homebrew):  brew install python@3.11"
    echo "  macOS (pyenv):     pyenv install 3.11.9 && pyenv local 3.11.9"
    echo "  Linux (Ubuntu):    sudo apt-get install python3.11 python3.11-venv"
    exit 1
fi
PYTHON_VERSION=$(python3.11 --version)
echo -e "${GREEN}✓ Found: $PYTHON_VERSION${NC}"
echo ""

# Create virtual environment
echo "Creating virtual environment..."
if [ -d ".venv" ]; then
    echo "  Virtual environment already exists (.venv/)"
else
    python3.11 -m venv .venv
    echo -e "${GREEN}✓ Virtual environment created${NC}"
fi
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source .venv/bin/activate
echo -e "${GREEN}✓ Activated${NC}"
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip --quiet
echo -e "${GREEN}✓ pip upgraded${NC}"
echo ""

# Install requirements
echo "Installing dependencies from requirements.txt..."
pip install -r requirements.txt --quiet
echo -e "${GREEN}✓ Dependencies installed${NC}"
echo ""

# Special handling for macOS Apple Silicon
if [ "$(uname)" == "Darwin" ]; then
    if [ "$(uname -m)" == "arm64" ]; then
        echo -e "${YELLOW}ℹ macOS Apple Silicon detected${NC}"
        echo "Installing TensorFlow optimized for Apple Silicon..."
        pip install tensorflow-macos tensorflow-metal --quiet
        echo -e "${GREEN}✓ TensorFlow for Apple Silicon installed${NC}"
        echo ""
    fi
fi

# Verify model files
echo "Verifying model files..."
MODEL_FILES=("models/saved/lstm_model.keras" "models/saved/scaler.npz" "models/saved/phrase_mapping.json")
MISSING=0
for file in "${MODEL_FILES[@]}"; do
    if [ -f "$file" ]; then
        SIZE=$(ls -lh "$file" | awk '{print $5}')
        echo -e "${GREEN}✓ $file ($SIZE)${NC}"
    else
        echo -e "${RED}✗ Missing: $file${NC}"
        MISSING=1
    fi
done
echo ""

if [ $MISSING -eq 1 ]; then
    echo -e "${RED}❌ Some model files are missing!${NC}"
    echo "Run training to generate model files:"
    echo "  python src/training/train_sequence_model.py"
    exit 1
fi

# Run quick tests
echo "Running verification tests..."
echo ""

echo "  Testing MediaPipe..."
python3 -c "import mediapipe as mp; print('    ✓ MediaPipe OK')" || echo "    ✗ Failed"

echo "  Testing OpenCV..."
python3 -c "import cv2; print('    ✓ OpenCV OK')" || echo "    ✗ Failed"

echo "  Testing TensorFlow..."
python3 -c "import tensorflow as tf; print(f'    ✓ TensorFlow {tf.__version__} OK')" || echo "    ✗ Failed"

echo "  Testing model loading..."
python3 -c "from src.prediction.sequence_predictor import SequencePredictor; p = SequencePredictor(); print('    ✓ Model loaded OK')" || {
    echo "    ✗ Failed to load model"
    exit 1
}

echo ""
echo "════════════════════════════════════════════════════════════════"
echo -e "${GREEN}✓ SETUP COMPLETE!${NC}"
echo "════════════════════════════════════════════════════════════════"
echo ""
echo "Next steps:"
echo ""
echo "  1. Activate the virtual environment (if not already active):"
echo "     source .venv/bin/activate"
echo ""
echo "  2. Run the application:"
echo "     python run.py"
echo ""
echo "Controls:"
echo "  SPACE  - Start/stop recording gesture"
echo "  C      - Clear & reset"
echo "  Q      - Quit"
echo ""
echo "════════════════════════════════════════════════════════════════"
