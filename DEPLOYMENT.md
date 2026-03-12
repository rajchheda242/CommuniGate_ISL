# Deployment Guide - Transfer Trained Model to Another Machine

## Quick Copy (if model is already trained)

### On your main machine (where you trained):

```bash
# Create a portable archive with just the model
mkdir -p /tmp/communigate_model
cp models/saved/* /tmp/communigate_model/

# List what we're transferring
ls -lh /tmp/communigate_model/
```

You should see:
- `lstm_model.keras` (~2-3 MB)
- `scaler.npz` (~2 KB)
- `phrase_mapping.json` (~200 B)
- `training_config.json` (~300 B)

**Total size: ~2-3 MB** (very portable)

### Transfer to new machine

**Option A: Git (recommended if repo is on GitHub)**
```bash
# On new machine
git clone <your-repo-url>
cd CommuniGate_ISL

# Model files are already there if pushed
python run.py
```

**Option B: USB / Cloud Storage**
```bash
# Copy the /tmp/communigate_model/ folder to USB or cloud
# Then on new machine:

scp -r user@old-machine:/path/to/models/saved/* models/saved/
# or manually copy files into models/saved/ directory
```

**Option C: Email / Manual**
- Zip the 4 files from `models/saved/`
- Email or upload to cloud
- Extract to `models/saved/` on new machine

---

## Full Setup on New Machine (Quick Reference)

```bash
# 1. Clone repo
git clone <your-repo-url>
cd CommuniGate_ISL

# 2. Create & activate virtual environment
python3.11 -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\activate            # Windows

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. If macOS Apple Silicon, also run:
# pip install tensorflow-macos tensorflow-metal

# 5. Make sure models are in place:
# ls models/saved/
# Should show: lstm_model.keras, scaler.npz, phrase_mapping.json, training_config.json

# 6. Run app
python run.py
```

---

## Common Issues & Fixes

### "Model not found" on new machine

**Problem:**
```
FileNotFoundError: Model not found: models/saved/lstm_model.keras
```

**Solution:**
```bash
# Verify model files exist
ls -la models/saved/

# If empty, copy from main machine:
scp -r user@main-machine:/path/to/CommuniGate_ISL/models/saved/* models/saved/
```

### TensorFlow version mismatch

**Problem:**
```
ValueError: Unable to load a saved_model at ...
```

**Solution:**
```bash
# Ensure same TensorFlow version
pip install tensorflow==2.15.0   # Use exact version

# or check version used for training
cat models/saved/training_config.json  # (shows hyperparameters, not TF version)
```

### Scaler load error

**Problem:**
```
FileNotFoundError: Scaler not found: models/saved/scaler.npz
```

**Solution:**
The `.npz` format is version-independent and should work everywhere. If missing:

```bash
# Re-train to regenerate:
python src/training/train_sequence_model.py
```

---

## Verifying Installation

Before running the full app, test each component:

```bash
# Test camera
python -c "import cv2; cap = cv2.VideoCapture(0); print(f'Camera OK: {cap.isOpened()}')"

# Test MediaPipe
python -c "import mediapipe as mp; print('MediaPipe OK')"

# Test TensorFlow
python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__} OK')"

# Test model loading
python -c "from src.prediction.sequence_predictor import SequencePredictor; p = SequencePredictor(); print('Model loaded OK')"
```

All should print without errors.

---

## Sharing via Git Repository

**Best practice:** Commit trained models to git (if repo is private):

```bash
# On main machine
git add models/saved/
git commit -m "Add trained LSTM model and scaler"
git push

# On new machine
git pull
# Models are automatically there!
python run.py
```

⚠️ **Warning:** Only do this for private repos. Public repos shouldn't store large model files.

---

## File Checklist

**Minimum files needed on new machine:**

```
CommuniGate_ISL/
├── run.py                          ✓ (provided)
├── requirements.txt                ✓ (provided)
├── src/
│   ├── prediction/
│   │   └── sequence_predictor.py  ✓ (provided)
│   └── training/
│       └── train_sequence_model.py ✓ (provided)
└── models/
    └── saved/
        ├── lstm_model.keras        ✓ MUST COPY
        ├── scaler.npz              ✓ MUST COPY
        ├── phrase_mapping.json     ✓ MUST COPY
        └── training_config.json    ✓ (optional, informational only)
```

As long as these 4 files are in `models/saved/`, it will work.

---

## Network / Cloud Deployment

To run on a remote server without a display:

```bash
# On server, use headless camera or pre-recorded video
# Modify run.py to save predictions to a file instead of displaying

# For now, if you need server deployment, contact project maintainer
# Current version assumes local machine with display + webcam
```

---

## Performance Tips

- **macOS**: Model inference should take ~100ms per frame (after 90-frame buffering)
- **Windows**: If slow, reduce camera resolution: `python run.py --width 480`
- **Linux**: Ensure you have `libatlas-dev` and `libblas-dev` for NumPy performance

---

## Version Compatibility

**Tested & working on:**
- macOS 12.0+ (Intel & Apple Silicon M1/M2/M3)
- Windows 10/11
- Ubuntu 20.04 LTS / 22.04 LTS

**Python:** 3.11+ (required for MediaPipe)
**TensorFlow:** 2.15+
**MediaPipe:** 0.10+

---

## Questions?

- Check **README.md** for general setup
- Check **requirements.txt** for exact dependency versions
- Model file sizes help diagnose transfer issues:
  - `lstm_model.keras`: ~2-3 MB
  - `scaler.npz`: ~2 KB
  - `phrase_mapping.json`: <1 KB
  - Total: **~2-3 MB**

---

**TL;DR for lazy copy-paste:**
```bash
# Clone on new machine
git clone <repo-url> && cd CommuniGate_ISL

# Setup
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run (assumes models/saved/* already exist from git clone)
python run.py
```
