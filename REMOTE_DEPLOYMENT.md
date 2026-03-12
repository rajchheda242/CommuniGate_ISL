# Remote Deployment Guide - For Teams

**Share this with Windows/macOS users for one-click setup**

---

## Option 1: Automatic Setup (Recommended for Remote Users)

### macOS / Linux Users

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd CommuniGate_ISL

# 2. Run the setup script (one command!)
bash setup.sh

# 3. That's it! Just run:
python run.py
```

**What the script does:**
- ✓ Checks for Python 3.11
- ✓ Creates virtual environment
- ✓ Installs all dependencies
- ✓ Verifies model files
- ✓ Tests everything works
- ✓ Prints next steps

### Windows Users

```cmd
REM 1. Clone the repository
git clone <your-repo-url>
cd CommuniGate_ISL

REM 2. Double-click setup.bat
REM    (or run: setup.bat from Command Prompt)

REM 3. That's it! When done, just run:
python run.py
```

**What the script does:**
- ✓ Checks for Python 3.11
- ✓ Creates virtual environment
- ✓ Installs all dependencies
- ✓ Verifies model files
- ✓ Tests everything works
- ✓ Prints next steps

---

## Option 2: Manual Setup (If setup scripts don't work)

### Prerequisites
- **Python 3.11+** installed and in PATH
- **Git** installed

### Steps

#### macOS / Linux
```bash
# Clone repo
git clone <your-repo-url>
cd CommuniGate_ISL

# Create virtual environment
python3.11 -m venv .venv

# Activate
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# If on Apple Silicon Mac, also run:
pip install tensorflow-macos tensorflow-metal

# Verify setup
python -c "from src.prediction.sequence_predictor import SequencePredictor; SequencePredictor()"

# Run app
python run.py
```

#### Windows
```cmd
REM Clone repo
git clone <your-repo-url>
cd CommuniGate_ISL

REM Create virtual environment
python -m venv .venv

REM Activate
.venv\Scripts\activate.bat

REM Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

REM Verify setup (should succeed without errors)
python -c "from src.prediction.sequence_predictor import SequencePredictor; SequencePredictor()"

REM Run app
python run.py
```

---

## Troubleshooting for Remote Users

### "Python 3.11 not found"

**macOS:**
```bash
# Option 1: Homebrew
brew install python@3.11

# Option 2: pyenv (better for multiple Python versions)
brew install pyenv
pyenv install 3.11.9
pyenv local 3.11.9
```

**Windows:**
1. Download from https://www.python.org/downloads/
2. **Important:** During installation, check the box "Add Python to PATH"
3. Restart Command Prompt and try again

### "Camera won't open" (macOS)

System Preferences → Security & Privacy → Camera → Allow this app

### "pip: command not found"

```bash
# Use pip3 instead of pip
pip3 install --upgrade pip
pip3 install -r requirements.txt
```

### Model loading fails with "FileNotFoundError"

The model files must be in `models/saved/`:
```
models/saved/
├── lstm_model.keras
├── scaler.npz
├── phrase_mapping.json
└── training_config.json
```

If missing, they should be automatically cloned from GitHub. If not, re-clone:
```bash
git clone <repo-url> --recurse-submodules
```

---

## Sharing Instructions Template

**Send this to your team:**

---

### Setup CommuniGate ISL (30 seconds)

1. **Install Python 3.11** if you don't have it:
   - macOS: `brew install python@3.11`
   - Windows: https://www.python.org/downloads/

2. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd CommuniGate_ISL
   ```

3. **Run the setup script:**
   - **macOS/Linux:** `bash setup.sh`
   - **Windows:** Double-click `setup.bat` (or run `setup.bat` from Command Prompt)

4. **Run the app:**
   ```bash
   python run.py
   ```

**Controls:**
- **SPACE** — Start/stop recording
- **C** — Clear & reset
- **Q** — Quit

**Troubleshooting:** See `REMOTE_DEPLOYMENT.md` if setup fails

---

---

## Model is Already in Git

The trained model is **committed to the repository**, so when users clone:

```
models/saved/
├── lstm_model.keras      ← Downloaded from GitHub
├── scaler.npz            ← Downloaded from GitHub
├── phrase_mapping.json   ← Downloaded from GitHub
└── training_config.json  ← Downloaded from GitHub
```

**No manual file transfer needed.** Just clone and run setup script.

---

## GitHub Push Checklist

**Before sharing with team:**

```bash
# Make sure all model files are committed
git status

# Should show nothing to commit if all is good
# If model files show as untracked:
git add models/saved/
git commit -m "Add trained model and scaler"

# Push to GitHub
git push origin main
```

---

## For Different Machines / Retraining

If you want users to train their own models instead of using the pre-trained one:

```bash
# After setup, users can run:
python src/training/train_sequence_model.py

# This will:
# 1. Prompt for data from camera or videos
# 2. Train a new model
# 3. Save model files automatically
# 4. Then they can run: python run.py
```

---

## Remote Support Tips

- **Screen sharing:** Use VS Code Live Share or TeamViewer for real-time help
- **Common issues:** 90% of problems are missing Python 3.11 or Path issues
- **Verify with tests:** Ask user to run `bash setup.sh` or `setup.bat` fully — it tests everything
- **Model size:** ~5 MB, should download quickly even on slow connection

---

## FAQ

**Q: Can they use Python 3.10?**
A: No, MediaPipe requires 3.11+. Strictly enforced.

**Q: Does it work offline?**
A: Yes, after installation. No internet needed for inference.

**Q: Can we use the same model on Windows and macOS?**
A: Yes, the `.npz` scaler and `.keras` model are 100% cross-platform.

**Q: How big is the download?**
A: ~500 MB (dependencies) + ~5 MB (model) + ~50 MB (data/sequences if included)

**Q: What if setup script fails?**
A: Fall back to manual setup (see above). Scripts are optional.

---

## Minimal Debugging Checklist

If something fails, ask the user to run:

```bash
# 1. Python version
python --version              # Should show 3.11 or higher

# 2. Virtual environment active?
which python                  # macOS/Linux - should show .venv path
where python                  # Windows - should show .venv path

# 3. Dependencies installed?
pip list | grep tensorflow    # Should show tensorflow 2.15+
pip list | grep opencv        # Should show opencv-python

# 4. Model files exist?
ls -la models/saved/          # macOS/Linux
dir models\saved\             # Windows

# 5. Model loads?
python -c "from src.prediction.sequence_predictor import SequencePredictor; SequencePredictor()"
```

All tests should pass without errors.

---

**Ready to share!** Send the repo link to your team — they just need to clone, run setup script, and they're done.
