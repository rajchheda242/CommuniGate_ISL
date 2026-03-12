# CommuniGate ISL - Setup & Deployment Guide

**Indian Sign Language Recognition using Temporal Sequence Analysis**

## Quick Start (New Machine)

### Prerequisites
- **Python 3.11+** (required for MediaPipe)
- **Git** (to clone the repo)
- **Webcam** (for inference)
- Supported OS: **macOS** (Intel/Apple Silicon), **Windows**, **Linux**

### Step 1: Clone & Setup

```bash
# Clone repository
git clone <your-repo-url>
cd CommuniGate_ISL

# Create Python 3.11 virtual environment
python3.11 -m venv .venv

# Activate virtual environment
source .venv/bin/activate          # macOS/Linux
# or
.venv\Scripts\activate             # Windows
```

### Step 2: Install Dependencies

```bash
pip install --upgrade pip

# Install requirements
pip install -r requirements.txt
```

**⚠️ macOS Apple Silicon users:** Replace `tensorflow` in requirements with:
```bash
pip install tensorflow-macos tensorflow-metal
```

### Step 3: Download Pre-trained Model

If you already trained a model on your main machine, copy these files to the new machine:

```
models/saved/
├── lstm_model.keras       # The trained LSTM model
├── scaler.npz             # Feature scaling parameters (version-independent)
└── phrase_mapping.json    # Maps class IDs to phrase strings
```

Place these in `models/saved/` on the new machine.

### Step 4: Run Inference

```bash
python run.py
```

**Controls:**
- **SPACE** — Start/stop recording a gesture sequence
- **C** — Clear buffer & prediction
- **Q** — Quit

---

## Full Workflow (Train + Inference)

If you want to train on the new machine instead:

### Option A: From Live Camera

```bash
# Collect training data (90 frames per sample, SPACE to capture)
python src/data_collection/collect_sequences.py

# Train model (this will save scaler.npz + lstm_model.keras)
python src/training/train_sequence_model.py

# Run inference
python run.py
```

### Option B: From Pre-recorded Videos

If you have MP4 videos from multiple people:

```bash
# 1. Organize videos:
mkdir -p data/videos/phrase_{0,1,2,3,4}

# 2. Place videos in folders:
# data/videos/phrase_0/person1_video1.mp4
# data/videos/phrase_0/person2_video1.mp4
# etc...

# 3. Extract landmarks from videos (batch processing)
python src/data_collection/process_videos.py

# 4. Train model
python src/training/train_sequence_model.py

# 5. Run inference
python run.py
```

---

## Recognized Phrases

The model recognizes these 5 ISL phrases:
1. "Hi my name is Reet"
2. "How are you"
3. "I am from Delhi"
4. "I like coffee"
5. "What do you like"

---

## Project Structure

```
CommuniGate_ISL/
├── run.py                              # Main app (entry point)
├── requirements.txt                    # Dependencies
├── README.md                           # This file
│
├── src/
│   ├── training/
│   │   └── train_sequence_model.py    # Train LSTM model
│   ├── prediction/
│   │   └── sequence_predictor.py      # Inference engine
│   ├── data_collection/
│   │   ├── collect_sequences.py       # Live camera collection
│   │   └── process_videos.py          # Batch video processing
│   └── ui/
│       └── assets/                    # Icons/logos
│
├── data/
│   ├── sequences/                     # Training data (.npy files)
│   │   ├── phrase_0/
│   │   ├── phrase_1/
│   │   ├── phrase_2/
│   │   ├── phrase_3/
│   │   └── phrase_4/
│   └── videos/                        # (Optional) Raw MP4 files
│
└── models/
    └── saved/
        ├── lstm_model.keras           # Trained model
        ├── scaler.npz                 # Scaling parameters
        ├── phrase_mapping.json        # Class ID → phrase string
        └── training_config.json       # Training hyperparameters
```

---

## How It Works

1. **Gesture Detection**: MediaPipe extracts hand landmarks from camera frames
2. **Sequence Buffering**: Collects 90 consecutive frames (3 seconds at 30fps)
3. **Feature Scaling**: Normalizes landmarks to zero-mean unit-variance
4. **LSTM Classification**: Bidirectional LSTM predicts the phrase from the temporal sequence
5. **Confidence Gating**: Only accepts predictions above 70% confidence

---

## Troubleshooting

### Camera Won't Open
- Check camera permissions (macOS may need to grant access)
- Try `python run.py --camera 1` (different camera index)
- On Windows, ensure no other app is using the camera

### "Model not found" error
- Ensure `models/saved/` contains `lstm_model.keras`, `scaler.npz`, `phrase_mapping.json`
- Run training first: `python src/training/train_sequence_model.py`

### Slow performance on Windows
- `run.py` uses DirectShow camera backend (faster than MSMF)
- Reduce camera resolution: `python run.py --width 480`
- Close other GPU-heavy applications

### Hand detection not working
- Ensure good lighting (no harsh shadows on hands)
- Position hands clearly in front of camera
- Try getting closer to camera (detection range ~1-2 meters)

---

## Advanced Usage

### Custom Camera Settings
```bash
python run.py --camera 0 --width 800
```

### Training with Data Augmentation
The training script automatically applies:
- Gaussian noise (simulates camera jitter)
- Temporal warping (variable signing speed)
- Coordinate scaling (distance from camera)

This 3x augmentation factor is applied during training.

### Inspecting Model Architecture
```python
from tensorflow.keras.models import load_model
model = load_model("models/saved/lstm_model.keras")
model.summary()
```

---

## Requirements Summary

- **Python 3.11+**
- **TensorFlow 2.15+** (or `tensorflow-macos` on Apple Silicon)
- **MediaPipe 0.10+** (hand detection)
- **OpenCV 4.8+** (camera + display)
- **scikit-learn 1.3+** (feature scaling)
- **NumPy 1.24-1.x** (numerical computing)
- **tqdm 4.60+** (progress bars for batch processing)

All bundled in `requirements.txt`.

---

## Notes

- **No internet required** after installation (except for first-time pip install)
- **Lightweight inference** (~100ms per prediction on modern hardware)
- **CPU-only compatible** (GPU supported but not required)
- **Cross-platform** (macOS, Windows, Linux all tested)

---

## Next Steps

1. **Clone the repo** on your new machine
2. **Install dependencies** from `requirements.txt`
3. **Copy trained model files** if available, OR
4. **Train from scratch** using camera/videos
5. **Run `python run.py`** to start recognizing gestures

---

**Questions?** Check the code comments or open an issue.
