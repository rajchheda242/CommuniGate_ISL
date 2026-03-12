"""
Live sequence prediction module for LSTM model.

Loads trained LSTM model and scaler (.npz format) and predicts
ISL phrases from a stream of hand landmarks.

This module is the prediction engine -- it does NOT handle camera
or UI.  See run.py for the application entry point.
"""

import numpy as np
import json
import os
from collections import deque
from tensorflow.keras.models import load_model
import mediapipe as mp


MODEL_DIR = "models/saved"
SEQUENCE_LENGTH = 90   # Must match training config
FEATURES_PER_FRAME = 126  # 2 hands x 21 landmarks x 3 coords
MIN_CONFIDENCE = 0.70  # Minimum confidence to accept a prediction


class NpzScaler:
    """Drop-in replacement for sklearn StandardScaler that loads from .npz.

    Avoids the sklearn pickle version-mismatch bug entirely.
    """

    def __init__(self, path: str):
        data = np.load(path)
        self.mean_ = data["mean"].astype(np.float64)
        self.scale_ = data["scale"].astype(np.float64)
        # Guard against zero-scale features (constant columns)
        self.scale_[self.scale_ == 0] = 1.0

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_


class SequencePredictor:
    """Real-time gesture prediction using a trained LSTM model.

    Usage:
        predictor = SequencePredictor()
        predictor.feed_frame(landmarks_126)   # call every frame
        phrase, conf = predictor.predict()      # returns (str|None, float)
    """

    def __init__(self, model_dir: str = MODEL_DIR):
        self.model_dir = model_dir
        self.model = None
        self.scaler = None
        self.phrase_mapping: dict[int, str] = {}
        self.sequence_buffer: deque = deque(maxlen=SEQUENCE_LENGTH)

        # MediaPipe hands (initialised lazily so it can be shared)
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self._load()

    # ── Loading ──────────────────────────────────────────────────────

    def _load(self):
        model_path = os.path.join(self.model_dir, "lstm_model.keras")
        scaler_path = os.path.join(self.model_dir, "scaler.npz")
        mapping_path = os.path.join(self.model_dir, "phrase_mapping.json")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(
                f"Scaler not found: {scaler_path}\n"
                "  Run:  python src/training/train_sequence_model.py"
            )
        if not os.path.exists(mapping_path):
            raise FileNotFoundError(f"Phrase mapping not found: {mapping_path}")

        print(f"Loading model  : {model_path}")
        self.model = load_model(model_path)

        print(f"Loading scaler : {scaler_path}")
        self.scaler = NpzScaler(scaler_path)

        print(f"Loading mapping: {mapping_path}")
        with open(mapping_path, "r") as f:
            raw = json.load(f)
        # Mapping is saved as {phrase_text: class_id} -- invert it
        self.phrase_mapping = {int(v): k for k, v in raw.items()}

        print(f"Phrases: {list(self.phrase_mapping.values())}")
        print("Model loaded OK.\n")

    # ── Landmark Extraction ──────────────────────────────────────────

    @staticmethod
    def extract_landmarks_from_result(results) -> list[float]:
        """Extract 126-dim feature vector from MediaPipe hand results.

        Returns a flat list of 126 floats (2 hands x 21 landmarks x 3 coords).
        Missing hands are zero-padded.
        """
        if not results.multi_hand_landmarks:
            return [0.0] * FEATURES_PER_FRAME

        feats: list[float] = []
        for hand_lm in results.multi_hand_landmarks:
            for lm in hand_lm.landmark:
                feats.extend([lm.x, lm.y, lm.z])

        # Pad to 126 (if only one hand detected) / truncate (if >2 hands somehow)
        while len(feats) < FEATURES_PER_FRAME:
            feats.append(0.0)
        return feats[:FEATURES_PER_FRAME]

    # ── Prediction ───────────────────────────────────────────────────

    def feed_frame(self, landmarks: list[float]):
        """Add a single frame's landmarks (126-dim) to the sequence buffer."""
        self.sequence_buffer.append(landmarks)

    def predict(self) -> tuple[str | None, float]:
        """Predict from current buffer.  Returns (phrase, confidence) or (None, 0)."""
        if len(self.sequence_buffer) < SEQUENCE_LENGTH:
            return None, 0.0

        seq = np.array(list(self.sequence_buffer), dtype=np.float32)  # (90, 126)

        # Scale per-feature (same as training)
        seq_scaled = self.scaler.transform(seq.reshape(-1, FEATURES_PER_FRAME))
        seq_scaled = seq_scaled.reshape(1, SEQUENCE_LENGTH, FEATURES_PER_FRAME)

        probs = self.model.predict(seq_scaled, verbose=0)[0]
        cls = int(np.argmax(probs))
        conf = float(probs[cls])

        phrase = self.phrase_mapping.get(cls, f"class_{cls}")
        return phrase, conf

    def clear(self):
        """Clear the sequence buffer."""
        self.sequence_buffer.clear()

    @property
    def buffer_len(self) -> int:
        return len(self.sequence_buffer)

    @property
    def buffer_full(self) -> bool:
        return len(self.sequence_buffer) >= SEQUENCE_LENGTH
