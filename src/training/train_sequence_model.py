"""
LSTM-based model training for temporal ISL gesture sequences.

Single consolidated training script:
- Loads hand-only data (90 frames x 126 features)
- Applies data augmentation (noise, temporal warp, scaling)
- Trains a bidirectional LSTM with proper 3-way split
- Saves scaler as .npz (version-independent, no pickle issues)
- Saves model as .keras and phrase mapping as .json

Usage:
    python src/training/train_sequence_model.py
"""

import numpy as np
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, Bidirectional, Input, BatchNormalization
)
from tensorflow.keras import callbacks
import json


# ── Configuration ────────────────────────────────────────────────────
DATA_DIR = "data/sequences"
MODEL_DIR = "models/saved"
SEQUENCE_LENGTH = 90       # Frames per sequence (must match recorded data)
FEATURES_PER_FRAME = 126   # 2 hands x 21 landmarks x 3 coords

PHRASES = [
    "Hi my name is Reet",
    "How are you",
    "I am from Delhi",
    "I like coffee",
    "What do you like",
]

# Training hyperparameters
BATCH_SIZE = 16
EPOCHS = 150
PATIENCE = 20           # Early stopping patience
AUGMENTATION_FACTOR = 3  # How many augmented copies per sample


# ── Data Augmentation ────────────────────────────────────────────────

def augment_sequence(sequence: np.ndarray) -> np.ndarray:
    """Apply random augmentation to a single sequence.

    Augmentations applied (each with 50% probability):
      - Gaussian noise injection (simulates camera jitter)
      - Temporal warping (faster/slower signing speed)
      - Coordinate scaling (simulates distance from camera)
    """
    aug = sequence.copy()

    # 1. Gaussian noise
    if np.random.rand() > 0.5:
        noise_std = np.random.uniform(0.002, 0.008)
        aug += np.random.normal(0, noise_std, aug.shape)

    # 2. Temporal warping (stretch/compress time)
    if np.random.rand() > 0.5:
        speed = np.random.uniform(0.85, 1.15)
        n_frames = len(aug)
        new_len = max(int(n_frames * speed), 2)
        old_idx = np.linspace(0, n_frames - 1, n_frames)
        new_idx = np.linspace(0, n_frames - 1, new_len)
        warped = np.zeros((new_len, aug.shape[1]))
        for feat in range(aug.shape[1]):
            warped[:, feat] = np.interp(new_idx, old_idx, aug[:, feat])
        # Resample back to original length
        back_idx = np.linspace(0, new_len - 1, n_frames)
        for feat in range(aug.shape[1]):
            aug[:, feat] = np.interp(back_idx, np.arange(new_len), warped[:, feat])

    # 3. Coordinate scaling (simulate distance changes)
    if np.random.rand() > 0.5:
        scale = np.random.uniform(0.92, 1.08)
        aug *= scale

    return aug


# ── Training Pipeline ────────────────────────────────────────────────

class Trainer:
    """Consolidated LSTM training pipeline."""

    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        os.makedirs(MODEL_DIR, exist_ok=True)

    # ─── Data Loading ─────────────────────────────────────────────

    def load_data(self, augment: bool = True):
        """Load sequences from data/sequences/phrase_*/  and optionally augment."""
        X, y = [], []

        print("Loading sequence data ...")
        for phrase_idx, phrase in enumerate(PHRASES):
            phrase_dir = os.path.join(DATA_DIR, f"phrase_{phrase_idx}")
            if not os.path.exists(phrase_dir):
                print(f"  [WARN] Missing directory: {phrase_dir}")
                continue

            seq_files = sorted(glob.glob(os.path.join(phrase_dir, "*_seq.npy")) +
                               glob.glob(os.path.join(phrase_dir, "sequence_*.npy")))
            loaded = 0
            for f in seq_files:
                seq = np.load(f)
                # Accept any sequence with the right feature dimension
                if seq.shape[1] != FEATURES_PER_FRAME:
                    print(f"  [SKIP] {f}: expected {FEATURES_PER_FRAME} features, got {seq.shape[1]}")
                    continue
                # Resample to SEQUENCE_LENGTH if needed
                if seq.shape[0] != SEQUENCE_LENGTH:
                    seq = _resample(seq, SEQUENCE_LENGTH)
                X.append(seq)
                y.append(phrase_idx)
                loaded += 1

                # Augmented copies
                if augment:
                    for _ in range(AUGMENTATION_FACTOR):
                        X.append(augment_sequence(seq))
                        y.append(phrase_idx)

            aug_str = f" + {loaded * AUGMENTATION_FACTOR} augmented" if augment else ""
            print(f"  Phrase {phrase_idx}: {loaded} original{aug_str} -- '{phrase}'")

        if not X:
            raise ValueError(f"No valid sequence data found in {DATA_DIR}")

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int64)
        print(f"\nTotal samples : {len(X)}")
        print(f"Sequence shape: {X.shape}")
        print(f"Classes       : {len(np.unique(y))}")
        return X, y

    # ─── Normalisation ────────────────────────────────────────────

    def fit_and_scale(self, X_train, X_val, X_test):
        """Fit StandardScaler on training data and transform all splits.

        Scaling is done per-feature across all frames (not flattened per-sequence).
        """
        n_tr, seq, feat = X_train.shape
        n_va = X_val.shape[0]
        n_te = X_test.shape[0]

        self.scaler.fit(X_train.reshape(-1, feat))
        X_train = self.scaler.transform(X_train.reshape(-1, feat)).reshape(n_tr, seq, feat)
        X_val   = self.scaler.transform(X_val.reshape(-1, feat)).reshape(n_va, seq, feat)
        X_test  = self.scaler.transform(X_test.reshape(-1, feat)).reshape(n_te, seq, feat)
        return X_train, X_val, X_test

    # ─── Model ────────────────────────────────────────────────────

    def build_model(self, seq_len: int, n_features: int, n_classes: int):
        model = Sequential([
            Input(shape=(seq_len, n_features)),
            Bidirectional(LSTM(128, return_sequences=True)),
            Dropout(0.4),
            Bidirectional(LSTM(64)),
            Dropout(0.3),
            Dense(64, activation="relu"),
            BatchNormalization(),
            Dropout(0.3),
            Dense(n_classes, activation="softmax"),
        ])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    # ─── Save ─────────────────────────────────────────────────────

    def save(self):
        """Save model, scaler (as .npz), and phrase mapping."""
        # 1. Keras model
        model_path = os.path.join(MODEL_DIR, "lstm_model.keras")
        self.model.save(model_path)
        print(f"  Model  -> {model_path}")

        # 2. Scaler as version-independent .npz
        #    This avoids the sklearn pickle version mismatch bug.
        scaler_path = os.path.join(MODEL_DIR, "scaler.npz")
        np.savez(
            scaler_path,
            mean=self.scaler.mean_.astype(np.float64),
            scale=self.scaler.scale_.astype(np.float64),
            var=self.scaler.var_.astype(np.float64),
            n_features=np.array([self.scaler.n_features_in_]),
        )
        print(f"  Scaler -> {scaler_path}")

        # 3. Phrase mapping  {phrase_string: class_id}
        mapping = {phrase: idx for idx, phrase in enumerate(PHRASES)}
        mapping_path = os.path.join(MODEL_DIR, "phrase_mapping.json")
        with open(mapping_path, "w") as f:
            json.dump(mapping, f, indent=2)
        print(f"  Mapping -> {mapping_path}")

        # 4. Training config (for reproducibility)
        config = {
            "sequence_length": SEQUENCE_LENGTH,
            "features_per_frame": FEATURES_PER_FRAME,
            "phrases": PHRASES,
            "augmentation_factor": AUGMENTATION_FACTOR,
        }
        config_path = os.path.join(MODEL_DIR, "training_config.json")
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
        print(f"  Config -> {config_path}")

    # ─── Main Pipeline ────────────────────────────────────────────

    def run(self):
        print("=" * 70)
        print("ISL GESTURE RECOGNITION -- LSTM TRAINING")
        print("=" * 70)

        # Load
        X, y = self.load_data(augment=True)

        # Split: 70 / 15 / 15
        X_train, X_tmp, y_train, y_tmp = train_test_split(
            X, y, test_size=0.30, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp
        )
        print(f"\nSplit: train={len(X_train)} / val={len(X_val)} / test={len(X_test)}")

        # Scale
        print("Fitting scaler ...")
        X_train, X_val, X_test = self.fit_and_scale(X_train, X_val, X_test)

        # Build
        _, seq_len, n_feat = X_train.shape
        n_classes = len(np.unique(y_train))
        self.model = self.build_model(seq_len, n_feat, n_classes)
        print(f"\nModel: {seq_len} frames x {n_feat} features -> {n_classes} classes")
        self.model.summary()

        # Train
        print(f"\n{'='*70}\nTraining ...\n{'='*70}")
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[
                callbacks.EarlyStopping(
                    monitor="val_loss", patience=PATIENCE,
                    restore_best_weights=True, verbose=1
                ),
                callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=8,
                    min_lr=1e-6, verbose=1
                ),
            ],
            verbose=1,
        )

        # Evaluate
        print(f"\n{'='*70}\nEvaluation\n{'='*70}")
        train_loss, train_acc = self.model.evaluate(X_train, y_train, verbose=0)
        val_loss, val_acc     = self.model.evaluate(X_val, y_val, verbose=0)
        test_loss, test_acc   = self.model.evaluate(X_test, y_test, verbose=0)

        print(f"  Train : loss={train_loss:.4f}  acc={train_acc:.1%}")
        print(f"  Val   : loss={val_loss:.4f}  acc={val_acc:.1%}")
        print(f"  Test  : loss={test_loss:.4f}  acc={test_acc:.1%}")

        y_pred = np.argmax(self.model.predict(X_test, verbose=0), axis=1)
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=PHRASES))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        # Save
        print(f"\n{'='*70}\nSaving ...\n{'='*70}")
        self.save()

        print(f"\n{'='*70}")
        print(f"DONE!  Test accuracy: {test_acc:.1%}")
        print(f"{'='*70}")
        print("\nNext: python run.py")


# ── Helpers ──────────────────────────────────────────────────────────

def _resample(seq: np.ndarray, target: int) -> np.ndarray:
    """Resample a sequence to `target` frames via linear interpolation."""
    n = len(seq)
    if n == target:
        return seq
    old_idx = np.linspace(0, n - 1, n)
    new_idx = np.linspace(0, n - 1, target)
    out = np.zeros((target, seq.shape[1]))
    for feat in range(seq.shape[1]):
        out[:, feat] = np.interp(new_idx, old_idx, seq[:, feat])
    return out


if __name__ == "__main__":
    Trainer().run()
