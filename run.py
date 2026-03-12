#!/usr/bin/env python3
"""
CommuniGate ISL -- Indian Sign Language Recognition

OpenCV-based inference application.  No Streamlit, no browser.

Controls:
    SPACE  - Start / stop recording a gesture sequence
    C      - Clear buffer & prediction
    Q      - Quit

Usage:
    python run.py
    python run.py --camera 1          # use a different camera index
    python run.py --width 640         # override camera resolution
"""

import argparse
import platform
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

from src.prediction.sequence_predictor import (
    SequencePredictor,
    SEQUENCE_LENGTH,
)

# ── Colours (BGR) ────────────────────────────────────────────────────
BLACK  = (0, 0, 0)
WHITE  = (255, 255, 255)
GREEN  = (0, 220, 0)
YELLOW = (0, 220, 220)
RED    = (0, 0, 220)
GREY   = (160, 160, 160)
DARK   = (30, 30, 30)

# ── States ───────────────────────────────────────────────────────────
STATE_IDLE      = "idle"       # Waiting for user to press SPACE
STATE_RECORDING = "recording"  # Actively buffering frames
STATE_RESULT    = "result"     # Showing prediction result


def open_camera(index: int, width: int | None = None) -> cv2.VideoCapture:
    """Open camera with platform-optimal backend."""
    backend = cv2.CAP_ANY
    if platform.system() == "Windows":
        backend = cv2.CAP_DSHOW  # DirectShow — much lower latency than MSMF

    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {index}")
        sys.exit(1)

    # Sensible resolution — no need for 720p for landmark extraction
    w = width or 640
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(w * 3 / 4))
    cap.set(cv2.CAP_PROP_FPS, 30)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera {index} opened: {actual_w}x{actual_h}")
    return cap


def draw_hud(frame: np.ndarray, state: str, predictor: SequencePredictor,
             phrase: str | None, confidence: float, fps: float):
    """Draw heads-up display overlay on the frame."""
    h, w = frame.shape[:2]

    # ── Top bar ──────────────────────────────────────────────────────
    bar_h = 130
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), DARK, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    y = 28

    # Title
    cv2.putText(frame, "CommuniGate ISL", (14, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    cv2.putText(frame, f"FPS: {fps:.0f}", (w - 110, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1)
    y += 32

    # State + buffer bar
    if state == STATE_IDLE:
        cv2.putText(frame, "Ready -- press SPACE to record", (14, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREY, 1)
    elif state == STATE_RECORDING:
        buf = predictor.buffer_len
        pct = buf / SEQUENCE_LENGTH
        # Progress bar
        bar_x, bar_w = 14, w - 28
        bar_y = y - 12
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 18), GREY, 1)
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + int(bar_w * pct), bar_y + 18), GREEN, -1)
        cv2.putText(frame, f"Recording  {buf}/{SEQUENCE_LENGTH}",
                    (bar_x + 6, bar_y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
    elif state == STATE_RESULT:
        buf = predictor.buffer_len
        pct = buf / SEQUENCE_LENGTH
        bar_x, bar_w = 14, w - 28
        bar_y = y - 12
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 18), GREY, 1)
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + int(bar_w * pct), bar_y + 18), GREEN, -1)
        cv2.putText(frame, f"Recording  {buf}/{SEQUENCE_LENGTH}",
                    (bar_x + 6, bar_y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)

    y += 28

    # Prediction
    if phrase:
        col = GREEN if confidence >= 0.70 else YELLOW
        cv2.putText(frame, phrase, (14, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2)
        cv2.putText(frame, f"{confidence:.0%}", (w - 80, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
    y += 28

    # ── Bottom help bar ──────────────────────────────────────────────
    help_text = "SPACE: Start/Stop  |  C: Clear  |  Q: Quit"
    cv2.putText(frame, help_text, (14, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1)


def main():
    parser = argparse.ArgumentParser(description="CommuniGate ISL Recognition")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--width", type=int, default=None,
                        help="Camera width (default 640)")
    args = parser.parse_args()

    # ── Initialise ───────────────────────────────────────────────────
    print("=" * 60)
    print("CommuniGate ISL -- Indian Sign Language Recognition")
    print("=" * 60)

    predictor = SequencePredictor()
    cap = open_camera(args.camera, args.width)

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    state = STATE_IDLE
    phrase: str | None = None
    confidence = 0.0
    fps = 0.0
    t_prev = time.perf_counter()

    print("\nControls:")
    print("  SPACE  Start / stop recording")
    print("  C      Clear buffer & prediction")
    print("  Q      Quit\n")

    # ── Main loop ────────────────────────────────────────────────────
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera read failed.")
                break

            # FPS calculation
            t_now = time.perf_counter()
            dt = t_now - t_prev
            fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-6))
            t_prev = t_now

            # MediaPipe expects RGB, unflipped
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            # Draw hand landmarks
            if results.multi_hand_landmarks:
                for hand_lm in results.multi_hand_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame, hand_lm,
                        mp.solutions.hands.HAND_CONNECTIONS,
                        mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
                        mp.solutions.drawing_styles.get_default_hand_connections_style(),
                    )

            # ── State machine ────────────────────────────────────────
            if state == STATE_RECORDING or state == STATE_RESULT:
                landmarks = predictor.extract_landmarks_from_result(results)
                predictor.feed_frame(landmarks)

                # Predict every time buffer is full (sliding window)
                if predictor.buffer_full:
                    pred, conf = predictor.predict()
                    if pred is not None:
                        phrase = pred
                        confidence = conf
                        state = STATE_RESULT

            # Flip for mirror-view display only (after landmark extraction)
            display = cv2.flip(frame, 1)

            # Draw HUD
            draw_hud(display, state, predictor, phrase, confidence, fps)

            cv2.imshow("CommuniGate ISL", display)

            # ── Keyboard ─────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                if state == STATE_IDLE:
                    # Start recording
                    predictor.clear()
                    phrase = None
                    confidence = 0.0
                    state = STATE_RECORDING
                    print("Recording started ...")
                elif state in (STATE_RECORDING, STATE_RESULT):
                    # Stop recording, go back to idle
                    state = STATE_IDLE
                    print("Recording stopped.")
            elif key == ord("c"):
                predictor.clear()
                phrase = None
                confidence = 0.0
                state = STATE_IDLE
                print("Cleared.")

    except KeyboardInterrupt:
        pass
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()
        print("Goodbye.")


if __name__ == "__main__":
    main()
