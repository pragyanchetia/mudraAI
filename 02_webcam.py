"""Step 2: real-time webcam mudra tracker.

Features:
  - MediaPipe 21 3D landmarks -> canonical palm-frame alignment -> 100 geometric features
  - Exponential Moving Average (EMA) probability smoothing
  - Motion/velocity gating (ignores rapid hand transitions between mudras)
  - Label hysteresis / stability lock (eliminates frame-to-frame flicker)
  - Top-3 live candidate bars + FPS counter

Keys:
  t       = toggle stability lock & motion gating
  q / ESC = quit
"""
import sys
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np

import config as C
from features import extract_features, landmarks_to_array, normalize_landmarks


class RealTimeTracker:
    """EMA smoothing + motion velocity gating + label hysteresis for live tracking."""

    def __init__(self, ema_alpha=0.35, lock_frames=3, fast_switch_conf=0.82, motion_thresh=0.045):
        self.ema_alpha = ema_alpha
        self.lock_frames = lock_frames
        self.fast_switch_conf = fast_switch_conf
        self.motion_thresh = motion_thresh
        self.reset()

    def reset(self):
        self.ema_probs = None
        self.prev_pts = None
        self.locked_idx = None
        self.candidate_idx = None
        self.candidate_streak = 0

    def is_moving_fast(self, hand_landmarks) -> bool:
        if hand_landmarks is None:
            self.prev_pts = None
            return False
        pts = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark], dtype=np.float32)
        if self.prev_pts is None:
            self.prev_pts = pts
            return False
        vel = float(np.mean(np.linalg.norm(pts - self.prev_pts, axis=1)))
        self.prev_pts = pts
        return vel > self.motion_thresh

    def update(self, probs: np.ndarray, use_stability: bool = True):
        if not use_stability:
            return int(np.argmax(probs)), probs

        if self.ema_probs is None or self.ema_probs.shape != probs.shape:
            self.ema_probs = probs.copy()
        else:
            self.ema_probs = self.ema_alpha * probs + (1.0 - self.ema_alpha) * self.ema_probs

        top_idx = int(np.argmax(self.ema_probs))
        top_conf = float(self.ema_probs[top_idx])

        if self.locked_idx is None:
            self.locked_idx = top_idx
            self.candidate_idx = top_idx
            self.candidate_streak = self.lock_frames
            return self.locked_idx, self.ema_probs

        if top_idx == self.locked_idx:
            self.candidate_idx = top_idx
            self.candidate_streak = 0
        else:
            if top_idx == self.candidate_idx:
                self.candidate_streak += 1
            else:
                self.candidate_idx = top_idx
                self.candidate_streak = 1

            if self.candidate_streak >= self.lock_frames or top_conf >= self.fast_switch_conf:
                self.locked_idx = top_idx
                self.candidate_streak = 0

        return self.locked_idx, self.ema_probs


def load_model():
    if not C.MODEL_PATH.exists():
        print(f"Model not found at {C.MODEL_PATH}. Run 01_train.py first.")
        sys.exit(1)
    bundle = joblib.load(C.MODEL_PATH)
    classes = list(bundle["encoder"].classes_)
    print(f"Loaded {bundle.get('model_name', 'MudraAI')} ({len(classes)} classes)")
    return bundle["classifier"], classes, bundle.get("model_name", "RBF-SVM")


def draw_top3_bars(frame, classes, probs, top_k=3):
    if probs is None or len(probs) == 0:
        return
    top_indices = np.argsort(probs)[::-1][:top_k]
    x0, y0 = 14, 104
    bar_w = 135
    for rank, idx in enumerate(top_indices):
        y = y0 + rank * 24
        p = float(probs[idx])
        cv2.rectangle(frame, (x0, y), (x0 + 240, y + 20), (25, 25, 25), -1)
        fill_color = (0, 190, 0) if rank == 0 else (160, 160, 160)
        cv2.rectangle(frame, (x0 + 100, y + 4), (x0 + 100 + int(bar_w * p), y + 16), fill_color, -1)
        cv2.putText(
            frame, f"{classes[idx][:11]:11s}", (x0 + 5, y + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame, f"{p*100:4.0f}%", (x0 + 198, y + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (230, 230, 230), 1, cv2.LINE_AA,
        )


def main():
    classifier, classes, model_name = load_model()
    use_stability = True
    tracker = RealTimeTracker()

    mp_hands, mp_draw = mp.solutions.hands, mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not access the webcam.")
        sys.exit(1)

    prev_t = time.time()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        dt = now - prev_t
        prev_t = now
        if dt > 0:
            fps = 0.85 * fps + 0.15 * (1.0 / dt)

        frame = cv2.flip(frame, 1)
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hl = res.multi_hand_landmarks[0] if res.multi_hand_landmarks else None

        text, color = "No hand detected", (128, 128, 128)
        top_probs = None

        moving = tracker.is_moving_fast(hl) if use_stability else False

        if hl is not None:
            mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
            if moving and tracker.locked_idx is not None:
                text = f"{classes[tracker.locked_idx]} (moving...)"
                color = (220, 200, 0)
                top_probs = tracker.ema_probs
            else:
                norm = normalize_landmarks(landmarks_to_array(hl))
                if norm is not None:
                    x = extract_features(norm).reshape(1, -1)
                    probs = classifier.predict_proba(x)[0]
                    idx, smooth_probs = tracker.update(probs, use_stability)
                    conf = smooth_probs[idx] * 100
                    text = f"{classes[idx]} ({conf:.1f}%)"
                    color = (0, 200, 0) if conf >= 55 else (0, 165, 255)
                    top_probs = smooth_probs
        else:
            tracker.reset()

        w = frame.shape[1]
        cv2.rectangle(frame, (10, 10), (w - 10, 92), (20, 20, 20), -1)
        cv2.rectangle(frame, (10, 10), (w - 10, 92), color, 2)
        cv2.putText(frame, text, (25, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        cv2.putText(
            frame, f"{fps:4.1f} FPS", (w - 105, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 180, 180), 1, cv2.LINE_AA,
        )
        status = f"Model: {model_name} | Stability lock: {'ON' if use_stability else 'OFF'} (t) | q: quit"
        cv2.putText(
            frame, status, (22, 76),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
        )

        draw_top3_bars(frame, classes, top_probs)
        cv2.imshow("MudraAI - Live", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("t"):
            use_stability = not use_stability
            tracker.reset()

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
