# MudraAI

Real-time recognition of classical Sattriya dance hand mudras (29 classes) from a webcam using **MediaPipe** 3D hand landmarks, **canonical palm-frame alignment**, **100 geometric features**, and a calibrated **RBF-SVM** classifier with motion-aware real-time tracking.

## How it works

1. **MediaPipe Hands** extracts 21 3D hand landmarks `(x, y, z)`.
2. **Normalization & Palm-Frame Alignment** (`features.py`): translates landmarks to wrist origin, scales by hand size, and rotates into a canonical 3D palm coordinate frame so predictions are invariant to hand position, distance, and tilt.
3. **100 Geometric Features**: 60 canonical 3D coordinates, 15 joint/wrist angles, all 10 pairwise fingertip distances, 5 fingertip-to-wrist curl distances, 5 tip-to-MCP distances, and 5 finger extension ratios.
4. **3D Viewpoint Augmentation**: during training, landmarks are augmented with random 3D rotations, scale jitter, left/right mirroring, and Gaussian noise for real-webcam generalization.
5. **Classifier & Real-Time Tracking**: benchmarks RBF-SVM, MLP, regularized XGBoost, and a soft-voting ensemble, saving the best model (**RBF-SVM**, **86.59%** accuracy on 246 unseen test hands, 0.86 macro F1). The live webcam demo adds EMA smoothing, velocity gating, label hysteresis, and top-3 confidence bars.

## Setup

Python 3.11.

```powershell
pip install -r requirements.txt
```

Place the Sattriya dataset folder next to `final/` (path configured in `config.py`).

## Running it

```powershell
cd D:\PROJECTS\mudraAI\final
python 01_train.py    # extract/cache landmarks & train models -> models/mudra_tracker.joblib
python 02_webcam.py   # launch real-time webcam tracker
```

**Webcam keys:** `t` toggles stability lock & motion gating, `q` or `Esc` quits.

## Files

- `config.py` — paths and training settings
- `features.py` — palm-frame alignment, 100 geometric features, and 3D augmentation
- `01_train.py` — landmark extraction (with caching) and classifier training/benchmarking
- `02_webcam.py` — real-time webcam tracker with EMA smoothing, motion gating, and top-3 bars
- `data/landmarks_cache.npz` — cached normalized 3D landmarks
- `models/mudra_tracker.joblib` — trained classifier bundle

## Notes

- `mediapipe==0.10.21` is pinned on purpose (newer 1.x versions removed `mp.solutions.hands`).
- See `DOCUMENTATION.md` for a detailed walkthrough.
