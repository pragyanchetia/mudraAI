"""Step 1: extract MediaPipe 3D hand landmarks and train the mudra classifier.

Pipeline:
  1. Extract normalized 21x3 landmarks from Sattriya images (cached to data/landmarks_cache.npz).
  2. Augment training landmarks with 3D viewpoint rotation, scale jitter, mirroring, and noise.
  3. Extract 100 rotation-invariant palm-frame features (features.py).
  4. Benchmark RBF-SVM, regularized MLP, regularized XGBoost, and a soft-voting Ensemble.
  5. Save the best model + LabelEncoder to models/mudra_tracker.joblib.
"""
import argparse
import os
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

import config as C
from features import (
    SoftVotingEnsemble,
    augment_landmarks_3d,
    extract_features,
    landmarks_to_array,
    normalize_landmarks,
)

IMG_EXT = (".jpg", ".jpeg", ".png")


def label_from_filename(name: str) -> str:
    parts = os.path.splitext(name)[0].split("_")
    label = parts[1] if len(parts) >= 2 else parts[0]
    return C.LABEL_FIXES.get(label, label)


def collect_images():
    X, y = [], []
    for item in sorted(os.listdir(C.DATASET_PATH)):
        path = C.DATASET_PATH / item
        if path.is_dir():
            for img in sorted(os.listdir(path)):
                if img.lower().endswith(IMG_EXT):
                    X.append(str(path / img))
                    y.append(C.LABEL_FIXES.get(item, item))
        elif item.lower().endswith(IMG_EXT):
            X.append(str(path))
            y.append(label_from_filename(item))
    return X, y


def detect_hand(hands, image):
    """Multi-pass MediaPipe detection with scale/pad, CLAHE, and horizontal flip fallbacks."""
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    def _run(img, flip=False):
        if flip:
            img = cv2.flip(img, 1)
        res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if res.multi_hand_landmarks:
            arr = landmarks_to_array(res.multi_hand_landmarks[0])
            if flip:
                arr[:, 0] = 1.0 - arr[:, 0]
            return arr
        return None

    for scale, pad in ((1, 0), (2, 200), (2, 100), (3, 300)):
        img = image
        if scale != 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if pad:
            img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        arr = _run(img, flip=False)
        if arr is not None:
            return arr

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    eq_bgr = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
    for scale, pad in ((2, 200), (3, 300)):
        img = cv2.resize(eq_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        arr = _run(img, flip=False)
        if arr is not None:
            return arr

    for scale, pad in ((2, 200), (3, 300)):
        img = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        arr = _run(img, flip=True)
        if arr is not None:
            return arr

    return None


def extract_or_load_landmarks(force_extract: bool = False):
    if C.LANDMARKS_CACHE.exists() and not force_extract:
        data = np.load(C.LANDMARKS_CACHE, allow_pickle=True)
        print(f"Loaded cached landmarks from {C.LANDMARKS_CACHE}")
        return (
            data["train_lm"], data["train_labels"],
            data["test_lm"], data["test_labels"],
            int(data["total_train"]), int(data["total_test"]),
        )

    X, y = collect_images()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE, stratify=y
    )
    print(f"Extracting MediaPipe landmarks from {len(X)} images ({len(X_train)} train / {len(X_test)} test)...")

    hands = mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=C.MP_DETECTION_CONFIDENCE,
    )

    def _process(paths, labels):
        lms, lbls = [], []
        for p, lbl in zip(paths, labels):
            img = cv2.imread(p)
            if img is None:
                continue
            arr = detect_hand(hands, img)
            if arr is None:
                continue
            norm = normalize_landmarks(arr)
            if norm is None:
                continue
            lms.append(norm)
            lbls.append(lbl)
        return np.array(lms, dtype=np.float32), np.array(lbls)

    try:
        train_lm, train_labels = _process(X_train, y_train)
        test_lm, test_labels = _process(X_test, y_test)
    finally:
        hands.close()

    np.savez_compressed(
        C.LANDMARKS_CACHE,
        train_lm=train_lm,
        train_labels=train_labels,
        test_lm=test_lm,
        test_labels=test_labels,
        total_train=len(X_train),
        total_test=len(X_test),
    )
    print(f"Cached landmarks to {C.LANDMARKS_CACHE}")
    return train_lm, train_labels, test_lm, test_labels, len(X_train), len(X_test)


def main():
    parser = argparse.ArgumentParser(description="Train MudraAI 3D landmark tracker")
    parser.add_argument("--force-extract", action="store_true", help="Re-run MediaPipe extraction")
    parser.add_argument("--aug-count", type=int, default=C.AUGMENTATION_COUNT)
    args = parser.parse_args()

    t0 = time.time()
    train_lm, train_labels, test_lm, test_labels, n_tr_tot, n_te_tot = extract_or_load_landmarks(
        force_extract=args.force_extract
    )
    print(
        f"Detected hands - Train: {len(train_lm)}/{n_tr_tot} ({len(train_lm)/n_tr_tot*100:.1f}%) | "
        f"Test: {len(test_lm)}/{n_te_tot} ({len(test_lm)/n_te_tot*100:.1f}%)"
    )

    encoder = LabelEncoder()
    y_train_orig = encoder.fit_transform(train_labels)
    y_test = encoder.transform(test_labels)
    classes = list(encoder.classes_)

    rng = np.random.default_rng(C.RANDOM_STATE)
    X_train_list, y_train_list = [], []
    for lm, lbl in zip(train_lm, y_train_orig):
        X_train_list.append(extract_features(lm))
        y_train_list.append(lbl)

        mirrored = lm.copy()
        mirrored[:, 0] = -mirrored[:, 0]
        X_train_list.append(extract_features(mirrored))
        y_train_list.append(lbl)

        for _ in range(args.aug_count):
            aug = augment_landmarks_3d(lm, rng)
            X_train_list.append(extract_features(aug))
            y_train_list.append(lbl)

    X_train = np.array(X_train_list, dtype=np.float32)
    y_train = np.array(y_train_list, dtype=np.int64)
    X_test = np.array([extract_features(lm) for lm in test_lm], dtype=np.float32)
    print(f"Feature matrices - Train: {X_train.shape} | Test: {X_test.shape}")

    print("\nTraining RBF-SVM...")
    svm_clf = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=15.0, gamma="scale", probability=True, random_state=C.RANDOM_STATE),
    )
    svm_clf.fit(X_train, y_train)
    svm_acc = accuracy_score(y_test, svm_clf.predict(X_test))
    print(f"  RBF-SVM test accuracy:  {svm_acc * 100:.2f}%")

    print("Training Regularized MLP...")
    mlp_clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(256, 128),
            alpha=1e-3,
            batch_size=64,
            learning_rate_init=1e-3,
            max_iter=200,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=C.RANDOM_STATE,
        ),
    )
    mlp_clf.fit(X_train, y_train)
    mlp_acc = accuracy_score(y_test, mlp_clf.predict(X_test))
    print(f"  MLP test accuracy:      {mlp_acc * 100:.2f}%")

    print("Training Regularized XGBoost...")
    xgb_clf = xgb.XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=2,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=2.0,
        objective="multi:softprob",
        num_class=len(classes),
        eval_metric="mlogloss",
        random_state=C.RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_clf.fit(X_train, y_train)
    xgb_acc = accuracy_score(y_test, xgb_clf.predict(X_test))
    print(f"  XGBoost test accuracy:  {xgb_acc * 100:.2f}%")

    ensemble = SoftVotingEnsemble([svm_clf, mlp_clf, xgb_clf], weights=[0.40, 0.35, 0.25])
    ens_acc = accuracy_score(y_test, ensemble.predict(X_test))
    print(f"  Ensemble test accuracy: {ens_acc * 100:.2f}%")

    candidates = [
        ("RBF-SVM", svm_clf, svm_acc),
        ("Ensemble(SVM+MLP+XGB)", ensemble, ens_acc),
        ("MLP", mlp_clf, mlp_acc),
        ("XGBoost", xgb_clf, xgb_acc),
    ]
    best_name, best_model, best_acc = max(candidates, key=lambda item: item[2])
    print(f"\nSelected best model: {best_name} ({best_acc * 100:.2f}% test accuracy)\n")
    print(classification_report(y_test, best_model.predict(X_test), target_names=classes, zero_division=0))

    bundle = {
        "model_name": best_name,
        "classifier": best_model,
        "encoder": encoder,
        "test_accuracy": float(best_acc),
        "num_features": X_train.shape[1],
    }
    joblib.dump(bundle, C.MODEL_PATH)
    print(f"Saved model bundle to {C.MODEL_PATH} (elapsed: {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
