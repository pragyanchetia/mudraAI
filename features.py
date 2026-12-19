"""Rotation-invariant 3D palm-frame landmark alignment and 100 geometric features.

Used by both 01_train.py and 02_webcam.py so training and live inference
compute identical features:
  - 60 canonical 3D palm-frame coordinates (landmarks 1..20)
  - 15 joint & wrist angles
  - 10 pairwise fingertip distances (all pairs)
  -  5 fingertip-to-wrist distances (curl)
  -  5 fingertip-to-MCP distances
  -  5 finger extension ratios (straightness vs. curl)
"""
import numpy as np

ANGLE_TRIPLETS = [
    # Finger joints (thumb..pinky, 2 per finger)
    (2, 3, 4), (1, 2, 3),
    (6, 7, 8), (5, 6, 7),
    (10, 11, 12), (9, 10, 11),
    (14, 15, 16), (13, 14, 15),
    (18, 19, 20), (17, 18, 19),
    # Base knuckle splay at wrist
    (5, 0, 9), (9, 0, 13), (13, 0, 17),
    # Thumb-to-palm & thumb-index opening
    (0, 1, 2), (4, 0, 8),
]

FINGERTIPS = [4, 8, 12, 16, 20]

ALL_TIP_PAIRS = [
    (4, 8), (4, 12), (4, 16), (4, 20),
    (8, 12), (8, 16), (8, 20),
    (12, 16), (12, 20),
    (16, 20),
]

TIP_TO_MCP = [(4, 5), (8, 5), (12, 9), (16, 13), (20, 17)]

FINGER_CHAINS = [
    (1, 2, 3, 4),      # thumb
    (5, 6, 7, 8),      # index
    (9, 10, 11, 12),   # middle
    (13, 14, 15, 16),  # ring
    (17, 18, 19, 20),  # pinky
]

NUM_FEATURES = (
    60
    + len(ANGLE_TRIPLETS)
    + len(ALL_TIP_PAIRS)
    + len(FINGERTIPS)
    + len(TIP_TO_MCP)
    + len(FINGER_CHAINS)
)  # 100


def landmarks_to_array(hand_landmarks) -> np.ndarray:
    """MediaPipe hand landmarks -> (21, 3) float32 numpy array."""
    return np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32)


def normalize_landmarks(landmarks: np.ndarray):
    """Translate to wrist origin and scale by max Euclidean distance from wrist."""
    rel = landmarks - landmarks[0]
    max_dist = float(np.max(np.linalg.norm(rel, axis=1)))
    if max_dist < 1e-6:
        return None
    return rel / max_dist


def align_to_palm_frame(norm_lm: np.ndarray) -> np.ndarray:
    """Rotate normalized (21, 3) landmarks into a canonical palm coordinate frame:
      - Origin: wrist (0)
      - Y-axis: wrist (0) -> middle MCP (9)
      - Z-axis: palm normal (Y x (index_mcp -> pinky_mcp))
      - X-axis: Y x Z (across the palm)
    """
    y_vec = norm_lm[9] - norm_lm[0]
    y_norm = np.linalg.norm(y_vec)
    if y_norm < 1e-6:
        return norm_lm
    y_axis = y_vec / y_norm

    across = norm_lm[17] - norm_lm[5]
    z_vec = np.cross(y_axis, across)
    z_norm = np.linalg.norm(z_vec)
    if z_norm < 1e-6:
        return norm_lm
    z_axis = z_vec / z_norm

    x_axis = np.cross(y_axis, z_axis)
    x_norm = np.linalg.norm(x_axis)
    if x_norm < 1e-6:
        return norm_lm
    x_axis = x_axis / x_norm

    rot = np.stack([x_axis, y_axis, z_axis], axis=0)
    return (norm_lm @ rot.T).astype(np.float32)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba, bc = a - b, c - b
    n1, n2 = float(np.linalg.norm(ba)), float(np.linalg.norm(bc))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = float(np.dot(ba, bc) / (n1 * n2))
    return float(np.arccos(np.clip(cos, -1.0, 1.0)))


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def extract_features(norm_lm: np.ndarray) -> np.ndarray:
    """Extract 100 rotation-invariant geometric features from normalized (21, 3) landmarks."""
    aligned = align_to_palm_frame(norm_lm)

    coords = aligned[1:].reshape(-1).tolist()
    angles = [_angle(aligned[a], aligned[b], aligned[c]) for a, b, c in ANGLE_TRIPLETS]
    tip_pairs = [_dist(aligned[a], aligned[b]) for a, b in ALL_TIP_PAIRS]
    tip_wrist = [_dist(aligned[0], aligned[t]) for t in FINGERTIPS]
    tip_mcp = [_dist(aligned[a], aligned[b]) for a, b in TIP_TO_MCP]

    ext_ratios = []
    for p0, p1, p2, p3 in FINGER_CHAINS:
        chain_len = (
            _dist(aligned[p0], aligned[p1])
            + _dist(aligned[p1], aligned[p2])
            + _dist(aligned[p2], aligned[p3])
        )
        direct = _dist(aligned[p0], aligned[p3])
        ext_ratios.append(direct / chain_len if chain_len > 1e-6 else 0.0)

    feat = np.array(
        coords + angles + tip_pairs + tip_wrist + tip_mcp + ext_ratios,
        dtype=np.float32,
    )
    assert feat.shape == (NUM_FEATURES,), f"Expected {NUM_FEATURES}, got {feat.shape}"
    return feat


def augment_landmarks_3d(
    norm_lm: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.008,
    max_angle_deg: float = 20.0,
    mirror_prob: float = 0.5,
) -> np.ndarray:
    """Apply 3D viewpoint rotation, scale jitter, optional left/right mirror,
    and Gaussian landmark noise."""
    lm = norm_lm.copy()

    if rng.random() < mirror_prob:
        lm[:, 0] = -lm[:, 0]

    rx, ry, rz = np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg, size=3))
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    lm = lm @ (Rz @ Ry @ Rx).T

    scale_jitter = rng.uniform(0.94, 1.06, size=(1, 3)).astype(np.float32)
    lm = lm * scale_jitter
    lm = lm + rng.normal(0.0, noise_std, size=lm.shape).astype(np.float32)

    normed = normalize_landmarks(lm)
    return normed if normed is not None else norm_lm


class SoftVotingEnsemble:
    """Weighted soft-voting ensemble over fitted classifiers."""

    def __init__(self, models, weights=None):
        self.models = models
        if weights is None:
            self.weights = np.ones(len(models), dtype=np.float64) / len(models)
        else:
            w = np.asarray(weights, dtype=np.float64)
            self.weights = w / w.sum()

    def predict_proba(self, X):
        return sum(w * m.predict_proba(X) for w, m in zip(self.weights, self.models))

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
