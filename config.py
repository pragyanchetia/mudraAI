"""Shared configuration for MudraAI."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

# Sattriya dataset (flat folder: P<person>_<Mudra>_<n|d>_<index>.jpg)
DATASET_PATH = (
    PROJECT_ROOT
    / "Sattriya_Size-Norm_Gray_Image_Dataset-20251013T134943Z-1-001"
    / "Sattriya_Size-Norm_Gray_Image_Dataset"
)

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

LANDMARKS_CACHE = DATA_DIR / "landmarks_cache.npz"
MODEL_PATH = MODELS_DIR / "mudra_tracker.joblib"

# Dataset & training settings
TEST_SIZE = 0.2
RANDOM_STATE = 42
AUGMENTATION_COUNT = 10
MP_DETECTION_CONFIDENCE = 0.2

# Typos in dataset filenames -> canonical label
LABEL_FIXES = {"Sarpashiran": "Sarpashira"}
