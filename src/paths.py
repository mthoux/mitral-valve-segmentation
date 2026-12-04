"""All the file paths of the project, in one place.

Paths are built from the location of THIS file, not from the folder you run the
command from, so `python src/train.py` works from anywhere.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # the project folder (parent of src/)

# Data
RAW_DIR = ROOT / "data" / "raw"                 # original course files, never modified
TRAIN_PKL = RAW_DIR / "train.pkl"
TEST_PKL = RAW_DIR / "test.pkl"
PROCESSED_DIR = ROOT / "data" / "processed"     # data prepared by prepare_data.py
TRAIN_NPZ = PROCESSED_DIR / "train_256.npz"

# Results
OUTPUTS_DIR = ROOT / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"   # trained weights (.pt)
SUBMISSIONS_DIR = OUTPUTS_DIR / "submissions"   # Kaggle CSV files
FIGURES_DIR = OUTPUTS_DIR / "figures"           # visual checks and training curves
LOGS_DIR = OUTPUTS_DIR / "logs"                 # per-epoch numbers of every training run (.csv)
