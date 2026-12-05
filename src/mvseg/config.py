"""Paths and settings shared by the whole project, in ONE place.

Paths are built from the location of THIS file, not from the folder you run the
command from, so the scripts work from anywhere.
"""
from pathlib import Path

# Size of the images given to the U-Net. Used by BOTH data preparation and prediction:
# keeping it in one place guarantees they always match.
SIZE = 256

# This file is project/src/mvseg/config.py -> go up 3 levels to reach the project folder
ROOT = Path(__file__).resolve().parents[2]

# Data
RAW_DIR = ROOT / "data" / "raw"                 # original course files, never modified
TRAIN_PKL = RAW_DIR / "train.pkl"
TEST_PKL = RAW_DIR / "test.pkl"
PROCESSED_DIR = ROOT / "data" / "processed"     # data prepared by scripts/prepare_data.py
TRAIN_NPZ = PROCESSED_DIR / f"train_{SIZE}.npz"

# Results
OUTPUTS_DIR = ROOT / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"   # trained weights (.pt)
SUBMISSIONS_DIR = OUTPUTS_DIR / "submissions"   # Kaggle CSV files
FIGURES_DIR = OUTPUTS_DIR / "figures"           # visual checks and training curves
LOGS_DIR = OUTPUTS_DIR / "logs"                 # per-epoch numbers of every training run (.csv)
