import pickle, gzip
from pathlib import Path
import numpy as np


def load_zipped_pickle(filename):
    # The .pkl files are gzip-compressed pickles: open with gzip, then unpickle
    with gzip.open(filename, 'rb') as f:
        return pickle.load(f)


RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"  # project/data/raw
train = load_zipped_pickle(RAW_DIR / "train.pkl")
test = load_zipped_pickle(RAW_DIR / "test.pkl")

print("=== TRAIN ===")
for d in train:
    h, w, n = d['video'].shape
    # Fraction of pixels that belong to the valve, averaged over the labeled frames
    valve_frac = d['label'][:, :, d['frames']].mean()
    print(f"{d['name']:12s} {d['dataset']:8s} size={h}x{w} frames={n:4d} "
          f"valve={100 * valve_frac:.2f}%")

print("\n=== TEST ===")
for d in test:
    h, w, n = d['video'].shape
    print(f"{d['name']:14s} size={h}x{w} frames={n:4d}")

# Small summary: how many videos come from each source
n_expert = sum(d['dataset'] == 'expert' for d in train)
print(f"\nTrain: {n_expert} expert, {len(train) - n_expert} amateur, test: {len(test)}")
