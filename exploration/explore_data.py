import numpy as np

from mvseg.config import TRAIN_PKL, TEST_PKL
from mvseg.io import load_zipped_pickle


train = load_zipped_pickle(TRAIN_PKL)
test = load_zipped_pickle(TEST_PKL)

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
