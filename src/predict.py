"""Predict a mask for EVERY frame of every test video and write the Kaggle CSV.

Uses the weights saved by train.py (outputs/checkpoints/<RUN_NAME>.pt).
Output: outputs/submissions/<RUN_NAME>.csv + a visual check image.
"""
import os
import pickle, gzip
import numpy as np
import pandas as pd
import cv2
import torch
import matplotlib.pyplot as plt

from model import UNet
from paths import TEST_PKL, CHECKPOINTS_DIR, SUBMISSIONS_DIR

RUN_NAME = "unet_double_conv_v1"          # the run to predict with: same name as in train.py
CHECKPOINT = CHECKPOINTS_DIR / f"{RUN_NAME}.pt"
SUBMISSION_NAME = RUN_NAME           # the CSV gets the name of the run it comes from
SIZE = 256                           # must be the size the model was trained on
BATCH_SIZE = 16                      # frames sent to the model at once (only speed matters here)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_zipped_pickle(filename):
    with gzip.open(filename, 'rb') as f:
        return pickle.load(f)


@torch.no_grad()  # prediction only: no gradients needed
def predict_video(model, video):
    """video: (H, W, n_frames) uint8  ->  mask: (H, W, n_frames) bool, same shape as the video."""
    H, W, n_frames = video.shape

    # 1) Same preprocessing as in training (prepare_data.py + MitralDataset):
    #    resize every frame to 256x256, scale to 0..1, shape (n_frames, 1, 256, 256)
    frames = [cv2.resize(video[:, :, f], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
              for f in range(n_frames)]
    x = torch.from_numpy(np.stack(frames)).float().div(255.0).unsqueeze(1)

    # 2) Run the model by batches of frames, keep the probabilities (sigmoid of the scores)
    probs = []
    for i in range(0, n_frames, BATCH_SIZE):
        logits = model(x[i:i + BATCH_SIZE].to(device))
        probs.append(torch.sigmoid(logits).cpu())
    probs = torch.cat(probs)[:, 0].numpy()          # (n_frames, 256, 256) float in [0, 1]

    # 3) Back to the ORIGINAL size of the video.
    #    We resize the probabilities (smooth) and only THEN threshold at 0.5:
    #    smoother borders than resizing an already binary mask.
    #    cv2.resize wants (width, height) -> (W, H), NOT (H, W)!
    mask = np.zeros((H, W, n_frames), dtype=bool)
    for f in range(n_frames):
        prob_full = cv2.resize(probs[f], (W, H), interpolation=cv2.INTER_LINEAR)
        mask[:, :, f] = prob_full > 0.5
    return mask


def mask_to_runs(mask):
    """Encode a mask in the Kaggle format: list of (start, length) runs of 1s
    in the flattened mask (same idea as get_sequences in task3.ipynb, but vectorized).

    Note: mask has shape (H, W, n_frames) and numpy flattens the LAST axis fastest,
    so consecutive indices = the same pixel in consecutive frames.
    """
    flat = mask.flatten().astype(np.int8)
    # Pad with a 0 at both ends so every run has a clear start and end
    padded = np.concatenate([[0], flat, [0]])
    changes = np.diff(padded)              # +1 where a run of 1s starts, -1 just after it ends
    starts = np.where(changes == 1)[0]     # index of the first 1 of each run
    ends = np.where(changes == -1)[0]      # index just after the last 1 of each run
    return starts, ends - starts


def runs_to_mask(starts, lengths, shape):
    """Inverse of mask_to_runs: used only to check that the encoding is correct."""
    flat = np.zeros(np.prod(shape), dtype=bool)
    for s, l in zip(starts, lengths):
        flat[s:s + l] = True
    return flat.reshape(shape)


# ---------------------------------------------------------------------------
# Load the trained model
# ---------------------------------------------------------------------------
model = UNet().to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))  # put the saved weights back
model.eval()  # evaluation mode: BatchNorm uses the statistics learned in training

# ---------------------------------------------------------------------------
# Predict every test video and build the CSV rows
# ---------------------------------------------------------------------------
test = load_zipped_pickle(TEST_PKL)
ids, values = [], []
examples = []  # a few (frame, mask) to look at afterwards

for video_dict in test:
    name, video = video_dict['name'], video_dict['video']
    mask = predict_video(model, video)

    starts, lengths = mask_to_runs(mask)
    # Safety check: decoding our runs must give back exactly the same mask
    assert (runs_to_mask(starts, lengths, mask.shape) == mask).all()

    for s, l in zip(starts, lengths):
        ids.append(f"{name}_{len(ids)}")    # unique id: name + a running counter
        values.append([int(s), int(l)])     # pandas writes it as "[start, length]"

    print(f"{name}: {video.shape} -> {len(starts)} runs, "
          f"valve = {100 * mask.mean():.2f}% of the pixels")
    examples.append((name, video[:, :, 0], mask[:, :, 0]))

os.makedirs(SUBMISSIONS_DIR, exist_ok=True)
out_path = SUBMISSIONS_DIR / f"{SUBMISSION_NAME}.csv"
pd.DataFrame({"id": ids, "value": values}).to_csv(out_path, index=False)
print(f"\n{len(ids)} rows written to {out_path}")

# ---------------------------------------------------------------------------
# Visual check: first frame of 8 test videos with the predicted mask in red
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, (name, frame, m) in zip(axes.flat, examples[:8]):
    ax.imshow(frame, cmap='gray')
    ax.imshow(np.ma.masked_where(~m, m), cmap='autumn', alpha=0.6)
    ax.set_title(name, fontsize=9)
    ax.axis('off')
plt.tight_layout()
plt.savefig(SUBMISSIONS_DIR / f"{SUBMISSION_NAME}_check.png", dpi=80)
print(f"visual check saved to {SUBMISSIONS_DIR / (SUBMISSION_NAME + '_check.png')}")
