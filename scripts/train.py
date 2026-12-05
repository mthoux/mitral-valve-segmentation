"""Train the U-Net on the prepared data.

After every epoch: compute the validation IoU (median over the validation videos) and save the weights if it is the best score so far.
"""
import os
import time
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from torch.utils.data import DataLoader

from mvseg.config import CHECKPOINTS_DIR, LOGS_DIR, FIGURES_DIR
from mvseg.data import load_split, MitralDataset
from mvseg.losses import SegmentationLoss, iou, logits_to_mask
from mvseg.model import UNet

# ---------------------------------------------------------------------------
# Settings (hyperparameters): change them here to run other experiments
# ---------------------------------------------------------------------------
RUN_NAME = "unet_double_conv_v1"  # CHANGE IT for every new run (same name in predict.py and EXPERIMENTS.md)
LIVE_VIEW = False     # True: window showing the predicted masks after every epoch + GIF at the end
EPOCHS = 40         # number of full passes over the training data
BATCH_SIZE = 8       # pairs per batch
LR = 1e-3            # learning rate: size of each weight update
SEED = 0             # fixes the random weights init and the shuffling -> reproducible runs
CHECKPOINT = CHECKPOINTS_DIR / f"{RUN_NAME}.pt"   # one weights file per run, never overwritten by another run

torch.manual_seed(SEED)

# GPU of the Mac (MPS) if available, otherwise CPU
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("device:", device)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
train_images, train_masks, val_images, val_masks, val_names = load_split()

# Training: shuffled at every epoch
train_loader = DataLoader(MitralDataset(train_images, train_masks), batch_size=BATCH_SIZE, shuffle=True)
# Validation: never shuffled, so prediction i still matches val_names[i]
val_loader = DataLoader(MitralDataset(val_images, val_masks), batch_size=BATCH_SIZE, shuffle=False)

# ---------------------------------------------------------------------------
# Model, loss, optimizer
# ---------------------------------------------------------------------------
model = UNet().to(device)          # move all the weights to the GPU
loss_fn = SegmentationLoss()       # BCE + Dice
# Adam gets the list of ALL the weights it is allowed to modify
optimizer = torch.optim.Adam(model.parameters(), lr=LR)


def train_one_epoch():
    """One pass over the training data. Returns the average training loss."""
    model.train()  # training mode: BatchNorm uses the statistics of the current batch
    total_loss = 0.0

    for images, masks in train_loader:
        # Model and data must be on the same device
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad()            # 1. erase the gradients of the previous batch
        logits = model(images)           # 2. forward: predict (N, 1, 256, 256) scores
        loss = loss_fn(logits, masks)    # 3. how wrong is the prediction?
        loss.backward()                  # 4. backward: gradient of the loss for every weight
        optimizer.step()                 # 5. update every weight a little, against its gradient

        total_loss += loss.item()        # .item(): tensor -> plain number (also frees the graph)

    return total_loss / len(train_loader)


@torch.no_grad()  # no training here: don't compute gradients -> faster, less memory
def evaluate():
    """Validation loss + IoU per validation video (median over videos, like Kaggle)."""
    model.eval()  # evaluation mode: BatchNorm uses the statistics learned during training
    total_loss = 0.0
    all_preds = []

    for images, masks in val_loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        total_loss += loss_fn(logits, masks).item()
        all_preds.append(logits_to_mask(logits).cpu())  # binary masks, back on the CPU

    preds = torch.cat(all_preds)                  # (15, 1, 256, 256) bool, same order as val_names
    targets = torch.from_numpy(val_masks).bool().unsqueeze(1)  # (15, 1, 256, 256)

    # Kaggle computes one IoU per video (all its frames together), then takes the median
    video_ious = []
    for name in np.unique(val_names):
        frames_of_video = torch.from_numpy(val_names == name)  # which validation pairs belong to it
        video_ious.append(iou(preds[frames_of_video], targets[frames_of_video]))

    return total_loss / len(val_loader), float(np.median(video_ious))


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def save_curves(history):
    """Save the per-epoch numbers (CSV) and plot them (PNG). Called after every epoch,
    so you can open the PNG while training is still running."""
    df = pd.DataFrame(history)
    df.to_csv(LOGS_DIR / f"{RUN_NAME}.csv", index=False)

    # Figure() instead of plt.subplots(): drawn straight to a file, never opens a window
    fig = Figure(figsize=(12, 4.5))
    ax_loss, ax_iou = fig.subplots(1, 2)

    # Left: losses. Both should go down; val going UP while train keeps going down = overfitting
    ax_loss.plot(df['epoch'], df['train_loss'], label='train loss')
    ax_loss.plot(df['epoch'], df['val_loss'], label='validation loss')
    ax_loss.set_xlabel('epoch')
    ax_loss.set_title('Loss (lower is better)')
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    # Right: validation IoU, the score we care about, with the best epoch marked
    best = df.loc[df['val_iou'].idxmax()]
    ax_iou.plot(df['epoch'], df['val_iou'], label='validation IoU', color='tab:green')
    ax_iou.scatter([best['epoch']], [best['val_iou']], color='tab:red', zorder=3,
                   label=f"best: {best['val_iou']:.3f} (epoch {int(best['epoch'])})")
    ax_iou.axhline(0.40, color='gray', linestyle='--', label='Kaggle baseline 0.40')
    ax_iou.set_xlabel('epoch')
    ax_iou.set_ylim(0, 1)
    ax_iou.set_title('Validation IoU (higher is better)')
    ax_iou.legend(loc='lower right')
    ax_iou.grid(alpha=0.3)

    fig.suptitle(RUN_NAME)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{RUN_NAME}_curves.png", dpi=90)


for folder in (CHECKPOINTS_DIR, LOGS_DIR, FIGURES_DIR):
    os.makedirs(folder, exist_ok=True)
best_iou = -1.0
history = []  # one dict per epoch: the numbers we want to plot

live_view = None
if LIVE_VIEW:
    from mvseg.visualize import LiveView  # imported only when used: the live view is optional
    live_view = LiveView(val_images, val_masks, val_names,
                         save_dir=FIGURES_DIR / f"{RUN_NAME}_live", run_name=RUN_NAME)

for epoch in range(1, EPOCHS + 1):
    start = time.time()
    train_loss = train_one_epoch()
    val_loss, val_iou = evaluate()

    # Keep only the best model according to the validation IoU
    is_best = val_iou > best_iou
    if is_best:
        best_iou = val_iou
        torch.save(model.state_dict(), CHECKPOINT)  # state_dict = all the weights, by layer name

    history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss, 'val_iou': val_iou})
    save_curves(history)
    if live_view:
        live_view.update(model, device, history)

    print(f"epoch {epoch:3d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} "
          f"| val IoU {val_iou:.4f} {'*best*' if is_best else ''} | {time.time() - start:.1f}s")

print(f"\nbest validation IoU: {best_iou:.4f}  (weights saved in {CHECKPOINT})")
print(f"curves: {FIGURES_DIR / (RUN_NAME + '_curves.png')}")

if live_view:
    gif_path = FIGURES_DIR / f"{RUN_NAME}_progress.gif"
    live_view.close(gif_path)
    print(f"progress animation: {gif_path}")
