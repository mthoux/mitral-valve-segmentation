"""Optional live view of the training: see the predicted masks change epoch after epoch.

Used by scripts/train.py when LIVE_VIEW = True. After every epoch it:
  - predicts one frame of each validation video,
  - draws the true mask (green), the prediction (red) and their overlap (yellow),
  - plots the validation IoU so far,
  - shows it in a window that updates itself, and saves it as an image.
At the end, all the saved images are assembled into an animated GIF.
"""
import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image

from mvseg.losses import iou, logits_to_mask

GREEN = [0.0, 1.0, 0.0]   # true mask only (missed by the model)
RED = [1.0, 0.0, 0.0]     # prediction only (false alarm)
YELLOW = [1.0, 1.0, 0.0]  # both: correctly found


def overlay(true_mask, pred_mask, alpha=0.55):
    """RGBA image (H, W, 4) to draw on top of the echo: green / red / yellow, transparent elsewhere."""
    rgba = np.zeros(true_mask.shape + (4,))
    rgba[true_mask & ~pred_mask, :3] = GREEN
    rgba[~true_mask & pred_mask, :3] = RED
    rgba[true_mask & pred_mask, :3] = YELLOW
    rgba[true_mask | pred_mask, 3] = alpha  # only colored pixels are visible
    return rgba


class LiveView:
    def __init__(self, val_images, val_masks, val_names, save_dir, run_name):
        # One frame per validation video (the first one of each), so we watch 5 different videos
        _, first_idx = np.unique(val_names, return_index=True)
        self.names = val_names[first_idx]
        self.images = val_images[first_idx]                 # (5, 256, 256) uint8, for display
        self.true_masks = val_masks[first_idx].astype(bool)  # (5, 256, 256) bool
        # Same conversion as MitralDataset: float in 0..1, shape (5, 1, 256, 256)
        self.x = torch.from_numpy(self.images).float().div(255.0).unsqueeze(1)

        self.save_dir = save_dir
        self.run_name = run_name
        self.saved_frames = []
        save_dir.mkdir(parents=True, exist_ok=True)

        # Only open a window if matplotlib can show one (not when running without a screen)
        self.interactive = "agg" not in matplotlib.get_backend().lower()
        if self.interactive:
            plt.ion()  # interactive mode: plt.pause() refreshes the window without blocking

        n = len(self.images)
        self.fig = plt.figure(figsize=(3 * n, 6.5))
        grid = self.fig.add_gridspec(2, n, height_ratios=[3, 2])
        self.img_axes = [self.fig.add_subplot(grid[0, i]) for i in range(n)]
        self.curve_ax = self.fig.add_subplot(grid[1, :])  # bottom row: one wide plot

    @torch.no_grad()
    def update(self, model, device, history):
        """Call after every epoch. history = list of dicts with 'epoch' and 'val_iou'."""
        model.eval()
        pred_masks = logits_to_mask(model(self.x.to(device))).cpu().numpy()[:, 0]  # (5, 256, 256) bool
        epoch = history[-1]['epoch']

        # Top row: each validation video with true mask vs prediction
        for ax, name, image, true_m, pred_m in zip(self.img_axes, self.names, self.images,
                                                  self.true_masks, pred_masks):
            ax.clear()
            ax.imshow(image, cmap='gray')
            ax.imshow(overlay(true_m, pred_m))
            ax.set_title(f"{name}\nIoU {iou(torch.from_numpy(pred_m), torch.from_numpy(true_m)):.2f}",
                         fontsize=9)
            ax.axis('off')

        # Bottom: validation IoU over the epochs
        epochs = [h['epoch'] for h in history]
        ious = [h['val_iou'] for h in history]
        self.curve_ax.clear()
        self.curve_ax.plot(epochs, ious, marker='o', markersize=3, color='tab:green', label='validation IoU')
        self.curve_ax.axhline(0.40, color='gray', linestyle='--', label='Kaggle baseline 0.40')
        self.curve_ax.set_xlim(0.5, max(epochs) + 0.5)
        self.curve_ax.set_ylim(0, 1)
        self.curve_ax.set_xlabel('epoch')
        self.curve_ax.legend(loc='upper left')
        self.curve_ax.grid(alpha=0.3)

        self.fig.suptitle(f"{self.run_name} - epoch {epoch}    "
                          "green = missed, red = false alarm, yellow = correct")
        self.fig.tight_layout()

        path = self.save_dir / f"epoch_{epoch:03d}.png"
        self.fig.savefig(path, dpi=70)
        self.saved_frames.append(path)
        if self.interactive:
            plt.pause(0.1)  # let the window redraw

    def close(self, gif_path):
        """Assemble every saved epoch image into one animated GIF, then close the window."""
        frames = [Image.open(p) for p in self.saved_frames]
        if frames:
            # 400 ms per epoch, and the last image stays longer so you can read the final result
            durations = [400] * (len(frames) - 1) + [2500]
            frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
        if self.interactive:
            plt.ioff()
        plt.close(self.fig)
