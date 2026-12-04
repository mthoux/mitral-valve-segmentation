# Experiments log

One row per training run. Fill in the Kaggle score after submitting.

**Fixed setup unless stated otherwise:** frames resized to 256×256, validation = 5 expert videos
(`load_split(n_val_videos=5, seed=42)`: RZ9W7OK2EO, NHC30J31YN, R82Q2AL9P7, 1EKDG3M9L1, OYZFKJR8U3),
val IoU = median over validation videos of the per-video IoU (like Kaggle), best epoch kept.

| Date | Name | Changes / settings | Val IoU | Kaggle (public) | Notes |
|---|---|---|---|---|---|
| 2026-12-04 | unet_simple_v1 | U-Net with SimpleConv (1 conv per level), 32→256 channels, ~970k params. BCE + Dice, Adam lr 1e-3, batch 8, 40 epochs, seed 0. Amateur + expert for training, no augmentation, threshold 0.5 | 0.572 | 0.37522 | First submission. Test videos O7WUJ71C15 (different framing) and TYM0IJW004 (almost nothing predicted) look failed. |

## Ideas to try
- DoubleConv instead of SimpleConv
- Data augmentation (rotation, zoom, brightness/contrast)
- Train with / without amateur videos, or give more weight to experts
- Temporal smoothing of the predictions across frames
- Post-processing: keep only the largest connected component(s) to remove small false spots
- Pretrained encoder
