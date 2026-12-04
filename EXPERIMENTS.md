# Experiments log

One row per training run. Fill in the Kaggle score after submitting.

**Fixed setup unless stated otherwise:** frames resized to 256×256, validation = 5 expert videos
(`load_split(n_val_videos=5, seed=42)`: RZ9W7OK2EO, NHC30J31YN, R82Q2AL9P7, 1EKDG3M9L1, OYZFKJR8U3),
val IoU = median over validation videos of the per-video IoU (like Kaggle), best epoch kept.

| Date | Name | Changes / settings | Val IoU | Kaggle (public) | Notes |
|---|---|---|---|---|---|
| 2026-12-04 | unet_simple_v1 | U-Net with SimpleConv (1 conv per level), 32→256 channels, ~970k params. BCE + Dice, Adam lr 1e-3, batch 8, 40 epochs, seed 0. Amateur + expert for training, no augmentation, threshold 0.5 | 0.572 | 0.37522 | First submission. Test videos O7WUJ71C15 (different framing) and TYM0IJW004 (almost nothing predicted) look failed. |
| 2026-12-04 | unet_double_conv_v1 | Same as unet_simple_v1, only change: DoubleConv (2 × conv-BN-ReLU per level) → ~1.95M params | 0.603 (epoch 34) | 0.44429 | **Above the 0.40 baseline.** +0.07 on Kaggle vs simple. Val IoU very noisy (0.47–0.60 after epoch 20). Overfitting from epoch ~22: train loss keeps dropping (0.26 → 0.20) while val loss plateaus around 0.42–0.57. O7WUJ71C15 now gets predictions (0.41% valve pixels vs 0.28%). ~21 s/epoch on M1. |

## Ideas to try
- ~~DoubleConv instead of SimpleConv~~ → done (unet_double_conv_v1), helps
- Data augmentation (rotation, zoom, brightness/contrast)
- Train with / without amateur videos, or give more weight to experts
- Temporal smoothing of the predictions across frames
- Post-processing: keep only the largest connected component(s) to remove small false spots
- Pretrained encoder
