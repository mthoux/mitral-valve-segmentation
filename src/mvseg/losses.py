import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# METRIC: IoU (what Kaggle measures). Used to EVALUATE, never to train.
# ---------------------------------------------------------------------------
def iou(pred, target):
    """Intersection over Union between two binary masks of the same shape.

    pred, target: bool tensors (True = valve pixel)
    Returns a Python float in [0, 1].
    """
    intersection = (pred & target).sum().item()  # pixels that are valve in BOTH masks
    union = (pred | target).sum().item()         # pixels that are valve in AT LEAST ONE mask
    if union == 0:
        # Both masks are empty: nothing to find and nothing predicted -> perfect
        return 1.0
    return intersection / union


def logits_to_mask(logits):
    """Turn raw model outputs (scores) into a binary mask.

    sigmoid(score) > 0.5  is exactly the same as  score > 0,
    so we can skip the sigmoid and just compare the scores with 0.
    """
    return logits > 0


# ---------------------------------------------------------------------------
# LOSS: what training makes smaller. Must be smooth (differentiable),
# so it works with probabilities in [0, 1], not with a hard True/False mask.
# ---------------------------------------------------------------------------
def dice_loss(logits, target, eps=1.0):
    """Soft Dice loss: 1 - Dice, computed with probabilities instead of a binary mask.

    logits: (N, 1, H, W) raw model outputs
    target: (N, 1, H, W) float mask, 0 or 1
    """
    probs = torch.sigmoid(logits)  # scores -> probabilities in [0, 1]

    # Sum over channel, height and width (dims 1, 2, 3): one value per image in the batch
    intersection = (probs * target).sum(dim=(1, 2, 3))         # "soft" intersection
    total = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))

    # Dice = 2 * |A ∩ B| / (|A| + |B|), between 0 (no overlap) and 1 (perfect).
    # eps avoids a division by 0 when both masks are empty.
    dice = (2 * intersection + eps) / (total + eps)

    return 1 - dice.mean()  # average over the batch; 0 = perfect, 1 = completely wrong


class SegmentationLoss(nn.Module):
    """BCE + Dice, the usual combination for segmentation.

    - BCE judges every pixel on its own: gives a stable signal from the very start.
    - Dice judges the overlap of the whole mask: not fooled by the 99% of background pixels.
    """

    def __init__(self):
        super().__init__()
        # BCEWithLogitsLoss = sigmoid + binary cross-entropy in one numerically safe step,
        # which is why the model outputs raw scores (no sigmoid at the end of the U-Net)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, target):
        return self.bce(logits, target) + dice_loss(logits, target)


# Quick checks, only runs with "python -m mvseg.losses"
if __name__ == "__main__":
    # --- IoU on a small example you can check by hand ---
    pred = torch.tensor([[1, 1, 0, 0],
                         [1, 1, 0, 0]]).bool()
    target = torch.tensor([[0, 1, 1, 0],
                           [0, 1, 1, 0]]).bool()
    print("IoU example        :", iou(pred, target))   # intersection 2, union 6 -> 0.333
    print("IoU identical      :", iou(target, target))  # 1.0
    print("IoU both empty     :", iou(torch.zeros(3, 3).bool(), torch.zeros(3, 3).bool()))  # 1.0

    # --- Loss: a perfect prediction vs. a random one ---
    loss_fn = SegmentationLoss()
    mask = torch.zeros(2, 1, 8, 8)
    mask[:, :, 2:5, 3:6] = 1                 # a small square of "valve" in each image
    perfect_logits = mask * 20 - 10          # +10 where valve, -10 elsewhere -> very confident and right
    random_logits = torch.randn(2, 1, 8, 8)  # random scores, like an untrained model
    print("loss perfect       :", round(loss_fn(perfect_logits, mask).item(), 4))
    print("loss random        :", round(loss_fn(random_logits, mask).item(), 4))

    # --- On a real batch with the untrained U-Net ---
    from torch.utils.data import DataLoader
    from mvseg.data import load_split, MitralDataset
    from mvseg.model import UNet
    train_images, train_masks, _, _, _ = load_split()
    images, masks = next(iter(DataLoader(MitralDataset(train_images, train_masks), batch_size=8)))
    logits = UNet()(images)
    print("untrained U-Net loss:", round(loss_fn(logits, masks).item(), 4))
    print("untrained U-Net IoU :", round(iou(logits_to_mask(logits), masks.bool()), 4))
