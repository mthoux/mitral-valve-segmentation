import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from mvseg.config import TRAIN_NPZ


def load_split(n_val_videos=5, seed=42):
    """Load the prepared data and split it into train / validation BY VIDEO.

    Validation = all labeled frames of `n_val_videos` expert videos picked at random.
    Training   = everything else (all amateur videos + the remaining expert videos).

    Returns: train_images, train_masks, val_images, val_masks, val_names
      val_names[i] = name of the video that validation pair i comes from
      (needed to compute the IoU per video, like Kaggle does)
    """
    # 1) Load the file created by scripts/prepare_data.py
    data = np.load(TRAIN_NPZ)
    images = data['images']      # (195, 256, 256) uint8
    masks = data['masks']        # (195, 256, 256) uint8 (0 or 1)
    names = data['names']        # (195,) video name of each pair
    datasets = data['datasets']  # (195,) 'expert' or 'amateur'

    # 2) List the expert videos, each name only once
    is_expert = datasets == 'expert'               # boolean mask, True for expert pairs
    expert_videos = np.unique(names[is_expert])    # 57 names (3 per video) -> 19 unique names

    # 3) Pick the validation videos at random.
    # Fixed seed -> the same videos every run, so different experiments are comparable.
    rng = np.random.default_rng(seed)
    val_videos = rng.choice(expert_videos, size=n_val_videos, replace=False)

    # 4) True for every pair whose video is one of the validation videos
    is_val = np.isin(names, val_videos)

    # 5) Split with the boolean mask: is_val -> validation, ~is_val ("not is_val") -> training
    train_images, train_masks = images[~is_val], masks[~is_val]
    val_images, val_masks = images[is_val], masks[is_val]
    val_names = names[is_val]

    return train_images, train_masks, val_images, val_masks, val_names


class MitralDataset(Dataset):
    """Gives (image, mask) pairs one at a time, already converted for the model.

    The DataLoader calls __len__ to know how many pairs exist,
    and __getitem__(idx) to fetch pair number idx.
    """

    def __init__(self, images, masks):
        # Just store the numpy arrays: (n, 256, 256) uint8 each
        self.images = images
        self.masks = masks

    def __len__(self):
        # Called by len(dataset): number of pairs
        return len(self.images)

    def __getitem__(self, idx):
        # Called by dataset[idx]: returns pair number idx as two tensors

        # Image: numpy (256, 256) uint8 in 0..255
        #   -> torch tensor -> float -> scaled to 0..1 -> add channel dim -> (1, 256, 256)
        image = torch.from_numpy(self.images[idx]).float() / 255.0
        image = image.unsqueeze(0)

        # Mask: numpy (256, 256) uint8 in {0, 1}
        #   -> float tensor (the loss needs floats) -> (1, 256, 256). Already 0/1, no scaling.
        mask = torch.from_numpy(self.masks[idx]).float()
        mask = mask.unsqueeze(0)

        return image, mask


# Quick check, only runs with "python -m mvseg.data"
if __name__ == "__main__":
    train_images, train_masks, val_images, val_masks, val_names = load_split()

    print("validation videos:", np.unique(val_names))
    print("train_images", train_images.shape, "  train_masks", train_masks.shape)
    print("val_images  ", val_images.shape, "   val_masks  ", val_masks.shape)

    # --- Dataset: one pair at a time ---
    train_ds = MitralDataset(train_images, train_masks)
    print("\nnumber of training pairs:", len(train_ds))
    image, mask = train_ds[0]
    print("one image:", tuple(image.shape), image.dtype, "min", image.min().item(), "max", image.max().item())
    print("one mask :", tuple(mask.shape), mask.dtype, "values", mask.unique().tolist())

    # --- DataLoader: batches of 8 shuffled pairs ---
    # shuffle=True: new random order at every epoch (for training).
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    print("\nbatches per epoch:", len(train_loader))   # 180 / 8 = 22.5 -> 23 (the last one has 4)

    # next(iter(...)) takes just the first batch, to look at it
    images_batch, masks_batch = next(iter(train_loader))
    print("one batch of images:", tuple(images_batch.shape))
    print("one batch of masks :", tuple(masks_batch.shape))

    # --- Plug it into the model: does a real batch go through the U-Net? ---
    from mvseg.model import UNet
    model = UNet()
    output = model(images_batch)
    print("model output       :", tuple(output.shape))
