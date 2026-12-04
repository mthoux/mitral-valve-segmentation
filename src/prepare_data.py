"""Prepare the training data, run ONCE.

Reads train.pkl (65 videos of various sizes), keeps only the 3 labeled frames
of each video, resizes them to 256x256 and saves everything in one small file:
data/processed/train_256.npz. Training scripts then load this file instead of train.pkl.
"""
import os
import pickle, gzip
import numpy as np
import cv2
import matplotlib.pyplot as plt

from paths import TRAIN_PKL, PROCESSED_DIR, TRAIN_NPZ, FIGURES_DIR

SIZE = 256  # every image and mask is resized to SIZE x SIZE (the U-Net input size)


def load_zipped_pickle(filename):
    # The .pkl files are gzip-compressed pickles: open with gzip, then unpickle
    with gzip.open(filename, 'rb') as f:
        return pickle.load(f)


def resize_pair(image, mask):
    """Resize one frame and its mask to SIZE x SIZE.

    image: (H, W) uint8 array (one echo frame)
    mask:  (H, W) bool array (True = mitral valve)
    """
    # cv2.resize wants the target size as (width, height), NOT (height, width) like numpy.
    # Image: INTER_LINEAR = average of neighboring pixels -> smooth result.
    image_resized = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)

    # Mask: OpenCV refuses bool arrays, so convert to 0/1 integers first.
    # INTER_NEAREST = copy the closest pixel -> values stay exactly 0 or 1 (no 0.5 values).
    mask_resized = cv2.resize(mask.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)

    return image_resized, mask_resized


# ---------------------------------------------------------------------------
# 1) Extract and resize every labeled frame of every video
# ---------------------------------------------------------------------------
train = load_zipped_pickle(TRAIN_PKL)

images, masks, names, datasets = [], [], [], []  # lists that grow one pair at a time

for video_dict in train:
    video = video_dict['video']   # (H, W, n_frames) uint8
    label = video_dict['label']   # (H, W, n_frames) bool, only non-empty on labeled frames

    for f in video_dict['frames']:          # only the 3 labeled frame indices
        image = video[:, :, f]              # (H, W): frame number f
        mask = label[:, :, f]               # (H, W): its ground-truth mask

        image_resized, mask_resized = resize_pair(image, mask)

        images.append(image_resized)
        masks.append(mask_resized)
        # Keep where each pair comes from: needed later to split train/validation BY VIDEO
        names.append(video_dict['name'])
        datasets.append(video_dict['dataset'])

# ---------------------------------------------------------------------------
# 2) Turn the lists into numpy arrays
# ---------------------------------------------------------------------------
# np.stack piles the 195 arrays of shape (256, 256) into one array (195, 256, 256)
images = np.stack(images)          # uint8, values 0..255
masks = np.stack(masks)            # uint8, values 0 or 1
names = np.array(names)            # 195 strings, e.g. 'AC8ASN45B9'
datasets = np.array(datasets)      # 195 strings, 'expert' or 'amateur'

print("images  :", images.shape, images.dtype)
print("masks   :", masks.shape, masks.dtype, "unique values:", np.unique(masks))
print("experts :", (datasets == 'expert').sum(), "| amateurs:", (datasets == 'amateur').sum())
print("valve pixels per mask: min", masks.sum(axis=(1, 2)).min(),
      "| max", masks.sum(axis=(1, 2)).max())

# ---------------------------------------------------------------------------
# 3) Save everything in one compressed file
# ---------------------------------------------------------------------------
os.makedirs(PROCESSED_DIR, exist_ok=True)  # create the folder if it doesn't exist yet
np.savez_compressed(TRAIN_NPZ,
                    images=images, masks=masks, names=names, datasets=datasets)

# Reload to check that the file is correct
check = np.load(TRAIN_NPZ)
assert (check['images'] == images).all() and (check['masks'] == masks).all()
print(f"saved {TRAIN_NPZ}:", round(os.path.getsize(TRAIN_NPZ) / 1e6, 1), "MB")

# ---------------------------------------------------------------------------
# 4) Visual check: a few pairs with the mask drawn in red on top of the image
# ---------------------------------------------------------------------------
# Pick 4 amateur and 4 expert pairs, spread over the dataset
amateur_idx = np.where(datasets == 'amateur')[0]
expert_idx = np.where(datasets == 'expert')[0]
to_show = list(amateur_idx[::len(amateur_idx) // 4][:4]) + list(expert_idx[::len(expert_idx) // 4][:4])

fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for ax, i in zip(axes.flat, to_show):
    ax.imshow(images[i], cmap='gray')
    # Hide the pixels where mask == 0 so only the valve gets colored
    ax.imshow(np.ma.masked_where(masks[i] == 0, masks[i]), cmap='autumn', alpha=0.6)
    ax.set_title(f"{names[i]} ({datasets[i]})", fontsize=9)
    ax.axis('off')
plt.tight_layout()
os.makedirs(FIGURES_DIR, exist_ok=True)
plt.savefig(FIGURES_DIR / "check_pairs.png", dpi=100)
print(f"visual check saved to {FIGURES_DIR / 'check_pairs.png'}")
