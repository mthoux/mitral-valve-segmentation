import sys
from pathlib import Path
import pickle, gzip
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Rectangle


def load_zipped_pickle(filename):
    with gzip.open(filename, 'rb') as f:
        return pickle.load(f)


idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"  # project/data/raw
train = load_zipped_pickle(RAW_DIR / "train.pkl")
d = train[idx]
video, label, box, frames = d['video'], d['label'], d['box'], d['frames']
n_frames = video.shape[2]

print(f"{d['name']} | {d['dataset']} | {n_frames} frames | annotées : {frames}")

fig, ax = plt.subplots(figsize=(6, 6))
ax.axis('off')

# Couche 1 : l'échographie
img = ax.imshow(video[:, :, 0], cmap='gray', vmin=0, vmax=255)

# Couche 2 : le masque en rouge (transparent là où il n'y a pas de valve)
vide = np.ma.masked_all(video.shape[:2])
couche_label = ax.imshow(vide, cmap='autumn', alpha=0.6, vmin=0, vmax=1)

# Couche 3 : la bounding box en vert
lignes, colonnes = np.where(box)
y0, y1, x0, x1 = lignes.min(), lignes.max(), colonnes.min(), colonnes.max()
ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor='lime', linewidth=2))

# On répète chaque frame annotée 20 fois pour "faire une pause" dessus
sequence = []
for f in range(n_frames):
    sequence += [f] * (20 if f in frames else 1)

def update(f):
    img.set_data(video[:, :, f])
    if f in frames:
        couche_label.set_data(np.ma.masked_where(~label[:, :, f], label[:, :, f]))
        ax.set_title(f"frame {f} — ANNOTÉE", color='red')
    else:
        couche_label.set_data(vide)
        ax.set_title(f"frame {f}", color='black')
    return [img, couche_label]

anim = animation.FuncAnimation(fig, update, frames=sequence, interval=50)
plt.show()