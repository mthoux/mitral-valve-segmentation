"""Reading the course files and writing masks in the Kaggle format."""
import gzip
import pickle
import numpy as np


def load_zipped_pickle(filename):
    """Load a course .pkl file (a gzip-compressed pickle): open with gzip, then unpickle."""
    with gzip.open(filename, 'rb') as f:
        return pickle.load(f)


def mask_to_runs(mask):
    """Encode a mask in the Kaggle format: list of (start, length) runs of 1s
    in the flattened mask (same idea as get_sequences in the course notebook, but vectorized).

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
    """Inverse of mask_to_runs: used to check that the encoding is correct."""
    flat = np.zeros(np.prod(shape), dtype=bool)
    for s, l in zip(starts, lengths):
        flat[s:s + l] = True
    return flat.reshape(shape)
