"""EMNIST Letters: 26 classes (upper and lower case merged), official train / test split.

torchvision downloads the archive into data/ on first use (about 560 MB, not committed).
The raw EMNIST images are stored transposed; they are flipped back here so the model,
the plots and the browser demo all see letters the right way up.
"""

from pathlib import Path

import numpy as np
from torchvision.datasets import EMNIST

ROOT = Path(__file__).resolve().parent.parent / "data"
LETTERS = [chr(ord("A") + i) for i in range(26)]


def load(train):
    ds = EMNIST(ROOT, split="letters", train=train, download=True)
    x = ds.data.numpy().transpose(0, 2, 1).copy()   # (N, 28, 28) uint8, upright
    y = ds.targets.numpy().astype(np.int64) - 1     # labels 1..26 -> 0..25
    return x, y
