"""Fundus (DoFE benchmark), Domain1-4 test ROIs (271 images). Structures OD (disc) and OC (cup)."""
import os

import numpy as np
from PIL import Image

from ..utils import DATA
from .prompts import whole_box


def fundus_samples(split="test"):
    splits = ("train", "test") if split == "all" else (split,)
    for d in range(1, 5):
        for s in splits:
            folder = DATA / "Fundus-DoFE" / f"Domain{d}" / s / "ROIs"
            masks = {os.path.splitext(f)[0]: f for f in os.listdir(folder / "mask")}
            for name in sorted(os.listdir(folder / "image")):
                stem = os.path.splitext(name)[0]
                image = np.asarray(Image.open(folder / "image" / name).convert("RGB"))
                gray = np.asarray(Image.open(folder / "mask" / masks[stem]).convert("L"))
                # DoFE: 0 cup, 128 rim, 255 background. The disc contains the cup.
                yield d, f"D{d}-{s}-{stem}", image, {"OD": gray < 255, "OC": gray == 0}, whole_box
