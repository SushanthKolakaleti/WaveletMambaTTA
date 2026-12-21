"""BKAI-IGH NeoPolyp, test split of datasets/Polyp (200 images). One box per polyp component."""
import csv
import os

import numpy as np
from PIL import Image

from ..utils import DATA
from .prompts import perfect_boxes


def bkai_samples(split="test"):
    root = DATA / "Polyp"
    with open(root / f"BKAI_{split}.csv") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        image = np.asarray(Image.open(root / row["image"]).convert("RGB"))
        mask = Image.open(root / row["mask"]).convert("L")
        if mask.size != (image.shape[1], image.shape[0]):
            mask = mask.resize((image.shape[1], image.shape[0]), Image.NEAREST)
        yield 0, os.path.basename(row["image"]), image, {"polyp": np.asarray(mask) > 127}, perfect_boxes
