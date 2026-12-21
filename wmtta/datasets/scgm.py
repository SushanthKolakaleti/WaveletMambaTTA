"""SCGM (spinal cord grey matter MRI), training set, 4 sites x 10 subjects, axial slices with GM (407).

Ground truth: rater 1 (as in CEB-MedSAM) or the majority of the 4 raters. No redistribution (license).
"""
import gzip
import struct

import numpy as np

from ..utils import DATA
from .prompts import whole_box


def load_nifti(path):
    raw = gzip.open(path).read()
    dim = struct.unpack("<8h", raw[40:56])
    code = struct.unpack("<h", raw[70:72])[0]
    offset = int(struct.unpack("<f", raw[108:112])[0])
    dtype = {2: np.uint8, 4: np.int16, 16: np.float32, 64: np.float64, 512: np.uint16}[code]
    shape = dim[1:1 + dim[0]]
    count = int(np.prod(shape)) * np.dtype(dtype).itemsize
    return np.frombuffer(raw[offset:offset + count], dtype).reshape(shape, order="F")


def scgm_samples(gt="r1"):
    folder = DATA / "SCGM" / "training-data-gm-sc-challenge-ismrm16-v20160302b"
    for site in range(1, 5):
        for subject in range(1, 11):
            prefix = str(folder / f"site{site}-sc{subject:02d}")
            volume = load_nifti(prefix + "-image.nii.gz").astype(np.float32)
            raters = np.stack([load_nifti(f"{prefix}-mask-r{r}.nii.gz") == 1 for r in range(1, 5)])  # 1 = GM
            truth = raters[0] if gt == "r1" else raters.sum(0) >= 3
            for k in range(volume.shape[2]):
                if not truth[..., k].any():
                    continue
                section = volume[..., k]
                span = max(float(section.max() - section.min()), 1e-6)
                image = np.repeat(((section - section.min()) / span * 255).astype(np.uint8)[..., None], 3, axis=2)
                yield site, f"site{site}-sc{subject:02d}-z{k:02d}", image, {"GM": truth[..., k]}, whole_box
