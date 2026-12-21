"""Box prompts. pp / lpS / spS follow DAL-CRF and CEB-MedSAM exactly; dpS (displaced) is new.

    pp   perfect box (min / max foreground coordinates)
    lpS  loose box: each side moves out by S x box size
    spS  shrunk box: each side moves in by S x box size
    dpS  displaced box: the perfect box shifts by S x box size along one of 8 compass directions,
         chosen by `rng` (one fixed direction per image, structure, box and level)
"""
import numpy as np
from scipy import ndimage

# Components smaller than this fraction of the image are mask noise (BKAI masks are JPEG) and get no box.
MIN_COMPONENT_FRACTION = 1e-4
_DIRECTIONS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


def perfect_boxes(mask):
    """One (x0, y0, x1, y1) box per connected component, in pixels (BKAI protocol)."""
    min_area = max(1, int(MIN_COMPONENT_FRACTION * mask.size))
    labels, _ = ndimage.label(mask)
    boxes = []
    for index, slices in enumerate(ndimage.find_objects(labels), start=1):
        if (labels[slices] == index).sum() < min_area:
            continue
        ys, xs = slices
        boxes.append((xs.start, ys.start, xs.stop - 1, ys.stop - 1))
    return boxes


def whole_box(mask):
    """One box around the whole structure (Fundus and SCGM protocol)."""
    ys, xs = np.nonzero(mask)
    return [(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))]


def perturb_box(box, prompt, width, height, rng=None):
    x0, y0, x1, y1 = box
    if prompt == "pp":
        return box
    kind, ratio = prompt[:2], float(prompt[2:])
    bw, bh = x1 - x0, y1 - y0
    if kind in ("lp", "sp"):
        sign = 1.0 if kind == "lp" else -1.0
        dx, dy = sign * ratio * bw, sign * ratio * bh
        new = [x0 - dx, y0 - dy, x1 + dx, y1 + dy]
        # A shrunk box of a thin object can invert. Keep the center in that case.
        if new[2] < new[0]:
            new[0] = new[2] = (x0 + x1) / 2
        if new[3] < new[1]:
            new[1] = new[3] = (y0 + y1) / 2
    elif kind == "dp":
        if rng is None:
            raise ValueError("a displaced prompt needs an rng")
        ux, uy = _DIRECTIONS[int(rng.integers(len(_DIRECTIONS)))]
        dx, dy = ux * ratio * bw, uy * ratio * bh
        new = [x0 + dx, y0 + dy, x1 + dx, y1 + dy]
    else:
        raise ValueError(f"unknown prompt {prompt}")
    return (
        float(np.clip(new[0], 0, width - 1)),
        float(np.clip(new[1], 0, height - 1)),
        float(np.clip(new[2], 0, width - 1)),
        float(np.clip(new[3], 0, height - 1)),
    )
