"""Per-image metrics at native resolution.

    Dice  = 2 |M ∩ G| / (|M| + |G|)            IoU = |M ∩ G| / |M ∪ G|
    ASD   = mean symmetric surface distance     HD95 = 95th percentile of the same distances (pixels)
    Brier = mean_p (P_p - G_p)^2
    FN%   = 100 |G \\ M| / |G| (missed foreground)    FP% = 100 |M \\ G| / |G| (extra foreground)
    ECE   = sum_k |B_k|/N |acc(B_k) - conf(B_k)|, 15 equal-width bins of conf = max(P, 1 - P)
"""
import numpy as np
from scipy import ndimage


def dice(prediction, target):
    intersection = np.logical_and(prediction, target).sum()
    total = prediction.sum() + target.sum()
    return 1.0 if total == 0 else float(2.0 * intersection / total)


def iou(prediction, target):
    union = np.logical_or(prediction, target).sum()
    return 1.0 if union == 0 else float(np.logical_and(prediction, target).sum() / union)


def _surface_distances(a, b):
    surface_a = a ^ ndimage.binary_erosion(a)
    surface_b = b ^ ndimage.binary_erosion(b)
    return ndimage.distance_transform_edt(~surface_b)[surface_a]


def surface_metrics(prediction, target):
    """Give (ASD, HD95) in pixels. An empty prediction or target gives NaN."""
    if not prediction.any() or not target.any():
        return float("nan"), float("nan")
    both = np.concatenate([_surface_distances(prediction, target), _surface_distances(target, prediction)])
    return float(both.mean()), float(np.percentile(both, 95))


def brier(prob, target):
    return float(np.mean((prob - target.astype(np.float32)) ** 2))


def ece(prob, target, bins=15):
    confidence = np.maximum(prob, 1.0 - prob).ravel()
    correct = ((prob > 0.5) == target).ravel()
    edges = np.linspace(0.5, 1.0, bins + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1]), 0, bins - 1)
    total, out = confidence.size, 0.0
    for k in range(bins):
        selected = index == k
        if selected.any():
            out += selected.sum() / total * abs(correct[selected].mean() - confidence[selected].mean())
    return float(out)


def all_metrics(prob, target):
    """prob: native-size probability (numpy float); target: bool mask."""
    mask = prob > 0.5
    asd, hd95 = surface_metrics(mask, target)
    size = max(int(target.sum()), 1)
    return {"dice": 100 * dice(mask, target), "iou": 100 * iou(mask, target), "asd": asd, "hd95": hd95,
            "ece": ece(prob, target), "brier": brier(prob, target),
            "fn_pct": 100 * float((~mask & target).sum()) / size, "fp_pct": 100 * float((mask & ~target).sum()) / size}
