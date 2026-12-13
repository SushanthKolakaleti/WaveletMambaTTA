"""Label-free stopping rule of CEB-MedSAM.

Stop at the first step t with IoU(M^t, M^{t-1}) >= theta for `run` consecutive steps, or at T_max.
"""
import torch


def mask_iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


class AdaptiveStopping:
    def __init__(self, theta=0.99, run=3, enabled=True):
        self.theta, self.run, self.enabled = theta, run, enabled
        self.count = 0

    def update(self, current, previous):
        """current, previous: bool tensors. Give True when the adaptation must stop."""
        self.count = self.count + 1 if mask_iou(current, previous) >= self.theta else 0
        return self.enabled and self.count >= self.run
