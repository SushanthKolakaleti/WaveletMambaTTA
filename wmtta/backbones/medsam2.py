"""Frozen MedSAM2 (Ma et al., arXiv 2504.03600), 2-D image mode. NOT IMPLEMENTED YET (implementation order step 12).

To do before the backbone branches:
1. Put the MedSAM2 code in third_party/MedSAM2 (https://github.com/bowang-lab/MedSAM2).
2. Put the weights in checkpoints/MedSAM2_latest.pt.
3. Implement the methods below with the SAM2 image predictor path (1024 x 1024 input).

Design note: the SAM2 mask decoder also reads two high-resolution feature maps from the image
encoder. Only the 256 x 64 x 64 image embedding is refined. encode() must cache the
high-resolution features of each view, and decode_logits() must use those of the same view
(x for P_phi and P^0, x' for P').
"""
from .base import FrozenBackbone


class FrozenMedSAM2(FrozenBackbone):
    name = "medsam2"

    def __init__(self, checkpoint=None, device="cuda"):
        raise NotImplementedError("MedSAM2 backbone: see the module docstring for the setup steps.")
