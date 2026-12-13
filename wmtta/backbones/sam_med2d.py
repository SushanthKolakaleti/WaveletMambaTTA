"""Frozen SAM-Med2D (Cheng et al., arXiv 2308.16184). NOT IMPLEMENTED YET (implementation order step 12).

To do before the backbone branches:
1. Put the SAM-Med2D code in third_party/SAM-Med2D (https://github.com/OpenGVLab/SAM-Med2D).
2. Put the weights in checkpoints/sam-med2d_b.pth.
3. Implement the methods below with the official preprocess (256 x 256 input, dataset mean/std).

Expected sizes: image embedding 256 x 16 x 16, so each Haar subband is 256 x 8 x 8 (M = 64).
The encoder has adapter layers; they stay frozen like every other weight.
"""
from .base import FrozenBackbone


class FrozenSAMMed2D(FrozenBackbone):
    name = "sam_med2d"

    def __init__(self, checkpoint=None, device="cuda"):
        raise NotImplementedError("SAM-Med2D backbone: see the module docstring for the setup steps.")
