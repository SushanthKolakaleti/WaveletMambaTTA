"""Frozen MedSAM (ViT-B), same wrapper as CEB-MedSAM (LatentCompression/latcomp/medsam.py).

Embedding: 256 x 64 x 64 (one position covers 16 x 16 input pixels). Mask logits: 256 x 256.
Code: third_party/MedSAM (segment_anything). Weights: checkpoints/medsam_vit_b.pth.
"""
import sys

import numpy as np
import torch
from skimage import transform

from ..utils import CHECKPOINTS, THIRD_PARTY
from .base import FrozenBackbone

INPUT_SIZE = 1024


class FrozenMedSAM(FrozenBackbone):
    name = "medsam"

    def __init__(self, checkpoint=None, device="cuda"):
        code = str(THIRD_PARTY / "MedSAM")
        if code not in sys.path:
            sys.path.insert(0, code)
        from segment_anything import sam_model_registry

        self.device = device
        checkpoint = checkpoint or str(CHECKPOINTS / "medsam_vit_b.pth")
        self.model = sam_model_registry["vit_b"](checkpoint=checkpoint).to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def preprocess(self, image):
        """Official MedSAM preprocess: bicubic 1024 x 1024, min-max to [0, 1]."""
        resized = transform.resize(
            image, (INPUT_SIZE, INPUT_SIZE), order=3, preserve_range=True, anti_aliasing=True
        ).astype(np.float32)
        span = np.clip(resized.max() - resized.min(), 1e-8, None)
        resized = (resized - resized.min()) / span
        return torch.from_numpy(resized).permute(2, 0, 1)[None].to(self.device)

    @torch.no_grad()
    def encode(self, x):
        return self.model.image_encoder(x.to(self.device))

    def box_transform(self, box, height, width):
        scale = np.array([width, height, width, height], dtype=np.float32)
        return np.asarray(box, dtype=np.float32) / scale * INPUT_SIZE

    def decode_logits(self, z, box):
        box = torch.as_tensor(box, dtype=torch.float, device=z.device)[None, None].expand(z.shape[0], 1, 4)
        with torch.no_grad():
            sparse, dense = self.model.prompt_encoder(points=None, boxes=box, masks=None)
            image_pe = self.model.prompt_encoder.get_dense_pe()
        logits, _ = self.model.mask_decoder(
            image_embeddings=z,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        return logits
