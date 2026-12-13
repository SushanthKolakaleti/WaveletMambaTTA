"""Common interface of the frozen foundation segmentation models.

Every backbone exposes image encoding, prompt encoding + mask decoding, and the conversion to a
native-size probability map. The refiners read C, H, W from the embedding, never assume C = 256.
All backbone parameters are frozen; gradients flow only to the embedding given to decode_logits.
"""
import torch
import torch.nn.functional as F


class FrozenBackbone:
    name = "base"

    def preprocess(self, image):
        """H x W x 3 uint8 -> [1, 3, S, S] float tensor in the model's input range."""
        raise NotImplementedError

    @torch.no_grad()
    def encode(self, x):
        """[1, 3, S, S] -> image embedding Z [1, C, H, W]."""
        raise NotImplementedError

    def box_transform(self, box, height, width):
        """Native-pixel box (x0, y0, x1, y1) -> box in model input coordinates."""
        raise NotImplementedError

    def decode_logits(self, z, box):
        """Embedding [1, C, H, W] + one model-coordinate box -> low-resolution mask logits [1, 1, h, w]."""
        raise NotImplementedError

    @staticmethod
    def native_prob(logits, height, width):
        """Low-resolution logits [B, 1, h, w] -> foreground probability [B, height, width]."""
        prob = torch.sigmoid(logits)
        return F.interpolate(prob, size=(height, width), mode="bilinear", align_corners=False)[:, 0]
