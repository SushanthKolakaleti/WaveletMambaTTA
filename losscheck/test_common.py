import numpy as np
import torch

from common import OFFSETS, image_loss, pseudo_loss, shifted, transform


def test_transforms_invert():
    image = np.random.rand(30, 40, 3)
    p = torch.rand(30, 40)
    for view in ("hflip", "vflip", "hvflip", "zoom_out"):
        img, boxes, inverse = transform(view, image, [(5, 6, 20, 25)])
        moved = torch.from_numpy(img[..., 0].copy())
        assert torch.allclose(inverse(moved), torch.from_numpy(image[..., 0]))
        x0, y0, x1, y1 = boxes[0]
        assert x0 < x1 and y0 < y1


def test_flip_box_covers_the_same_pixels():
    image = np.zeros((30, 40, 3)); image[6:26, 5:21] = 1
    for view in ("hflip", "vflip", "hvflip", "zoom_out"):
        img, boxes, _ = transform(view, image, [(5, 6, 20, 25)])
        x0, y0, x1, y1 = [int(v) for v in boxes[0]]
        assert img[y0:y1 + 1, x0:x1 + 1].sum() == image.sum()


def test_shifted_pairs_are_neighbours():
    t = torch.arange(25.0).reshape(5, 5)
    for dy, dx in OFFSETS[:4]:
        a, b = shifted(t, dy, dx)
        assert torch.all(b - a == dy * 5 + dx)


def test_image_loss_zero_for_constant_mask_and_pseudo_ignores_uncertain():
    weights = [torch.ones(256 - abs(dy), 256 - abs(dx)) for dy, dx in OFFSETS]
    assert image_loss(torch.full((256, 256), 0.7), weights) == 0
    q = torch.tensor([0.95, 0.5, 0.05])
    assert torch.isclose(pseudo_loss(torch.tensor([0.95, 0.0001, 0.05]), q), pseudo_loss(torch.tensor([0.95, 0.9, 0.05]), q))
