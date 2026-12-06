"""Arrange image tensors and feature maps in training sample grids."""

from __future__ import annotations

import torch
from PIL import Image


def tensor_to_pil(tensor: torch.Tensor, *, channels: str = "rgb") -> Image.Image:
    """Convert a [C,H,W] tensor in [0,1] to RGB PIL."""
    if tensor.ndim != 3:
        raise ValueError(f"Expected [C,H,W], got {tuple(tensor.shape)}.")
    tensor = tensor.detach().float().cpu().clamp(0.0, 1.0)
    count = tensor.shape[0]
    if channels == "rgb" and count not in (1, 3):
        raise ValueError(f"Expected 1 or 3 channels, got {tuple(tensor.shape)}.")
    if count == 2 and channels == "first_three":
        raise ValueError("Two channels cannot form an RGB image.")
    if count == 1:
        tensor = tensor.repeat(3, 1, 1)
    elif tensor.shape[0] == 2:
        tensor = torch.cat([tensor, torch.full_like(tensor[:1], 0.5)], dim=0)
    elif tensor.shape[0] != 3:
        tensor = tensor[:3]
    array = (tensor.permute(1, 2, 0).contiguous().numpy() * 255.0).round().astype("uint8")
    return Image.fromarray(array, mode="RGB")


def make_horizontal_grid(images: list[torch.Tensor], *, channels: str = "rgb") -> Image.Image:
    pil_images = [tensor_to_pil(image, channels=channels) for image in images]
    canvas = Image.new(
        "RGB",
        (sum(image.width for image in pil_images), max(image.height for image in pil_images)),
    )
    left = 0
    for image in pil_images:
        canvas.paste(image, (left, 0))
        left += image.width
    return canvas
