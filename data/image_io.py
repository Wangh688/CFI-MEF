from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image


ResizeMode = Literal["none", "fused_to_ref", "all_to_fused"]


def read_rgb8(path: str | Path) -> np.ndarray:
    """Read the native RGB8 pixels used by fusion and evaluation."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def read_rgb(path: str | Path) -> np.ndarray:
    """Read RGB float32 in [0, 1], shape [H, W, 3]."""
    return read_rgb8(path).astype(np.float32) / 255.0


def resize_like(img: np.ndarray, ref: np.ndarray, resample: int = Image.BICUBIC) -> np.ndarray:
    """Resize img to ref spatial size. Use only when you explicitly accept resizing."""
    if img.shape[:2] == ref.shape[:2]:
        return img
    pil = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8))
    resized = pil.resize((ref.shape[1], ref.shape[0]), resample=resample)
    return np.asarray(resized).astype(np.float32) / 255.0


def auto_orient_swapped_hw(img: np.ndarray | None, guide: np.ndarray | None) -> np.ndarray | None:
    """Rotate images whose H/W are exactly swapped relative to guide.

    This fixes dataset files saved with a 90-degree orientation mismatch without
    resizing. The rotation direction is selected by lower luminance MAE to guide.
    """
    if img is None or guide is None:
        return img
    if img.shape[:2] == guide.shape[:2]:
        return img
    if img.shape[0] != guide.shape[1] or img.shape[1] != guide.shape[0]:
        return img

    candidates = [np.rot90(img, k=1).copy(), np.rot90(img, k=3).copy()]
    guide_gray = to_gray(guide)
    scores = [
        float(np.mean(np.abs(to_gray(candidate) - guide_gray)))
        if candidate.shape[:2] == guide.shape[:2]
        else float("inf")
        for candidate in candidates
    ]
    return candidates[int(np.argmin(scores))]


def ensure_same_hw(*imgs: np.ndarray) -> None:
    shapes = [img.shape[:2] for img in imgs if img is not None]
    if len(set(shapes)) > 1:
        raise ValueError(f"Image size mismatch: {shapes}. Use --resize-mode if this is intentional.")


def to_gray(img: np.ndarray) -> np.ndarray:
    """RGB [0,1] -> luminance gray [0,1]."""
    if img.ndim == 2:
        return img.astype(np.float32)
    return (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float32)
