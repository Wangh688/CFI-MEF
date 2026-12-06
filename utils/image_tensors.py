"""Image tensor conversions shared by the model, datasets and training losses."""

import torch
from torch.nn import functional as F


def rgb_to_luma(x: torch.Tensor) -> torch.Tensor:
    """Return luminance for RGB tensors in [0, 1]."""
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"Expected RGB tensor shape [B,3,H,W], got {tuple(x.shape)}.")
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def rgb_chromaticity(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return x / x.sum(dim=1, keepdim=True).clamp_min(eps)


def exposure_statistics(dark: torch.Tensor, bright: torch.Tensor) -> torch.Tensor:
    """Compute 18 statistics from the complete pair (NCHW, RGB8 or floats in [0,1])."""
    summaries = []
    for frame in (dark, bright):
        height, width = frame.shape[-2:]
        ratio = min(1.0, 192 / max(height, width))
        h, w = max(1, round(height * ratio)), max(1, round(width * ratio))
        rows = ((2 * torch.arange(h, device=frame.device) + 1) * height) // (2 * h)
        cols = ((2 * torch.arange(w, device=frame.device) + 1) * width) // (2 * w)
        thumb = frame[..., rows[:, None], cols].float()
        if frame.dtype == torch.uint8:
            thumb = thumb / 255
        thumb = F.avg_pool2d(thumb, 2, ceil_mode=True, count_include_pad=False)
        y = rgb_to_luma(thumb).flatten(1)
        mean = y.mean(1)
        lo, mid, hi = torch.quantile(y, y.new_tensor([0.1, 0.5, 0.9]), dim=1)
        red, _, blue = thumb.mean((2, 3)).unbind(1)
        summaries.append(torch.stack((
            mean, y.std(1, unbiased=False), lo, mid, hi,
            (y < 0.05).float().mean(1), (y > 0.95).float().mean(1), red - mean, blue - mean,
        ), dim=1))
    return torch.cat(summaries, dim=1)
