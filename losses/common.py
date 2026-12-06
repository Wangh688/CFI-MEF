"""Differentiable reconstruction losses for normalized image tensors."""

import torch
import torch.nn.functional as F
from utils.image_tensors import rgb_to_luma


def luminance_band_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match reference detail at intermediate spatial scales."""
    def band(rgb):
        y = F.avg_pool2d(rgb_to_luma(rgb.float()), 2, stride=2)
        smooth = F.avg_pool2d(F.pad(y, (4, 4, 4, 4), mode="reflect"), 9, stride=1)
        return y - smooth

    return F.l1_loss(band(pred), band(target))


def masked_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (value.float() * weight).sum() / weight.float().sum().clamp_min(1e-6)


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((pred - target) ** 2 + eps**2).mean()


def ssim_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same shape, got {x.shape} and {y.shape}.")
    c1 = 0.01**2
    c2 = 0.03**2
    kernel_size = 11
    padding = kernel_size // 2

    mu_x = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=padding)
    mu_y = F.avg_pool2d(y, kernel_size=kernel_size, stride=1, padding=padding)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x = F.avg_pool2d(x * x, kernel_size=kernel_size, stride=1, padding=padding) - mu_x2
    sigma_y = F.avg_pool2d(y * y, kernel_size=kernel_size, stride=1, padding=padding) - mu_y2
    sigma_xy = F.avg_pool2d(x * y, kernel_size=kernel_size, stride=1, padding=padding) - mu_xy

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x + sigma_y + c2)
    return (1.0 - (numerator / denominator.clamp_min(1e-8)).mean()).clamp_min(0.0)


def ms_ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Five-scale RGB MS-SSIM loss for images in [0, 1]."""
    from pytorch_msssim import ms_ssim

    if pred.ndim != 4 or pred.shape != target.shape:
        raise ValueError(f"Expected matching NCHW images, got {pred.shape} and {target.shape}.")
    if min(pred.shape[-2:]) <= 160:
        raise ValueError("Five-scale MS-SSIM with an 11-pixel window needs both sides >= 161.")
    # Local variances and fractional powers need FP32 even inside the training autocast.
    with torch.autocast(device_type=pred.device.type, enabled=False):
        return 1.0 - ms_ssim(pred.float(), target.float(), data_range=1.0, size_average=True)


def gradient_map(x: torch.Tensor) -> torch.Tensor:
    grad_x = x[..., :, 1:] - x[..., :, :-1]
    grad_y = x[..., 1:, :] - x[..., :-1, :]
    grad_x = F.pad(grad_x, (0, 1, 0, 0))
    grad_y = F.pad(grad_y, (0, 0, 0, 1))
    return torch.cat([grad_x, grad_y], dim=1)


def gradient_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(gradient_map(x), gradient_map(y))
