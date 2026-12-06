"""Deterministic reconstruction from a coarse color guide and two source exposures."""

import torch
from torch import nn
from torch.nn import functional as F

from models.exposure_refinement import ExposureEvidence
from utils.image_tensors import rgb_to_luma


def coarse_color_guide(rgb: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(rgb, 16, stride=16, ceil_mode=True, count_include_pad=False)


class LocalResidual(nn.Module):
    """Refine local features with two 3x3 convolutions and a residual connection."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


class RefinementUpsample(nn.Module):
    def __init__(self, channels: int, skip_channels: int) -> None:
        super().__init__()
        self.smooth = nn.Conv2d(channels, skip_channels, 1)
        self.detail = nn.Sequential(nn.Conv2d(channels, 4 * skip_channels, 1), nn.PixelShuffle(2))
        self.fuse = nn.Sequential(
            nn.Conv2d(3 * skip_channels, skip_channels, 1), nn.SiLU(), LocalResidual(skip_channels)
        )

    def forward(self, x, skip):
        height, width = skip.shape[-2:]
        smooth = F.interpolate(self.smooth(x), scale_factor=2, mode="bilinear", align_corners=False)
        detail = self.detail(x)
        return self.fuse(torch.cat((skip, smooth[..., :height, :width], detail[..., :height, :width]), dim=1))


class ConditionalExposureRefinement(ExposureEvidence):
    """Reconstruct luminance and two independent chroma corrections at the input resolution."""

    def __init__(self, factors: tuple[str, ...], channels: int) -> None:
        super().__init__(factors)
        self.full = nn.Sequential(nn.Conv2d(13, channels, 3, padding=1), nn.SiLU(), LocalResidual(channels))
        self.encode_half = nn.Sequential(
            nn.Conv2d(channels, 2 * channels, 3, stride=2, padding=1), nn.SiLU(), LocalResidual(2 * channels)
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(2 * channels, 4 * channels, 3, stride=2, padding=1), nn.SiLU(),
            LocalResidual(4 * channels), LocalResidual(4 * channels),
        )
        self.decode_half = RefinementUpsample(4 * channels, 2 * channels)
        self.decode_full = RefinementUpsample(2 * channels, channels)
        self.correction = nn.Conv2d(channels, 3, 3, padding=1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, coarse, dark, bright, reliability, *, protection=None):
        guide = coarse_color_guide(coarse)
        # Align the 16-pixel guide cells to the source grid, including partial boundary cells.
        guide = F.interpolate(guide, scale_factor=16, mode="bilinear", align_corners=False)
        guide = guide[..., :coarse.size(-2), :coarse.size(-1)]
        source_y = torch.cat((rgb_to_luma(dark), rgb_to_luma(bright)), dim=1)
        detail, color = self.source_weights(dark, bright, source_y, reliability)
        full = self.full(torch.cat((dark, bright, guide, detail, color), dim=1))
        half = self.encode_half(full)
        decoded = self.decode_full(self.decode_half(self.bottleneck(half), half), full)
        # Keep the decoder's exposure as the anchor while allowing signed changes in every color direction.
        correction = 0.20 * torch.tanh(self.correction(decoded))
        luma, red_green, blue_green = correction.chunk(3, dim=1)
        if protection is not None:
            under, over = source_y.split(1, dim=1)
            clipped = ((over - 0.95) / 0.05).clamp(0, 1)
            usable = torch.minimum((under - 0.02) / 0.08, (0.98 - under) / 0.08).clamp(0, 1)
            clipping = reliability["clipping"]
            evidence = clipped * usable * clipping["a_dark"] * (1 - clipping["uncertainty"])
            luma = luma - protection * evidence * luma.relu()
        chroma = torch.cat((red_green, torch.zeros_like(luma), blue_green), dim=1)
        return (coarse + luma + (chroma - rgb_to_luma(chroma))).clamp(0, 1)
