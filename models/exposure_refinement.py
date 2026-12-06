"""Use detail and color from the two exposures to refine the decoded RGB image."""

import torch
from torch import nn
from torch.nn import functional as F

from utils.image_tensors import rgb_to_luma


class ExposureEvidence(nn.Module):
    """Source confidence for luminance detail and color, shared by both refiners."""

    def __init__(self, factors: tuple[str, ...]) -> None:
        super().__init__()
        self.detail_factors = tuple(f for f in factors if f in ("noise", "clipping", "artifact")) or factors
        self.color_factors = tuple(f for f in factors if f in ("color", "clipping")) or factors

    @staticmethod
    def _weights(reliability: dict[str, dict[str, torch.Tensor]], factors: tuple[str, ...]) -> torch.Tensor:
        weights = []
        for factor in factors:
            maps = reliability[factor]
            pair = torch.cat((maps["a_dark"], maps["a_bright"]), dim=1)
            weights.append((1 - maps["uncertainty"]) * pair)
        return sum(weights) / len(weights)

    def source_weights(self, dark, bright, source_y, reliability):
        peak = torch.cat((dark.amax(dim=1, keepdim=True), bright.amax(dim=1, keepdim=True)), dim=1)
        detail = self._weights(reliability, self.detail_factors) * (4 * source_y * (1 - source_y))
        color = self._weights(reliability, self.color_factors) * (4 * source_y * (1 - peak))
        return detail, color


class ExposureRefinement(ExposureEvidence):
    """Learn separate borrowing strengths for luminance texture and local chroma."""

    def __init__(self, factors: tuple[str, ...], hidden_channels: int = 12) -> None:
        super().__init__(factors)
        self.gates = nn.Sequential(
            nn.Conv2d(8, hidden_channels, 3, padding=1), nn.SiLU(), nn.Conv2d(hidden_channels, 2, 1)
        )
        nn.init.zeros_(self.gates[-1].weight)
        nn.init.zeros_(self.gates[-1].bias)

    @staticmethod
    def _source(
        rgb: torch.Tensor, local_rgb: torch.Tensor, coarse_luma: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        luma = rgb_to_luma(rgb)
        base = rgb_to_luma(local_rgb)
        # Express source contrast at the decoded brightness. Limit amplification in shadows.
        gain = ((coarse_luma + 0.05) / (base + 0.05)).clamp_max(2.0)
        return luma, gain * (luma - base), gain * (local_rgb - base)

    def forward(
        self, coarse: torch.Tensor, dark: torch.Tensor, bright: torch.Tensor,
        reliability: dict[str, dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        local = torch.cat((coarse, dark, bright), dim=1)
        for _ in range(2):
            local = F.avg_pool2d(local, 3, stride=1, padding=1, count_include_pad=False)
        base, dark_base, bright_base = local.chunk(3, dim=1)
        base_y = rgb_to_luma(base)
        detail = rgb_to_luma(coarse) - base_y
        chroma = base - base_y
        dark_y, dark_detail, dark_chroma = self._source(dark, dark_base, base_y)
        bright_y, bright_detail, bright_chroma = self._source(bright, bright_base, base_y)

        source_y = torch.cat((dark_y, bright_y), dim=1)
        detail_weights, color_weights = self.source_weights(dark, bright, source_y, reliability)
        wd, wb = detail_weights.chunk(2, dim=1)
        detail_gap = wd * (dark_detail - detail) + wb * (bright_detail - detail)
        wd, wb = color_weights.chunk(2, dim=1)
        color_gap = wd * (dark_chroma - chroma) + wb * (bright_chroma - chroma)

        context = torch.cat(
            (base_y, detail.abs(), detail_gap, (dark_detail - bright_detail).abs(),
             detail_weights.sum(1, keepdim=True), color_gap.abs().mean(1, keepdim=True),
             (dark_chroma - bright_chroma).abs().mean(1, keepdim=True), color_weights.sum(1, keepdim=True)),
            dim=1,
        )
        detail_gate, color_gate = self.gates(context).sigmoid().chunk(2, dim=1)
        shift = (detail_gate * detail_gap).clamp(-coarse.amin(1, keepdim=True), 1 - coarse.amax(1, keepdim=True))
        rgb = coarse + shift

        # Scale the whole chroma vector to fit the gamut and preserve the refined luminance.
        color_step = color_gate * color_gap
        room = torch.where(color_step >= 0, 1 - rgb, rgb)
        magnitude = color_step.abs()
        hits_boundary = magnitude > room
        scale = torch.where(hits_boundary, room, 1.0) / torch.where(hits_boundary, magnitude, 1.0)
        return (rgb + scale.amin(1, keepdim=True) * color_step).clamp(0, 1)
