"""Reconstruction, structure, detail and perceptual losses on paired SICE data."""

from collections.abc import Mapping
from math import isfinite

import torch
import torch.nn.functional as F
from torch import nn

from losses.common import luminance_band_loss, ms_ssim_loss
from losses.perceptual import LPIPSDistance


class SupervisedLoss(nn.Module):
    def __init__(self, weights: Mapping[str, float]):
        super().__init__()
        self.weights = {name: float(value) for name, value in weights.items()}
        names = ("l1", "ms_ssim", "luminance_band", "lpips")
        if self.weights.keys() - set(names) or any(v < 0 or not isfinite(v) for v in self.weights.values()):
            raise ValueError(f"Expected nonnegative weights for {names}, got {weights}")
        self.components = tuple(name for name in names if self.weights.get(name, 0) > 0)
        if not self.components:
            raise ValueError("At least one supervised loss must have a positive weight.")
        self.perceptual = LPIPSDistance() if "lpips" in self.components else None

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        functions = {"l1": F.l1_loss, "ms_ssim": ms_ssim_loss, "luminance_band": luminance_band_loss,
                     "lpips": self.perceptual}
        total = prediction.new_zeros(())
        terms = {}
        for name in self.components:
            loss = functions[name](prediction, target)
            weighted = self.weights[name] * loss
            terms["loss_" + name] = loss
            terms["weighted_" + name] = weighted
            total = total + weighted
        return {**terms, "loss_total": total}
