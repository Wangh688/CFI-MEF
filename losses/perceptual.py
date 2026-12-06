"""Differentiable reference LPIPS for RGB tensors in [0, 1]."""

import torch
from torch import nn


class LPIPSDistance(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from lpips import LPIPS

        self.metric = LPIPS(net="alex", version="0.1", verbose=False).requires_grad_(False)
        self.eval()

    def forward(self, prediction: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            return self.metric(prediction.float(), reference.detach().float(), normalize=True).mean()
