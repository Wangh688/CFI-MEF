"""Scene-level exposure controls shared by every crop of an exposure pair."""

import math

import torch
from torch import nn


class SceneExposureControl(nn.Module):
    """Set the illumination gain and the strength of highlight protection from both exposures."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(18, 2)
        nn.init.zeros_(self.linear.weight)
        with torch.no_grad():
            self.linear.bias.copy_(self.linear.bias.new_tensor([0.0, math.log(1 / 9)]))

    def forward(self, stats):
        light, protection = self.linear(stats.to(dtype=self.linear.weight.dtype)).unbind(1)
        return (1 + 0.25 * light.tanh()).view(-1, 1, 1, 1), protection.sigmoid().view(-1, 1, 1, 1)
