"""Joint exposure curves measured on paired SICE training images."""
import csv
from pathlib import Path

import torch
from torch.nn import functional as F

from utils.image_tensors import rgb_to_luma


class SICEBrackets:
    def __init__(self, table: str, bright_probability: float = 0.0):
        path = Path(__file__).resolve().parents[1] / table
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        columns = ("center_ev", "span_ev", "gamma", "mean_y", "gap_y")
        values = torch.tensor([[float(row[key]) for key in columns] for row in rows])
        self.curves = values[:, :3]
        # Mix empirical scene frequencies with equal probability for the two groups.
        brightness = values[:, 3:]
        dim_narrow = (brightness <= brightness.quantile(0.25, dim=0)).all(dim=1)
        counts = dim_narrow.long().bincount(minlength=2)
        self.weights = 0.5 / len(rows) + 0.5 / (counts.count_nonzero() * counts[dim_narrow.long()])
        center, span, _ = self.curves.unbind(1)
        self.bright_probability = bright_probability
        self.max_shift = 4.0
        self.ev_bound = (center.abs() + span.abs() / 2).max().item()
        if bright_probability:
            shifted_bound = ((center + self.max_shift).abs() + span.abs() / 2).max().item()
            self.ev_bound = max(self.ev_bound, shifted_bound)

    def _bright_shift(self, target, center, span, gamma, desired):
        # Estimate visible highlight coverage from the same RGB response used by the generator.
        shifts = torch.linspace(0, self.max_shift, 9, device=target.device)
        preview = F.adaptive_avg_pool2d(target.float(), (32, 32)).unsqueeze(1)
        exposure = center.unsqueeze(1) + shifts.view(1, -1, 1, 1, 1)
        span, gamma = span.unsqueeze(1), gamma.unsqueeze(1)

        def luma(ev):
            rgb = (preview * ev.exp2()).clamp(1e-6, 4).pow(gamma).clamp_max(1)
            return rgb_to_luma(rgb.flatten(0, 1)).reshape(len(target), len(shifts), -1)

        dark, bright = luma(exposure - span / 2), luma(exposure + span / 2)
        usable = (dark >= 25 / 255) & (dark <= 230 / 255)
        coverage = (usable & (bright >= 250 / 255)).float().mean(-1)
        error = (coverage - desired).abs() + (0.35 - dark.mean(-1)).clamp_min(0)
        return shifts[error.argmin(1)]

    def sample(self, target: torch.Tensor, generator: torch.Generator | None):
        indices = torch.multinomial(self.weights, target.shape[0], replacement=True, generator=generator)
        center, span, gamma = self.curves[indices].to(target).view(-1, 3, 1, 1, 1).unbind(1)
        if self.bright_probability:
            selected = torch.where(torch.rand(len(target), generator=generator) < self.bright_probability)[0]
            if len(selected):
                desired = 0.35 + 0.45 * torch.rand(len(selected), 1, generator=generator)
                idx = selected.to(target.device)
                shift = self._bright_shift(target[idx], center[idx], span[idx], gamma[idx],
                                           desired.to(target))
                center = center.clone()
                center[idx] += shift.view(-1, 1, 1, 1)
        return (center - span / 2, gamma), (center + span / 2, gamma)
