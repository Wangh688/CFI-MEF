from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from models.factory import build_fusion
from models.fusion import predict_fused_rgb
from utils.checkpoint_compat import model_weights


class CFIMEFInferenceWrapper(nn.Module):
    """Return the fused RGB tensor for a pair of exposures."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor, scene_stats=None) -> torch.Tensor:
        return predict_fused_rgb(self.model, image_a, image_b, scene_stats)


def build_inference_model(
    checkpoint: Mapping[str, Any],
    device: torch.device,
    *,
    strict: bool = True,
) -> CFIMEFInferenceWrapper:
    """Create one inference model from an already loaded checkpoint or state dictionary."""
    config = checkpoint.get("config", {}).get("model", {})
    model = build_fusion(config, profile="inference").to(device)
    result = model.load_state_dict(model_weights(checkpoint), strict=strict)
    if result.missing_keys or result.unexpected_keys:
        warnings.warn(
            f"Partial CFI-MEF checkpoint: missing={result.missing_keys}, "
            f"unexpected={result.unexpected_keys}",
            RuntimeWarning,
            stacklevel=2,
        )
    return CFIMEFInferenceWrapper(model).eval()


def load_cfi_mef_checkpoint(
    checkpoint_path: str | Path, device: torch.device, *, strict: bool = True
) -> CFIMEFInferenceWrapper:
    """Load the CFI-MEF architecture used by training and evaluation."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    return build_inference_model(checkpoint, device, strict=strict)
