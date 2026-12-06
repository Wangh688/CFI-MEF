"""Checkpoint serialization and migration for CFI-MEF."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import random
from typing import Any
import warnings

import numpy as np
import torch

from utils.file_io import atomic_output


def legacy_rgb_ranges(config: Mapping[str, Any], *, pretrain: bool) -> tuple[float, float]:
    bias = float(config.get("rgb_bias_range", 0.10))
    residual = float(config.get("rgb_residual_range", 0.10 if pretrain else 0.15))
    return bias, residual


def model_weights(checkpoint: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    """Fold a legacy decoder projection at the checkpoint boundary."""
    state = checkpoint.get("model", checkpoint)
    candidates = ("decoder.map_head.3.weight", "decoder.map_head.3.bias",
                  "retinex_decoder.map_head.3.weight", "retinex_decoder.map_head.3.bias")
    old_keys = [key for key in candidates if key in state and state[key].shape[:1] == (11,)]
    if not old_keys:
        return state
    # With no saved ranges, assign equal shares to the two original projections.
    share = 0.5
    cfg = checkpoint.get("config", {})
    if "model" in cfg and "rgb_correction_range" not in cfg["model"]:
        bias, residual = legacy_rgb_ranges(cfg["model"], pretrain="causal" in cfg)
        share = bias / (bias + residual) if bias + residual else 0.5
    converted = dict(state)
    for key in old_keys:
        value = state[key]
        correction = torch.lerp(value[8:11], value[5:8], share)
        converted[key] = torch.cat((value[:5], correction))
    warnings.warn(
        "Converted the legacy RGB projection to one correction. Distinct trained branches "
        "are approximated. Use the original release to reproduce their exact predictions.",
        UserWarning, stacklevel=2,
    )
    return converted


def artifact_strength_row(value: torch.Tensor) -> torch.Tensor:
    """Old projections were [blur, (JPEG), strength, severity]."""
    if value.shape[:1] in ((3,), (4,)):
        return value[-2:-1].clone()
    return value


def migrate_artifact_optimizer_state(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
    for name, parameter in model.named_parameters():
        if not name.endswith(("factor_prediction_head.heads.artifact.4.weight",
                              "factor_prediction_head.heads.artifact.4.bias")):
            continue
        for key, value in optimizer.state.get(parameter, {}).items():
            if torch.is_tensor(value) and value.ndim == parameter.ndim and value.shape != parameter.shape:
                strength = artifact_strength_row(value)
                if strength.shape != parameter.shape:
                    raise ValueError(f"Unexpected optimizer state shape for {name}.{key}: {value.shape}")
                optimizer.state[parameter][key] = strength


def load_optimizer_state(model: torch.nn.Module, optimizer: torch.optim.Optimizer, state: dict) -> None:
    optimizer.load_state_dict(state)
    migrate_artifact_optimizer_state(model, optimizer)
    # Two old Adam histories do not determine the moments of the merged gradient.
    for name, parameter in model.named_parameters():
        if name in ("decoder.map_head.3.weight", "decoder.map_head.3.bias"):
            moment = optimizer.state.get(parameter, {}).get("exp_avg")
            if moment is not None and moment.shape[0] == 11 and parameter.shape[0] == 8:
                del optimizer.state[parameter]


def capture_rng_state(intervention_rng: torch.Generator | None = None) -> dict[str, Any]:
    name, keys, pos, has_gauss, cached = np.random.get_state()
    state = {"python": random.getstate(), "numpy": (name, keys.tolist(), pos, has_gauss, cached),
             "torch": torch.get_rng_state(),
             "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    if intervention_rng is not None:
        state["intervention"] = intervention_rng.get_state()
    return state


def restore_rng_state(state: dict[str, Any], intervention_rng: torch.Generator | None = None) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
    if intervention_rng is not None and "intervention" in state:
        intervention_rng.set_state(state["intervention"].cpu())


def training_state(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                   scaler: Any, epoch: int, global_step: int, config: dict[str, Any],
                   intervention_rng: torch.Generator | None = None) -> dict[str, Any]:
    return {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch, "global_step": global_step, "config": config,
            "rng_state": capture_rng_state(intervention_rng)}


def atomic_save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    with atomic_output(path) as temporary:
        torch.save(payload, temporary)
