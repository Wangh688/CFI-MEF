"""Resolve explicit component weights for causal pretraining."""

from collections.abc import Mapping
from math import isfinite
from typing import Any


_COMPONENT_FLAGS = {
    "rec": "use_reconstruction",
    "ssim": "use_ssim",
    "grad": "use_grad",
    "chrom": "use_chromaticity",
    "rgb_stat": "use_rgb_statistics",
    "cf_out": "use_cf_output_consistency",
    "rank": "use_reliability_ranking",
    "reg": "use_correction_reg",
    "content_inv": "use_content_invariance",
    "factor_reliability": "use_factor_reliability",
    "factor_rank": "use_factor_rank",
    "factor_prediction": "use_factor_prediction",
    "ms_ssim": None,
}

_DEFAULT_OPTIONS = {
    "require_metadata_for_factor_losses": False,
    "factor_reliability_loss_mode": "l1",
    "factor_uncertainty_target_mode": "max",
    "factor_rank_margin": 0.02,
    "content_invariance_distance": "cosine",
    "content_invariance_spatial_weight": 0.0,
    "chrom_luma_threshold": 0.04,
    "chrom_eps": 1.0e-4,
    "rank_margin": 0.02,
}


def resolve_causal_loss_config(cfg: Mapping[str, Any] | None, stage: str = "pretrain") -> dict[str, Any]:
    """Read loss.components and enable the terms with positive weights."""
    if stage not in ("pretrain", "finetune"):
        raise ValueError(f"Unsupported causal loss stage: {stage!r}.")
    cfg = cfg or {}
    loss = cfg.get("loss", cfg)
    components = loss.get("components") if isinstance(loss, Mapping) else None
    if not isinstance(components, Mapping) or any(str(key).startswith("lambda_") for key in loss):
        raise ValueError("Specify loss weights in loss.components. See configs/pretrain.yaml.")
    causal = cfg.get("causal", {})
    if not isinstance(causal, Mapping):
        raise TypeError("causal configuration must be a mapping.")

    weights = dict.fromkeys(_COMPONENT_FLAGS, 0.0)
    for name, coefficient in components.items():
        if name not in weights:
            raise ValueError(f"Unknown loss component {name!r}. Expected one of {sorted(weights)}.")
        weight = float(coefficient)
        if not isfinite(weight) or weight < 0:
            raise ValueError(f"Invalid weight for {name!r}: {coefficient!r}")
        weights[name] = weight
    if not any(weights.values()):
        raise ValueError("loss.components requires a positive weight for at least one component.")

    options = {**_DEFAULT_OPTIONS, **causal}
    options.update({flag: weights[name] > 0 for name, flag in _COMPONENT_FLAGS.items() if flag})
    return {
        "schema_version": 1,
        "stage": stage,
        "mode": "components",
        "name": str(loss.get("name", "causal_mef_loss")),
        "component_weights": {"loss_" + name: weight for name, weight in weights.items()},
        "causal_options": options,
    }
