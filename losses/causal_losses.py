from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.common import (
    charbonnier_loss,
    gradient_map,
    masked_mean,
    ms_ssim_loss,
    ssim_loss,
)
from losses.factor_causal_losses import (
    DEFAULT_FACTOR_NAMES,
    content_invariance_loss,
    extract_pair_metadata,
    factor_cross_cf_ranking_loss,
    factor_prediction_loss,
    factor_reliability_supervision_loss,
    finite_loss,
    get_factor_names_from_metadata,
    spatial_content_invariance_loss,
)
from losses.loss_profiles import resolve_causal_loss_config
from utils.image_tensors import rgb_chromaticity as chromaticity
from utils.image_tensors import rgb_to_luma


def normalize_model_output(output: Any) -> dict[str, Any]:
    """Normalize model outputs to {"y_pred": tensor, "aux": dict}.

    Supported forms:
    - Tensor: treated as y_pred with an empty aux dict.
    - Dict with y_pred and optional aux.
    - Existing flat model dicts where auxiliary tensors live at top level.
    """
    if torch.is_tensor(output):
        return {"y_pred": output, "aux": {}}
    if not isinstance(output, Mapping):
        raise TypeError(f"Unsupported model output type: {type(output)!r}.")

    y_pred = output.get("y_pred", output.get("pred", output.get("output")))
    if not torch.is_tensor(y_pred):
        raise KeyError("Model output must contain a tensor under 'y_pred', 'pred', or 'output'.")

    aux: dict[str, Any] = {}
    raw_aux = output.get("aux")
    if isinstance(raw_aux, Mapping):
        aux.update(raw_aux)
    for key, value in output.items():
        if key not in {"y_pred", "pred", "output", "aux"}:
            aux.setdefault(key, value)
    return {"y_pred": y_pred, "aux": aux}


def chromaticity_consistency_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    low_luma_threshold: float = 0.04,
    eps: float = 1e-4,
) -> torch.Tensor:
    pred_chr = chromaticity(pred, eps=eps)
    target_chr = chromaticity(target, eps=eps)
    mask = (rgb_to_luma(target) > low_luma_threshold).to(dtype=target.dtype)
    diff = (pred_chr - target_chr).abs().mean(dim=1, keepdim=True)
    denom = mask.sum().clamp_min(1.0)
    return (diff * mask).sum() / denom


def rgb_statistics_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match per-channel mean and contrast to reduce global white-balance drift."""
    pred_mean = pred.mean(dim=(2, 3))
    target_mean = target.mean(dim=(2, 3))
    pred_std = pred.flatten(2).std(dim=2, unbiased=False)
    target_std = target.flatten(2).std(dim=2, unbiased=False)
    return F.l1_loss(pred_mean, target_mean) + 0.5 * F.l1_loss(pred_std, target_std)


def reliability_ranking_loss(
    aux_mild: Mapping[str, Any],
    aux_strong: Mapping[str, Any],
    zero: torch.Tensor,
    margin: float = 0.02,
) -> torch.Tensor:
    # The two exposure weights sum to one. Compare maximum confidence and uncertainty.
    mild_maps = _mean_factor_reliability(aux_mild)
    strong_maps = _mean_factor_reliability(aux_strong)
    if mild_maps is None or strong_maps is None:
        return zero

    a_dark_mild, a_bright_mild, u_mild = mild_maps
    a_dark_strong, a_bright_strong, u_strong = strong_maps
    if not all(torch.is_tensor(t) for t in (a_dark_mild, a_dark_strong, a_bright_mild, a_bright_strong)):
        return zero

    margin_t = zero.new_tensor(float(margin))
    conf_mild = torch.maximum(a_dark_mild, a_bright_mild).mean()
    conf_strong = torch.maximum(a_dark_strong, a_bright_strong).mean()
    loss_conf = F.relu(margin_t + conf_strong - conf_mild)

    if torch.is_tensor(u_mild) and torch.is_tensor(u_strong):
        loss_uncertain = F.relu(margin_t + u_mild.mean() - u_strong.mean())
        return torch.nan_to_num(loss_conf + loss_uncertain, nan=0.0, posinf=1.0e4, neginf=1.0e4)
    return torch.nan_to_num(loss_conf, nan=0.0, posinf=1.0e4, neginf=1.0e4)


def _mean_factor_reliability(aux: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    factor_reliability = aux.get("factor_reliability")
    if not isinstance(factor_reliability, Mapping) or not factor_reliability:
        return None

    a_dark_values: list[torch.Tensor] = []
    a_bright_values: list[torch.Tensor] = []
    u_values: list[torch.Tensor] = []
    for factor, rel in factor_reliability.items():
        if not isinstance(rel, Mapping):
            continue
        a_dark = rel.get("a_dark")
        a_bright = rel.get("a_bright")
        if not torch.is_tensor(a_dark) or not torch.is_tensor(a_bright):
            continue
        a_dark_values.append(a_dark)
        a_bright_values.append(a_bright)
        u = rel.get("uncertainty")
        if torch.is_tensor(u):
            u_values.append(u)

    if not a_dark_values:
        return None
    mean_a_dark = torch.stack(a_dark_values, dim=0).mean(dim=0)
    mean_a_bright = torch.stack(a_bright_values, dim=0).mean(dim=0)
    mean_u = torch.stack(u_values, dim=0).mean(dim=0) if u_values else None
    return mean_a_dark, mean_a_bright, mean_u


def correction_regularization_loss(
    aux_left: Mapping[str, Any],
    aux_right: Mapping[str, Any],
    zero: torch.Tensor,
) -> torch.Tensor:
    total = zero
    count = 0
    for aux in (aux_left, aux_right):
        rgb_gain = aux.get("rgb_gain")
        rgb_correction = aux.get("rgb_correction")
        if torch.is_tensor(rgb_gain):
            total = total + (rgb_gain - 1.0).abs().mean()
            count += 1
        if torch.is_tensor(rgb_correction):
            total = total + rgb_correction.abs().mean()
            # The combined correction represents two RGB offsets.
            count += 2
    return total / max(count, 1)


class CausalMEFLoss(nn.Module):
    """Loss wrapper for factor-aware counterfactual intervention pretraining."""

    group_loss_keys = (
        "loss_total",
        "group_reconstruction",
        "group_invariance",
        "group_factor_supervision",
        "group_factor_prediction",
        "group_reliability",
    )

    loss_keys = (
        *group_loss_keys,
        "loss_rec",
        "loss_ssim",
        "loss_grad",
        "loss_chrom",
        "loss_rgb_stat",
        "loss_cf_out",
        "loss_rank",
        "loss_reg",
        "loss_content_inv",
        "loss_content_inv_global",
        "loss_content_inv_spatial",
        "loss_factor_reliability",
        "loss_factor_rank",
        "loss_factor_prediction",
    )

    def __init__(self, cfg: Mapping[str, Any] | None = None, stage: str = "pretrain") -> None:
        super().__init__()
        resolved = resolve_causal_loss_config(cfg, stage=stage)
        self.resolved_config = resolved
        self.component_weights = resolved["component_weights"]
        causal_cfg = resolved["causal_options"]

        self.use_reconstruction = bool(causal_cfg["use_reconstruction"])
        self.use_ssim = bool(causal_cfg["use_ssim"])
        self.use_grad = bool(causal_cfg["use_grad"])
        self.use_cf_output_consistency = bool(causal_cfg["use_cf_output_consistency"])
        self.use_chromaticity = bool(causal_cfg["use_chromaticity"])
        self.use_rgb_statistics = bool(causal_cfg["use_rgb_statistics"])
        self.use_reliability_ranking = bool(causal_cfg["use_reliability_ranking"])
        self.use_correction_reg = bool(causal_cfg["use_correction_reg"])
        self.use_content_invariance = bool(causal_cfg["use_content_invariance"])
        self.use_factor_reliability = bool(causal_cfg["use_factor_reliability"])
        self.use_factor_rank = bool(causal_cfg["use_factor_rank"])
        self.use_factor_prediction = bool(causal_cfg["use_factor_prediction"])
        active = tuple(key for key, weight in self.component_weights.items() if weight > 0)
        diagnostics = ("loss_content_inv_global", "loss_content_inv_spatial") if self.use_content_invariance else ()
        self.loss_keys = (*self.group_loss_keys, *active, *diagnostics)
        self.require_metadata_for_factor_losses = bool(
            causal_cfg.get("require_metadata_for_factor_losses", False)
        )
        self.factor_reliability_loss_mode = str(causal_cfg["factor_reliability_loss_mode"])
        self.factor_uncertainty_target_mode = str(causal_cfg["factor_uncertainty_target_mode"])
        self.factor_rank_margin = float(causal_cfg["factor_rank_margin"])
        self.content_invariance_distance = str(causal_cfg["content_invariance_distance"])
        self.content_invariance_spatial_weight = float(causal_cfg["content_invariance_spatial_weight"])
        if not 0.0 <= self.content_invariance_spatial_weight <= 1.0:
            raise ValueError("content_invariance_spatial_weight must be finite and in [0, 1].")
        if self.content_invariance_distance not in {"cosine", "l1"}:
            raise ValueError(f"Unsupported content_invariance_distance: {self.content_invariance_distance!r}.")
        self._warned_missing_metadata = False

        self.chrom_luma_threshold = float(causal_cfg["chrom_luma_threshold"])
        self.chrom_eps = float(causal_cfg["chrom_eps"])
        self.rank_margin = float(causal_cfg["rank_margin"])

    def forward(
        self,
        outputs_left: Any,
        outputs_right: Any,
        target: torch.Tensor | None,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not torch.is_tensor(target):
            raise ValueError("CausalMEFLoss requires a target tensor for counterfactual pretraining.")
        if target.ndim != 4 or target.shape[1] != 3:
            raise ValueError(f"target must have shape [B,3,H,W], got {tuple(target.shape)}.")

        out_left = normalize_model_output(outputs_left)
        out_right = normalize_model_output(outputs_right)
        y_left = out_left["y_pred"]
        y_right = out_right["y_pred"]
        aux_left = out_left["aux"]
        aux_right = out_right["aux"]
        if y_left.shape != target.shape or y_right.shape != target.shape:
            raise ValueError(
                "y_pred and target must have matching shapes, got "
                f"left={tuple(y_left.shape)}, right={tuple(y_right.shape)}, target={tuple(target.shape)}."
            )

        zero = target.new_zeros(())
        loss_rec = (
            charbonnier_loss(y_left, target) + charbonnier_loss(y_right, target)
            if self.use_reconstruction
            else zero
        )
        loss_ssim = (
            ssim_loss(y_left, target) + ssim_loss(y_right, target)
            if self.use_ssim
            else zero
        )
        loss_grad = (
            charbonnier_loss(gradient_map(y_left), gradient_map(target))
            + charbonnier_loss(gradient_map(y_right), gradient_map(target))
            if self.use_grad
            else zero
        )
        loss_chrom = (
            chromaticity_consistency_loss(
                y_left,
                target,
                low_luma_threshold=self.chrom_luma_threshold,
                eps=self.chrom_eps,
            )
            + chromaticity_consistency_loss(
                y_right,
                target,
                low_luma_threshold=self.chrom_luma_threshold,
                eps=self.chrom_eps,
            )
            if self.use_chromaticity
            else zero
        )
        loss_rgb_stat = (
            rgb_statistics_loss(y_left, target) + rgb_statistics_loss(y_right, target)
            if self.use_rgb_statistics
            else zero
        )
        loss_rank = (
            reliability_ranking_loss(aux_left, aux_right, zero, margin=self.rank_margin)
            if self.use_reliability_ranking
            else zero
        )
        loss_reg = (
            correction_regularization_loss(aux_left, aux_right, zero)
            if self.use_correction_reg
            else zero
        )
        factor_names = self._factor_names_from_outputs(metadata, aux_left, aux_right)
        meta_left = extract_pair_metadata(metadata, "left") if metadata is not None else None
        meta_right = extract_pair_metadata(metadata, "right") if metadata is not None else None
        loss_cf_out = zero
        if self.use_cf_output_consistency:
            if meta_left and "observable_mask" in meta_left.get("pair", {}):
                mask = meta_left["pair"]["observable_mask"] * meta_right["pair"]["observable_mask"]
                loss_cf_out = masked_mean((y_left.float() - y_right.float()).abs().mean(1, keepdim=True), mask)
            else:
                loss_cf_out = F.l1_loss(y_left, y_right)
        metadata_losses_enabled = (
            self.use_factor_reliability
            or self.use_factor_rank
            or self.use_factor_prediction
        )
        if metadata is None and metadata_losses_enabled:
            if self.require_metadata_for_factor_losses:
                raise ValueError(
                    "Factor causal losses require counterfactual metadata, but metadata=None. "
                    "Pass canonical pairwise metadata or set "
                    "causal.require_metadata_for_factor_losses: false."
                )
            if not self._warned_missing_metadata:
                warnings.warn(
                    "metadata=None in CausalMEFLoss; factor reliability/rank/prediction losses "
                    "will return zero for this run.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned_missing_metadata = True

        loss_content_inv_global = zero
        loss_content_inv_spatial = zero
        spatial_weight = self.content_invariance_spatial_weight
        if self.use_content_invariance and spatial_weight < 1.0:
            loss_content_inv_global = content_invariance_loss(
                aux_left,
                aux_right,
                zero,
                keys=("content_fused",),
                distance=self.content_invariance_distance,
            )
        if self.use_content_invariance and spatial_weight > 0.0:
            mask_key = "detail_valid_mask" if meta_left and "observable_mask" in meta_left.get("pair", {}) else "content_valid_mask"
            valid_left = {slot: meta_left.get(slot, {}).get(mask_key) for slot in ("dark", "bright")} if meta_left else None
            valid_right = {slot: meta_right.get(slot, {}).get(mask_key) for slot in ("dark", "bright")} if meta_right else None
            masks_available = valid_left is not None and valid_right is not None and all(
                torch.is_tensor(mask) for source in (valid_left, valid_right) for mask in source.values()
            )
            loss_content_inv_spatial = spatial_content_invariance_loss(
                aux_left, aux_right, distance=self.content_invariance_distance,
                valid_left=valid_left if masks_available else None,
                valid_right=valid_right if masks_available else None,
            )
        loss_content_inv = (
            (1.0 - spatial_weight) * loss_content_inv_global
            + spatial_weight * loss_content_inv_spatial
        )
        loss_factor_reliability = zero
        if self.use_factor_reliability and meta_left is not None and meta_right is not None:
            loss_factor_reliability = 0.5 * (
                factor_reliability_supervision_loss(
                    aux_left,
                    meta_left,
                    factor_names,
                    zero,
                    reliability_loss_mode=self.factor_reliability_loss_mode,
                    uncertainty_target_mode=self.factor_uncertainty_target_mode,
                )
                + factor_reliability_supervision_loss(
                    aux_right,
                    meta_right,
                    factor_names,
                    zero,
                    reliability_loss_mode=self.factor_reliability_loss_mode,
                    uncertainty_target_mode=self.factor_uncertainty_target_mode,
                )
            )
        loss_factor_rank = (
            factor_cross_cf_ranking_loss(
                aux_left,
                aux_right,
                meta_left,
                meta_right,
                factor_names,
                zero,
                margin=self.factor_rank_margin,
            )
            if self.use_factor_rank and meta_left is not None and meta_right is not None
            else zero
        )
        loss_factor_prediction = zero
        if self.use_factor_prediction and meta_left is not None and meta_right is not None:
            loss_factor_prediction = 0.5 * (
                factor_prediction_loss(aux_left, meta_left, factor_names, zero)
                + factor_prediction_loss(aux_right, meta_right, factor_names, zero)
            )
        raw = {
            "rec": loss_rec, "ssim": loss_ssim, "grad": loss_grad, "chrom": loss_chrom,
            "rgb_stat": loss_rgb_stat, "reg": loss_reg, "cf_out": loss_cf_out, "rank": loss_rank,
            "content_inv": loss_content_inv, "factor_prediction": loss_factor_prediction,
            "factor_reliability": loss_factor_reliability, "factor_rank": loss_factor_rank,
        }
        raw = {name: finite_loss(value) if value is not zero else zero for name, value in raw.items()}
        if self.component_weights["loss_ms_ssim"] > 0:
            raw["ms_ssim"] = ms_ssim_loss(y_left, target) + ms_ssim_loss(y_right, target)

        terms = {name: self.component_weights["loss_" + name] * value for name, value in raw.items()}
        reconstruction = (terms["rec"] + terms["ssim"] + terms["grad"] + terms["chrom"]
                          + terms["rgb_stat"] + terms["reg"])
        if "ms_ssim" in terms:
            reconstruction = reconstruction + terms["ms_ssim"]
        invariance = terms["cf_out"] + terms["content_inv"]
        prediction = terms["factor_prediction"]
        reliability = terms["factor_reliability"] + terms["factor_rank"] + terms["rank"]
        factor_supervision = prediction + reliability
        total = reconstruction + invariance + factor_supervision

        losses = {
            "loss_total": finite_loss(total),
            "group_reconstruction": finite_loss(reconstruction),
            "group_invariance": finite_loss(invariance),
            "group_factor_supervision": finite_loss(factor_supervision),
            "group_factor_prediction": finite_loss(prediction),
            "group_reliability": finite_loss(reliability),
        }
        for name, value in raw.items():
            losses["loss_" + name] = value
            losses["weighted_" + name] = terms[name]
        losses["loss_content_inv_global"] = loss_content_inv_global
        losses["loss_content_inv_spatial"] = loss_content_inv_spatial
        return losses["loss_total"], losses

    @staticmethod
    def _factor_names_from_outputs(
        metadata: Mapping[str, Any] | None,
        aux_left: Mapping[str, Any],
        aux_right: Mapping[str, Any],
    ) -> tuple[str, ...]:
        fallback: tuple[str, ...] = DEFAULT_FACTOR_NAMES
        for aux in (aux_left, aux_right):
            values = aux.get("degradation_factors")
            if values:
                fallback = tuple(str(value) for value in values)
                break
        return get_factor_names_from_metadata(metadata, fallback=fallback)
