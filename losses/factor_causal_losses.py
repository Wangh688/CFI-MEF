from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from losses.common import masked_mean
from utils.factors import DEFAULT_FACTORS as DEFAULT_FACTOR_NAMES


def finite_loss(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=1.0e4, neginf=1.0e4)


def get_factor_names_from_metadata(
    metadata: Mapping[str, Any] | None,
    fallback: tuple[str, ...] | list[str] | None = None,
) -> tuple[str, ...]:
    if metadata is None:
        return tuple(fallback or DEFAULT_FACTOR_NAMES)
    values = metadata.get("factor_names")
    if values is None and isinstance(metadata.get("meta"), Mapping):
        values = metadata["meta"].get("factor_names")
    if values is None:
        return tuple(fallback or DEFAULT_FACTOR_NAMES)
    names = tuple(str(value).strip().lower() for value in values if str(value).strip())
    return names or tuple(fallback or DEFAULT_FACTOR_NAMES)


def extract_pair_metadata(
    metadata: Mapping[str, Any] | None,
    side: str,
) -> Mapping[str, Any] | None:
    if metadata is None:
        return None
    side = str(side).lower()
    if side not in {"left", "right"}:
        raise ValueError(f"side must be 'left' or 'right', got {side!r}.")
    value = metadata.get(f"{side}_pair")
    return value if isinstance(value, Mapping) else None


def spatial_mean_map(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(f"Expected map tensor [B,C,H,W], got {tuple(x.shape)}.")
    return x.mean(dim=(2, 3), keepdim=True)


def flatten_scalar_target(x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    x = x.to(device=reference.device, dtype=reference.dtype)
    if x.ndim == 4 and x.shape[-2:] == (1, 1):
        return x.flatten(1)
    if x.ndim == 2:
        return x
    if x.ndim == 1:
        return x[:, None]
    if x.ndim == 4:
        return x.mean(dim=(2, 3))
    return x.reshape(x.shape[0], -1)


def _as_tensor(value: Any, reference: torch.Tensor | None = None) -> torch.Tensor | None:
    if not torch.is_tensor(value):
        return None
    if reference is None:
        return value
    return value.to(device=reference.device, dtype=reference.dtype)


def _get_nested(mapping: Mapping[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = mapping
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    return value


def _get_factor_reliability(
    aux: Mapping[str, Any],
    factor: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    nested = aux.get("factor_reliability")
    if isinstance(nested, Mapping) and isinstance(nested.get(factor), Mapping):
        rel = nested[factor]
        a_dark = rel.get("a_dark")
        a_bright = rel.get("a_bright")
        u = rel.get("uncertainty")
    else:
        return None
    if not torch.is_tensor(a_dark) or not torch.is_tensor(a_bright):
        return None
    return a_dark, a_bright, u if torch.is_tensor(u) else None


def _prediction_dict_for_view(aux: Mapping[str, Any], view: str) -> Mapping[str, Any] | None:
    nested = aux.get("factor_predictions")
    if isinstance(nested, Mapping) and isinstance(nested.get(view), Mapping):
        return nested[view]
    return None


def _mean_target(value: Any, reference: torch.Tensor) -> torch.Tensor | None:
    tensor = _as_tensor(value, reference)
    if tensor is None:
        return None
    return flatten_scalar_target(tensor, reference)


def _target_loss(pred: torch.Tensor, target: torch.Tensor, mode: str, reduction: str = "mean") -> torch.Tensor:
    if pred.shape[0] != target.shape[0]:
        return pred.new_zeros(())
    if pred.shape[1] != target.shape[1]:
        if target.shape[1] == 1:
            target = target.expand(pred.shape[0], pred.shape[1])
        elif pred.shape[1] == 1:
            pred = pred.expand(target.shape[0], target.shape[1])
        else:
            return pred.new_zeros(())
    if mode == "bce":
        with torch.autocast(pred.device.type, enabled=False):
            return F.binary_cross_entropy(
                pred.float().clamp(1e-4, 1.0 - 1e-4), target.float().clamp(0, 1), reduction=reduction,
            )
    if mode != "l1":
        raise ValueError(f"Unsupported reliability_loss_mode: {mode!r}.")
    return F.l1_loss(pred, target, reduction=reduction)


def _local_reliability_loss(
    aux: Mapping[str, Any], pair_meta: Mapping[str, Any],
    factor_names: tuple[str, ...], zero: torch.Tensor, mode: str,
) -> torch.Tensor:
    dark, bright = pair_meta["dark"], pair_meta["bright"]
    observed = pair_meta["pair"]["observable_mask"]
    valid_dark, valid_bright = dark["detail_valid_mask"], bright["detail_valid_mask"]
    tie = valid_dark / (valid_dark + valid_bright).clamp_min(1)
    if "reliability" in aux:
        scales = [scale["factors"] for scale in aux["reliability"].values()]
    else:
        scales = [aux.get("factor_reliability", {})]

    losses = []
    for factor in factor_names:
        q_dark, q_bright = dark["source_quality"][factor], bright["source_quality"][factor]
        total = q_dark + q_bright
        prefer_dark = torch.where(total > 0, q_dark / total.clamp_min(1e-8), tie)
        uncertainty = 1 - torch.maximum(q_dark, q_bright)
        targets = torch.cat((observed * prefer_dark, observed, uncertainty), dim=1)
        for heads in scales:
            if factor not in heads:
                continue
            head = heads[factor]
            size = head["a_dark"].shape[-2:]
            # Pool preference only over visible pixels in each coarse feature cell.
            numerator, weight, u_target = F.adaptive_avg_pool2d(targets, size).chunk(3, dim=1)
            error = _target_loss(head["a_dark"].float(), numerator / weight.clamp_min(1e-8), mode, reduction="none")
            losses.append(masked_mean(error, weight))
            u_map = head.get("uncertainty")
            if u_map is not None:
                losses.append(_target_loss(u_map.float(), u_target, mode))
    return torch.stack(losses).mean() if losses else zero


def factor_reliability_supervision_loss(
    aux: Mapping[str, Any],
    pair_meta: Mapping[str, Any],
    factor_names: tuple[str, ...],
    zero: torch.Tensor,
    reliability_loss_mode: str = "l1",
    uncertainty_target_mode: str = "max",
) -> torch.Tensor:
    if "observable_mask" in pair_meta.get("pair", {}):
        return _local_reliability_loss(aux, pair_meta, factor_names, zero, reliability_loss_mode)
    ranking_targets = _get_nested(pair_meta, ("pair", "ranking_targets"))
    if not isinstance(ranking_targets, Mapping):
        return zero

    losses: list[torch.Tensor] = []
    for factor in factor_names:
        rel = _get_factor_reliability(aux, factor)
        targets = ranking_targets.get(factor)
        if rel is None or not isinstance(targets, Mapping):
            continue
        a_dark, a_bright, u_map = rel
        pred_dark = spatial_mean_map(a_dark).flatten(1)
        pred_bright = spatial_mean_map(a_bright).flatten(1)
        target_dark = _mean_target(targets.get("prefer_dark"), pred_dark)
        target_bright = _mean_target(targets.get("prefer_bright"), pred_bright)
        if target_dark is not None:
            losses.append(_target_loss(pred_dark, target_dark, reliability_loss_mode))
        if target_bright is not None:
            losses.append(_target_loss(pred_bright, target_bright, reliability_loss_mode))
        if torch.is_tensor(u_map):
            u_dark = _mean_target(targets.get("uncertainty_target_dark"), u_map)
            u_bright = _mean_target(targets.get("uncertainty_target_bright"), u_map)
            if u_dark is not None and u_bright is not None:
                if uncertainty_target_mode == "max":
                    u_target = torch.maximum(u_dark, u_bright)
                elif uncertainty_target_mode == "mean":
                    u_target = 0.5 * (u_dark + u_bright)
                else:
                    raise ValueError(f"Unsupported factor_uncertainty_target_mode: {uncertainty_target_mode!r}.")
                losses.append(_target_loss(spatial_mean_map(u_map).flatten(1), u_target, reliability_loss_mode))
    if not losses:
        return zero
    return finite_loss(torch.stack(losses).mean())


def _view_factor_meta(pair_meta: Mapping[str, Any], view: str, factor: str) -> Mapping[str, Any] | None:
    value = _get_nested(pair_meta, (view, "factors", factor))
    return value if isinstance(value, Mapping) else None


def _severity_scalar(pair_meta: Mapping[str, Any], factor: str, reference: torch.Tensor) -> torch.Tensor | None:
    values: list[torch.Tensor] = []
    for view in ("dark", "bright"):
        factor_meta = _view_factor_meta(pair_meta, view, factor)
        if factor_meta is None:
            continue
        severity = _as_tensor(factor_meta.get("severity"), reference)
        if severity is not None:
            values.append(flatten_scalar_target(severity, reference).mean())
            continue
        if factor == "noise":
            value = _as_tensor(factor_meta.get("noise_sigma"), reference)
            if value is not None:
                values.append(flatten_scalar_target(value, reference).mean())
        elif factor == "color":
            value = _as_tensor(factor_meta.get("tint_strength"), reference)
            if value is not None:
                values.append(flatten_scalar_target(value, reference).mean())
        elif factor == "clipping":
            under = _as_tensor(factor_meta.get("under_clip_ratio"), reference)
            over = _as_tensor(factor_meta.get("over_clip_ratio"), reference)
            if under is not None and over is not None:
                values.append((flatten_scalar_target(under, reference) + flatten_scalar_target(over, reference)).mean())
        elif factor == "artifact":
            value = _as_tensor(factor_meta.get("artifact_strength"), reference)
            if value is not None:
                values.append(flatten_scalar_target(value, reference).mean())
        elif factor == "illumination":
            ev = _as_tensor(factor_meta.get("exposure_ev"), reference)
            if ev is not None:
                values.append(flatten_scalar_target(ev.abs() / 4.0, reference).mean())
    if not values:
        return None
    return torch.stack(values).mean()


def _factor_confidence_uncertainty(
    aux: Mapping[str, Any],
    factor: str,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    rel = _get_factor_reliability(aux, factor)
    if rel is None:
        return None
    a_dark, a_bright, u_map = rel
    confidence = torch.maximum(a_dark, a_bright).mean()
    uncertainty = u_map.mean() if torch.is_tensor(u_map) else confidence.new_zeros(())
    return confidence, uncertainty


def factor_cross_cf_ranking_loss(
    aux_left: Mapping[str, Any],
    aux_right: Mapping[str, Any],
    meta_left: Mapping[str, Any] | None,
    meta_right: Mapping[str, Any] | None,
    factor_names: tuple[str, ...],
    zero: torch.Tensor,
    margin: float = 0.02,
) -> torch.Tensor:
    if meta_left is None or meta_right is None:
        return zero
    margin_t = zero.new_tensor(float(margin))
    eps = zero.new_tensor(1.0e-5)
    losses: list[torch.Tensor] = []
    for factor in factor_names:
        rel_1 = _factor_confidence_uncertainty(aux_left, factor)
        rel_2 = _factor_confidence_uncertainty(aux_right, factor)
        if rel_1 is None or rel_2 is None:
            continue
        sev_1 = _severity_scalar(meta_left, factor, rel_1[0])
        sev_2 = _severity_scalar(meta_right, factor, rel_1[0])
        if sev_1 is None or sev_2 is None:
            continue
        if bool((sev_2 > sev_1 + eps).detach().item()):
            mild_conf, mild_u = rel_1
            strong_conf, strong_u = rel_2
        elif bool((sev_1 > sev_2 + eps).detach().item()):
            mild_conf, mild_u = rel_2
            strong_conf, strong_u = rel_1
        else:
            continue
        losses.append(F.relu(margin_t + strong_conf - mild_conf))
        losses.append(F.relu(margin_t + mild_u - strong_u))
    if not losses:
        return zero
    return finite_loss(torch.stack(losses).mean())


def _iter_feature_maps(value: Any) -> list[tuple[str, torch.Tensor]]:
    if isinstance(value, Mapping):
        return [(str(scale), feature) for scale, feature in value.items() if torch.is_tensor(feature) and feature.ndim == 4]
    if torch.is_tensor(value) and value.ndim == 4:
        return [("default", value)]
    return []


def content_invariance_loss(
    aux_left: Mapping[str, Any],
    aux_right: Mapping[str, Any],
    zero: torch.Tensor,
    keys: tuple[str, ...] = ("content_fused",),
    distance: str = "cosine",
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for key in keys:
        value_1 = aux_left.get(key)
        value_2 = aux_right.get(key)
        if not isinstance(value_1, Mapping) and not torch.is_tensor(value_1):
            continue
        maps_1 = dict(_iter_feature_maps(value_1))
        maps_2 = dict(_iter_feature_maps(value_2))
        for scale in sorted(set(maps_1) & set(maps_2)):
            f1 = F.adaptive_avg_pool2d(maps_1[scale], 1).flatten(1)
            f2 = F.adaptive_avg_pool2d(maps_2[scale], 1).flatten(1)
            if f1.shape != f2.shape:
                continue
            f1 = F.normalize(f1, dim=1, eps=1e-6)
            f2 = F.normalize(f2, dim=1, eps=1e-6)
            if distance == "cosine":
                losses.append((1.0 - (f1 * f2).sum(dim=1)).mean())
            elif distance == "l1":
                losses.append(F.l1_loss(f1, f2))
            else:
                raise ValueError(f"Unsupported content_invariance_distance: {distance!r}.")
    if not losses:
        return zero
    return finite_loss(torch.stack(losses).mean())


def spatial_content_invariance_loss(
    aux_left: Mapping[str, Any],
    aux_right: Mapping[str, Any],
    distance: str = "cosine",
    valid_left: Mapping[str, torch.Tensor] | None = None,
    valid_right: Mapping[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compare pre-fusion content across interventions, weighting by joint validity when masks are provided.

    Compare under with under and over with over, never the two exposure slots
    within one pair. The generator must preserve the scene's spatial geometry.
    Scales and exposure slots receive equal weight, independent of resolution.
    """
    if distance not in {"cosine", "l1"}:
        raise ValueError(f"Unsupported content_invariance_distance: {distance!r}.")
    view_losses: list[torch.Tensor] = []
    for key in ("content_dark", "content_bright"):
        maps_left = dict(_iter_feature_maps(aux_left.get(key)))
        maps_right = dict(_iter_feature_maps(aux_right.get(key)))
        if not maps_left or not maps_right or maps_left.keys() != maps_right.keys():
            raise ValueError(
                f"Spatial content invariance requires matching nonempty NCHW scales "
                f"for {key!r}: left={list(maps_left)}, right={list(maps_right)}. "
                "Call the model with return_features=True."
            )
        scale_losses: list[torch.Tensor] = []
        for scale in sorted(maps_left):
            left, right = maps_left[scale], maps_right[scale]
            if left.shape != right.shape or left.numel() == 0:
                raise ValueError(
                    f"Spatial content invariance needs aligned features at {key}.{scale}: "
                    f"left={tuple(left.shape)}, right={tuple(right.shape)}. "
                    "Independent crops, resizes, or spatial permutations are not supported."
                )
            # FP32 channel normalization avoids half-precision epsilon underflow.
            left = F.normalize(left.float(), dim=1, eps=1e-6)
            right = F.normalize(right.float(), dim=1, eps=1e-6)
            if distance == "cosine":
                pixel_loss = (1.0 - (left * right).sum(dim=1, keepdim=True)).clamp_min(0.0)
            else:
                pixel_loss = (left - right).abs().mean(dim=1, keepdim=True)
            slot = key.removeprefix("content_")
            if valid_left is not None and valid_right is not None:
                masks = []
                for source in (valid_left, valid_right):
                    mask = source[slot]
                    if mask.ndim != 4 or mask.shape[:2] != (left.shape[0], 1) or not torch.isfinite(mask).all():
                        raise ValueError(f"Invalid content-valid mask for {slot}: {tuple(mask.shape)}")
                    masks.append(F.adaptive_avg_pool2d(mask.detach().to(left).clamp(0, 1), left.shape[-2:]))
                weight = masks[0] * masks[1]
                value = (pixel_loss * weight).sum() / weight.sum().clamp_min(1.0)
            else:
                value = pixel_loss.mean()
            scale_losses.append(value)
        view_losses.append(torch.stack(scale_losses).mean())
    return torch.stack(view_losses).mean()


def _add_prediction_l1(
    losses: list[torch.Tensor],
    pred_mapping: Mapping[str, torch.Tensor],
    pred_key: str,
    target: torch.Tensor | None,
) -> None:
    pred = pred_mapping.get(pred_key)
    if not torch.is_tensor(pred) or target is None:
        return
    target = target.to(device=pred.device, dtype=pred.dtype)
    if pred.shape[0] != target.shape[0]:
        return
    if pred.shape[1] != target.shape[1]:
        if target.shape[1] == 1:
            target = target.expand(pred.shape[0], pred.shape[1])
        else:
            return
    losses.append(F.l1_loss(pred, target))


def _normalized_prediction_targets(
    factor: str,
    factor_meta: Mapping[str, Any],
    reference: torch.Tensor,
) -> dict[str, torch.Tensor]:
    targets: dict[str, torch.Tensor] = {}
    bounds = factor_meta.get("normalization", {})
    def bound(key: str, default: float) -> float:
        value = float(bounds.get(key, default))
        if not torch.isfinite(torch.tensor(value)) or (key != "gamma_min" and value <= 0):
            raise ValueError(f"Invalid normalization bound {factor}.{key}: {value}")
        return value
    if factor == "illumination":
        exposure_ev = _mean_target(factor_meta.get("exposure_ev"), reference)
        gamma = _mean_target(factor_meta.get("gamma"), reference)
        severity = _mean_target(factor_meta.get("severity"), reference)
        if exposure_ev is not None:
            targets["exposure_ev_norm"] = (exposure_ev / bound("ev_scale", 4.0)).clamp(-1.0, 1.0)
        if gamma is not None:
            targets["gamma_norm"] = ((gamma - bound("gamma_min", 0.4)) / bound("gamma_span", 2.0)).clamp(0.0, 1.0)
        if severity is not None:
            targets["severity"] = severity.clamp(0.0, 1.0)
    elif factor == "noise":
        for meta_key, pred_key, denom in (
            ("read_sigma", "read_sigma_norm", bound("read_scale", 0.12)),
            ("shot_sigma", "shot_sigma_norm", bound("shot_scale", 0.12)),
            ("noise_sigma", "noise_sigma_norm", bound("sigma_scale", 0.15)),
        ):
            value = _mean_target(factor_meta.get(meta_key), reference)
            if value is not None:
                targets[pred_key] = (value / denom).clamp(0.0, 1.0)
        severity = _mean_target(factor_meta.get("severity"), reference)
        if severity is not None:
            targets["severity"] = severity.clamp(0.0, 1.0)
    elif factor == "color":
        wb_gain = _mean_target(factor_meta.get("wb_gain"), reference)
        rgb_bias = _mean_target(factor_meta.get("rgb_bias"), reference)
        tint = _mean_target(factor_meta.get("tint_strength"), reference)
        severity = _mean_target(factor_meta.get("severity"), reference)
        if wb_gain is not None:
            targets["wb_gain_delta_norm"] = ((wb_gain - 1.0) / bound("gain_scale", 0.40)).clamp(-1.0, 1.0)
        if rgb_bias is not None:
            targets["rgb_bias_norm"] = (rgb_bias / bound("bias_scale", 0.08)).clamp(-1.0, 1.0)
        if tint is not None:
            targets["tint_strength_norm"] = (tint / bound("tint_scale", 0.60)).clamp(0.0, 1.0)
        if severity is not None:
            targets["severity"] = severity.clamp(0.0, 1.0)
    elif factor == "clipping":
        for key in ("under_clip_ratio", "over_clip_ratio", "severity"):
            value = _mean_target(factor_meta.get(key), reference)
            if value is not None:
                targets[key] = value.clamp(0.0, 1.0)
    elif factor == "artifact":
        strength = _mean_target(factor_meta.get("artifact_strength"), reference)
        if strength is not None:
            targets["artifact_strength"] = strength.clamp(0.0, 1.0)
    else:
        severity = _mean_target(factor_meta.get("severity"), reference)
        if severity is not None:
            targets["severity"] = severity.clamp(0.0, 1.0)
    return targets


def factor_prediction_loss(
    aux: Mapping[str, Any],
    pair_meta: Mapping[str, Any],
    factor_names: tuple[str, ...],
    zero: torch.Tensor,
) -> torch.Tensor:
    """Average the available targets within each factor, then the view-factor losses."""
    losses: list[torch.Tensor] = []
    for view in ("dark", "bright"):
        predictions_by_factor = _prediction_dict_for_view(aux, view)
        if not isinstance(predictions_by_factor, Mapping):
            continue
        for factor in factor_names:
            pred = predictions_by_factor.get(factor)
            factor_meta = _view_factor_meta(pair_meta, view, factor)
            if not isinstance(pred, Mapping) or factor_meta is None:
                continue
            reference = next((value for value in pred.values() if torch.is_tensor(value)), None)
            if reference is None:
                continue
            targets = _normalized_prediction_targets(factor, factor_meta, reference)
            field_losses: list[torch.Tensor] = []
            for key, target in targets.items():
                _add_prediction_l1(field_losses, pred, key, target)
            if field_losses:
                losses.append(torch.stack(field_losses).mean())
    if not losses:
        return zero
    return finite_loss(torch.stack(losses).mean())
