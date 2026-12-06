from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


MAX_SUMMARY_PAIRS = 8


def detach_metadata_to_cpu(meta: Any) -> Any:
    """Convert metadata tensors into compact JSON-safe Python values."""
    if torch.is_tensor(meta):
        value = meta.detach().float().cpu()
        if value.ndim == 4 and value.shape[1:] == (1, 1, 1):
            return [float(item) for item in value.flatten()]
        if value.ndim == 4 and value.shape[1:] == (3, 1, 1):
            return [[float(channel) for channel in sample] for sample in value[:, :, 0, 0]]
        if value.ndim == 4 and value.shape[2:] != (1, 1):
            return {
                "shape": list(value.shape),
                "mean": float(value.mean()),
                "min": float(value.min()),
                "max": float(value.max()),
            }
        if value.numel() <= 32:
            return value.reshape(-1).tolist()
        return {
            "shape": list(value.shape),
            "mean": float(value.mean()),
            "min": float(value.min()),
            "max": float(value.max()),
        }
    if isinstance(meta, Mapping):
        return {str(key): detach_metadata_to_cpu(value) for key, value in meta.items()}
    if isinstance(meta, tuple):
        return [detach_metadata_to_cpu(value) for value in meta]
    if isinstance(meta, list):
        return [detach_metadata_to_cpu(value) for value in meta]
    if isinstance(meta, (str, int, float, bool)) or meta is None:
        return meta
    return str(meta)


def summarize_counterfactual_metadata(meta: Mapping[str, Any]) -> dict[str, float]:
    """Return compact numeric metadata for logs/CSV."""
    return summarize_counterfactual_metadata_numeric(meta)


def summarize_counterfactual_metadata_numeric(meta: Mapping[str, Any]) -> dict[str, float]:
    """Return a pure numeric flat summary for schema-v3 metadata."""
    if "meta" in meta and isinstance(meta["meta"], Mapping):
        meta = meta["meta"]

    schema_version = int(meta.get("schema_version", 0))
    if schema_version != 3 or "pairs" not in meta:
        raise ValueError("Counterfactual metadata must use canonical schema_version=3.")

    summary: dict[str, float] = {}
    set_meta = meta.get("set", {})
    pairs = meta.get("pairs", [])
    comparisons = meta.get("comparisons", [])
    summary["cfset_num_pairs"] = float(len(pairs) if isinstance(pairs, list) else _scalar(set_meta.get("num_pairs"), 0.0))
    summary["cfset_comparisons"] = float(len(comparisons) if isinstance(comparisons, list) else 0.0)
    phase = str(set_meta.get("curriculum_phase", "none")) if isinstance(set_meta, Mapping) else "none"
    summary["cfset_curriculum_phase_id"] = float({"none": 0, "debug": 0, "eval": 0, "warmup": 1, "main": 2, "late": 3}.get(phase, 0))
    summary["cfset_avg_severity"] = _scalar(set_meta.get("avg_severity"), 0.0) if isinstance(set_meta, Mapping) else 0.0
    summary["cfset_max_severity"] = _scalar(set_meta.get("max_severity"), 0.0) if isinstance(set_meta, Mapping) else 0.0
    summary["cfset_extreme_ratio"] = _scalar(set_meta.get("extreme_ratio"), 0.0) if isinstance(set_meta, Mapping) else 0.0
    summary["cfset_full_mixed_ratio"] = _scalar(set_meta.get("full_mixed_ratio"), 0.0) if isinstance(set_meta, Mapping) else 0.0
    if isinstance(pairs, list):
        for index, pair in enumerate(pairs[:MAX_SUMMARY_PAIRS]):
            if not isinstance(pair, Mapping):
                continue
            prefix = f"pair{index}"
            summary[f"{prefix}_severity"] = _scalar(pair.get("severity_score"), _scalar(pair.get("severity_score_mean"), 0.0))
            summary[f"{prefix}_is_extreme"] = float(
                pair.get("under_level") == "extreme" or pair.get("over_level") == "extreme"
            )
            summary[f"{prefix}_is_full_mixed"] = float(pair.get("profile") == "full_mixed")
            safety = pair.get("safety", {})
            summary[f"{prefix}_safety_fallback"] = float(safety.get("fallback_to_mild", False))
            summary[f"{prefix}_safety_unresolved"] = float(safety.get("unresolved", False))
            summary[f"{prefix}_controlled"] = float(bool(pair.get("controlled_intervention")))
            summary[f"{prefix}_joint_invalid_ratio"] = _scalar(pair.get("pair", {}).get("joint_invalid_ratio"), 0.0)
            summary[f"{prefix}_introduced_joint_invalid_ratio"] = _scalar(pair.get("pair", {}).get("introduced_joint_invalid_ratio"), 0.0)
    return summary


def numeric_summary_fields() -> tuple[str, ...]:
    """Return every column the metadata summarizer may emit in a training log."""
    empty_pairs = [{} for _ in range(MAX_SUMMARY_PAIRS)]
    return tuple(summarize_counterfactual_metadata_numeric({"schema_version": 3, "pairs": empty_pairs}))


def validate_counterfactual_metadata(cf: Mapping[str, Any], strict: bool = True) -> None:
    """Validate a canonical schema-v3 counterfactual set."""
    for key in ("pairs", "comparisons", "meta", "factor_names", "schema_version"):
        if key not in cf:
            raise KeyError(f"Counterfactual batch is missing metadata key {key!r}.")
    schema_version = int(cf["schema_version"])
    if schema_version != 3:
        raise ValueError(f"Expected schema_version=3, got {cf['schema_version']!r}.")
    _validate_schema3(cf, strict=strict)


def _scalar(value: Any, default: float = 0.0) -> float:
    if torch.is_tensor(value):
        return float(value.detach().float().mean().cpu())
    if isinstance(value, (int, float)):
        return float(value)
    return float(default)


def _validate_schema3(cf: Mapping[str, Any], strict: bool = True) -> None:
    pairs = cf.get("pairs")
    if not isinstance(pairs, list) or len(pairs) < 2:
        raise ValueError("schema_version=3 requires a pairs list with at least two entries.")
    comparisons = cf.get("comparisons")
    if not isinstance(comparisons, list) or len(comparisons) < 1:
        raise ValueError("schema_version=3 requires at least one comparison.")

    reference = pairs[0].get("x_dark") if isinstance(pairs[0], Mapping) else None
    if not torch.is_tensor(reference):
        raise TypeError("pairs[0].x_dark must be a tensor.")
    batch, _, height, width = reference.shape
    device = reference.device
    factors = tuple(str(factor) for factor in cf.get("factor_names", ()))
    if not factors:
        raise ValueError("schema_version=3 requires factor_names.")

    for index, pair in enumerate(pairs):
        if not isinstance(pair, Mapping):
            raise TypeError(f"pairs[{index}] must be a mapping.")
        for key in ("pair_id", "x_dark", "x_bright", "meta", "pair_type", "under_level", "over_level", "profile", "severity_score"):
            if key not in pair:
                raise KeyError(f"pairs[{index}] missing {key!r}.")
        for image_key in ("x_dark", "x_bright"):
            image = pair[image_key]
            if not torch.is_tensor(image):
                raise TypeError(f"pairs[{index}].{image_key} must be a tensor.")
            if image.ndim != 4 or image.shape[1] != 3:
                raise ValueError(f"pairs[{index}].{image_key} must have shape [B,3,H,W].")
            if not torch.isfinite(image).all():
                raise ValueError(f"pairs[{index}].{image_key} contains non-finite values.")
            if float(image.min()) < -1e-6 or float(image.max()) > 1.0 + 1e-6:
                raise ValueError(f"pairs[{index}].{image_key} must be in [0,1].")
        severity = pair["severity_score"]
        if not torch.is_tensor(severity) or severity.shape[:1] != (batch,):
            raise ValueError(f"pairs[{index}].severity_score shape mismatch.")
        meta = pair["meta"]
        if not isinstance(meta, Mapping):
            raise TypeError(f"pairs[{index}].meta must be a mapping.")
        pair_block = meta.get("pair")
        if not isinstance(pair_block, Mapping) or not isinstance(pair_block.get("ranking_targets"), Mapping):
            raise KeyError(f"pairs[{index}].meta.pair.ranking_targets missing.")
        for view_name in ("dark", "bright"):
            view_meta = meta.get(view_name)
            if not isinstance(view_meta, Mapping):
                raise KeyError(f"pairs[{index}].meta.{view_name} missing.")
            view_factors = view_meta.get("factors")
            if not isinstance(view_factors, Mapping):
                raise KeyError(f"pairs[{index}].meta.{view_name}.factors missing.")
            for factor in factors:
                if factor not in view_factors:
                    raise KeyError(f"pairs[{index}].meta.{view_name}.factors missing {factor!r}.")
                factor_meta = view_factors[factor]
                if not isinstance(factor_meta, Mapping):
                    raise TypeError(f"factor metadata for {factor!r} must be a mapping.")
                for value in factor_meta.values():
                    if torch.is_tensor(value) and not torch.isfinite(value.float()).all():
                        raise ValueError(f"pairs[{index}].meta.{view_name}.{factor} contains non-finite tensor.")
            clipping = view_factors.get("clipping", {})
            if isinstance(clipping, Mapping):
                for mask_name in ("under_clip_mask", "over_clip_mask"):
                    mask = clipping.get(mask_name)
                    if torch.is_tensor(mask) and tuple(mask.shape) != (batch, 1, height, width):
                        raise ValueError(f"pairs[{index}].{view_name}.{mask_name} shape mismatch.")
        ranking = pair_block["ranking_targets"]
        for factor in factors:
            if factor not in ranking:
                raise KeyError(f"pairs[{index}].ranking_targets missing {factor!r}.")
            for field in ("prefer_dark", "prefer_bright", "uncertainty_target_dark", "uncertainty_target_bright"):
                value = ranking[factor].get(field)
                if not torch.is_tensor(value):
                    raise TypeError(f"pairs[{index}].ranking_targets.{factor}.{field} must be tensor.")
                if value.device != device:
                    raise ValueError(f"pairs[{index}].ranking_targets.{factor}.{field} is on {value.device}, expected {device}.")
                if tuple(value.shape) != (batch, 1, 1, 1):
                    raise ValueError(f"pairs[{index}].ranking_targets.{factor}.{field} shape mismatch.")
                if float(value.min()) < -1e-6 or float(value.max()) > 1.0 + 1e-6:
                    raise ValueError(f"pairs[{index}].ranking_targets.{factor}.{field} must be in [0,1].")

    for comp in comparisons:
        if not isinstance(comp, Mapping):
            raise TypeError("comparison entries must be mappings.")
        left = int(comp.get("left", -1))
        right = int(comp.get("right", -1))
        if not (0 <= left < len(pairs)) or not (0 <= right < len(pairs)) or left == right:
            raise ValueError(f"Invalid comparison indices left={left}, right={right}.")
