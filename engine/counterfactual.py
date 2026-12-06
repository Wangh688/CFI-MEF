from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from losses.causal_losses import CausalMEFLoss, normalize_model_output
from losses.factor_causal_losses import finite_loss

SET_METRIC_KEYS = (
    "set_num_pairs",
    "set_num_comparisons",
    "set_loss_active",
    "set_anchor_index",
    "set_schema_version",
    "set_avg_severity",
    "set_max_severity",
    "set_extreme_ratio",
    "set_full_mixed_ratio",
)


def normalize_counterfactual_set(cf: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a schema-v3 counterfactual set."""
    if "pairs" not in cf or not isinstance(cf["pairs"], list):
        raise ValueError("Counterfactual set training requires schema-v3 data with a 'pairs' list.")
    out = dict(cf)
    schema_version = int(cf.get("schema_version", 0))
    if schema_version != 3:
        raise ValueError(f"Counterfactual set training requires schema_version=3, got {schema_version}.")
    out["schema_version"] = schema_version
    out.setdefault("factor_names", tuple(cf.get("factor_names", ())))
    out.setdefault("meta", cf.get("meta", {}))
    out.setdefault("comparisons", [{"left": 0, "right": 1, "comparison_type": "anchor_vs_comparison"}]
                   if len(cf["pairs"]) == 2 else [])
    return out


def build_pairwise_metadata(
    cf_set: Mapping[str, Any],
    left_index: int,
    right_index: int,
) -> dict[str, Any]:
    pairs = cf_set["pairs"]
    comparison = _find_comparison(cf_set, left_index, right_index)
    return {
        "schema_version": int(cf_set.get("schema_version", 3)),
        "factor_names": tuple(cf_set.get("factor_names", ())),
        "left_pair": pairs[left_index].get("meta"),
        "right_pair": pairs[right_index].get("meta"),
        "comparison": comparison,
        "set": cf_set.get("meta", {}).get("set", {}) if isinstance(cf_set.get("meta"), Mapping) else {},
    }


def select_comparisons(
    cf_set: Mapping[str, Any],
    mode: str = "anchor_vs_all",
    max_comparisons: int = 3,
) -> list[tuple[int, int]]:
    pairs = list(cf_set["pairs"])
    num_pairs = len(pairs)
    if num_pairs < 2:
        return []
    if num_pairs == 2:
        return [(0, 1)]

    mode = str(mode).lower()
    planned = cf_set.get("comparisons")
    if planned and all(comparison.get("comparison_type") == mode for comparison in planned):
        selected = [(comparison["left"], comparison["right"]) for comparison in planned]
        return selected[:max_comparisons] if max_comparisons > 0 else selected
    severity = [_severity_mean(pair) for pair in pairs]
    anchor_index = _anchor_index(cf_set)
    if mode == "all_pairs":
        comparisons = [(i, j) for i in range(num_pairs) for j in range(i + 1, num_pairs)]
    elif mode == "adjacent":
        ordered = sorted(range(num_pairs), key=lambda index: severity[index])
        comparisons = [(ordered[index], ordered[index + 1]) for index in range(len(ordered) - 1)]
    elif mode == "random_pairs":
        all_pairs = [(i, j) for i in range(num_pairs) for j in range(i + 1, num_pairs)]
        perm = torch.randperm(len(all_pairs)).tolist()
        comparisons = [all_pairs[index] for index in perm]
    else:
        comparisons = [(anchor_index, index) for index in range(num_pairs) if index != anchor_index]

    if max_comparisons > 0:
        comparisons = comparisons[:max_comparisons]
    return comparisons or [(0, 1)]


def forward_counterfactual_pairs(
    model: torch.nn.Module,
    cf_set: Mapping[str, Any],
    return_aux: bool,
) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    for pair in cf_set["pairs"]:
        if return_aux:
            try:
                outputs.append(normalize_model_output(model(pair["x_dark"], pair["x_bright"], return_features=True)))
                continue
            except TypeError as exc:
                if "unexpected keyword argument 'return_features'" not in str(exc):
                    raise
        outputs.append(normalize_model_output(model(pair["x_dark"], pair["x_bright"])))
    return outputs


def compute_counterfactual_set_loss(
    model: torch.nn.Module,
    cf: Mapping[str, Any],
    target: torch.Tensor,
    criterion: CausalMEFLoss,
    return_aux: bool,
    comparison_mode: str = "anchor_vs_all",
    max_comparisons: int = 3,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], list[dict[str, Any]], dict[str, Any]]:
    cf_set = normalize_counterfactual_set(cf)
    outputs = forward_counterfactual_pairs(model, cf_set, return_aux=return_aux)
    comparisons = select_comparisons(cf_set, mode=comparison_mode, max_comparisons=max_comparisons)
    zero = target.new_zeros(())
    if not comparisons:
        losses = {key: zero for key in criterion.loss_keys}
        losses.update(_set_metrics(cf_set, target, num_comparisons=0, active=0.0))
        return zero, losses, outputs, cf_set

    loss_values: list[torch.Tensor] = []
    loss_dicts: list[dict[str, torch.Tensor]] = []
    for left, right in comparisons:
        metadata = build_pairwise_metadata(cf_set, left, right)
        loss_ij, losses_ij = criterion(outputs[left], outputs[right], target, metadata=metadata)
        loss_values.append(loss_ij)
        loss_dicts.append(losses_ij)
    loss_total = loss_values[0] if len(loss_values) == 1 else torch.stack(loss_values).mean()
    merged = _mean_loss_dicts(loss_dicts, target)
    merged.update(_set_metrics(cf_set, target, num_comparisons=len(comparisons), active=1.0))
    return finite_loss(loss_total), merged, outputs, cf_set


def _mean_loss_dicts(loss_dicts: list[dict[str, torch.Tensor]], reference: torch.Tensor) -> dict[str, torch.Tensor]:
    keys: set[str] = set(CausalMEFLoss.loss_keys)
    for item in loss_dicts:
        keys.update(key for key, value in item.items() if torch.is_tensor(value))
    out: dict[str, torch.Tensor] = {}
    zero = reference.new_zeros(())
    for key in sorted(keys):
        values = [item.get(key, zero) for item in loss_dicts]
        values = [value if torch.is_tensor(value) else zero for value in values]
        mean = values[0] if len(values) == 1 else torch.stack(values).mean()
        out[key] = finite_loss(mean)
    return out


def _set_metrics(
    cf_set: Mapping[str, Any],
    reference: torch.Tensor,
    num_comparisons: int,
    active: float,
) -> dict[str, torch.Tensor]:
    pairs = list(cf_set.get("pairs", []))
    severity_values = [
        pair.get("severity_score")
        for pair in pairs
        if torch.is_tensor(pair.get("severity_score"))
    ]
    if severity_values:
        severity = torch.stack([value.to(device=reference.device, dtype=reference.dtype) for value in severity_values])
        avg_severity = severity.mean()
        max_severity = severity.max()
    else:
        avg_severity = max_severity = reference.new_zeros(())
    extreme_ratio = float(
        sum(pair.get("under_level") == "extreme" or pair.get("over_level") == "extreme" for pair in pairs)
    ) / float(max(len(pairs), 1))
    full_mixed_ratio = float(sum(pair.get("profile") == "full_mixed" for pair in pairs)) / float(max(len(pairs), 1))
    return {
        "set_num_pairs": reference.new_tensor(float(len(pairs))),
        "set_num_comparisons": reference.new_tensor(float(num_comparisons)),
        "set_loss_active": reference.new_tensor(float(active)),
        "set_anchor_index": reference.new_tensor(float(_anchor_index(cf_set) if pairs else 0)),
        "set_schema_version": reference.new_tensor(float(cf_set.get("schema_version", 3))),
        "set_avg_severity": avg_severity,
        "set_max_severity": max_severity,
        "set_extreme_ratio": reference.new_tensor(extreme_ratio),
        "set_full_mixed_ratio": reference.new_tensor(full_mixed_ratio),
    }


def _find_comparison(cf_set: Mapping[str, Any], left: int, right: int) -> Mapping[str, Any] | None:
    comparisons = cf_set.get("comparisons")
    if isinstance(comparisons, list):
        for comp in comparisons:
            if isinstance(comp, Mapping) and int(comp.get("left", -1)) == left and int(comp.get("right", -1)) == right:
                return comp
    return None


def _anchor_index(cf_set: Mapping[str, Any]) -> int:
    pairs = list(cf_set.get("pairs", []))
    for index, pair in enumerate(pairs):
        if pair.get("set_role") == "anchor":
            return index
    if not pairs:
        return 0
    return int(min(range(len(pairs)), key=lambda index: _severity_mean(pairs[index])))


def _severity_mean(pair: Mapping[str, Any]) -> float:
    severity = pair.get("severity_score")
    if torch.is_tensor(severity):
        return float(severity.detach().float().mean().cpu())
    return 0.0
