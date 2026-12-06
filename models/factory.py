"""Construct the fusion network from the model configuration."""

from collections.abc import Mapping, Sequence
from inspect import signature
from typing import Any, Literal

from models.fusion import Fusion
from utils.checkpoint_compat import legacy_rgb_ranges

Profile = Literal["pretrain", "finetune", "inference", "export", "native"]

_PRETRAIN_DEFAULTS = {
    "rgb_correction_range": 0.20,
    "illumination_init": 0.85,
    "illumination_floor": 0.20,
    "input_base_blend_init": 0.50,
}
_INT_OPTIONS = ("in_channels", "out_channels", "base_channels", "retinex_downscale", "exposure_gate_channels")
_OPTIONAL_INT_OPTIONS = (
    "conditional_refinement_channels",
    "refinement_channels",
    "retinex_hidden_channels",
    "factor_prediction_hidden",
    "natural_color_hidden_channels",
)
_FLOAT_OPTIONS = (
    "log_gain_range",
    "y_bias_range",
    "rgb_gain_range",
    "rgb_correction_range",
    "illumination_init",
    "illumination_floor",
    "input_base_blend_init",
    "max_input_base_blend",
    "natural_color_gain_range",
    "natural_color_residual_range",
    "natural_color_saturation_range",
    "natural_color_gate_init",
)
_BOOL_OPTIONS = (
    "use_uncertainty_context", "use_input_base_blend", "use_natural_color_head", "use_exposure_refinement",
    "use_scene_exposure",
)
_NATIVE_OPTIONS = frozenset(signature(Fusion).parameters)


def build_fusion(
    model_config: Mapping[str, Any],
    *,
    profile: Profile = "inference",
    require_factor_prediction: bool = False,
) -> Fusion:
    """Build one CPU model. The caller controls device placement and checkpoint loading."""
    if profile not in ("pretrain", "finetune", "inference", "export", "native"):
        raise ValueError(f"Unknown Fusion configuration profile: {profile!r}")

    options = _model_options(model_config, profile, require_factor_prediction)
    return Fusion(**options)


def _model_options(
    model_config: Mapping[str, Any], profile: Profile, require_factor_prediction: bool
) -> dict[str, Any]:
    if "rgb_correction_range" not in model_config and (
        "rgb_bias_range" in model_config or "rgb_residual_range" in model_config
    ):
        bias, residual = legacy_rgb_ranges(model_config, pretrain=profile == "pretrain")
        model_config = {**model_config, "rgb_correction_range": bias + residual}
    if profile == "native":
        return {key: value for key, value in model_config.items() if key in _NATIVE_OPTIONS}
    options: dict[str, Any] = dict(_PRETRAIN_DEFAULTS) if profile == "pretrain" else {}
    for key in _INT_OPTIONS:
        if key in model_config:
            options[key] = int(model_config[key])
    for key in _OPTIONAL_INT_OPTIONS:
        if model_config.get(key) is not None:
            options[key] = int(model_config[key])
    for key in _FLOAT_OPTIONS:
        if key in model_config:
            options[key] = float(model_config[key])
    for key in _BOOL_OPTIONS:
        if key in model_config:
            options[key] = bool(model_config[key])
    if "channel_mults" in model_config:
        widths = model_config["channel_mults"]
        options["channel_mults"] = (
            tuple(widths) if profile == "inference" else tuple(int(v) for v in widths)
        )
    factors = model_config.get("degradation_factors")
    if profile == "export":
        if isinstance(factors, Sequence) and not isinstance(factors, (str, bytes)):
            options["degradation_factors"] = tuple(str(factor) for factor in factors)
    elif factors:
        options["degradation_factors"] = tuple(str(factor) for factor in factors)
    # GroupNorm's group count affects the output even when its learned parameters match.
    if profile == "export" and "groups" in model_config:
        options["groups"] = int(model_config["groups"])
    options["use_factor_prediction_head"] = require_factor_prediction or bool(
        model_config.get("use_factor_prediction_head", profile == "pretrain")
    )
    return options
