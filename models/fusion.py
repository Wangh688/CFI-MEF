from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.cfi_blocks import (
    CoarseResidual,
    ContentFactorDecomposition,
    ConvBlock,
    Encoder,
    FactorPredictionHead,
    FactorReliabilityHead,
    ReliabilityGuidedFusion,
    ResidualBlock,
    normalize_degradation_factors,
)
from models.conditional_refinement import ConditionalExposureRefinement
from models.exposure_refinement import ExposureRefinement
from models.scene_exposure import SceneExposureControl
from utils.checkpoint_compat import model_weights
from utils.image_tensors import exposure_statistics, rgb_chromaticity, rgb_to_luma


class CFIBackbone(nn.Module):
    """Causal factor intervention backbone used by CFI-MEF."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        channel_mults: tuple[int, ...] = (1, 2, 4),
        groups: int = 8,
        use_uncertainty_context: bool = True,
        degradation_factors: tuple[str, ...] | list[str] | None = None,
        use_factor_prediction_head: bool = True,
        factor_prediction_hidden: int | None = None,
        refinement_channels: int | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.use_uncertainty_context = bool(use_uncertainty_context)
        self.degradation_factors = normalize_degradation_factors(degradation_factors)
        self.encoder = Encoder(
            in_channels=in_channels,
            base_channels=base_channels,
            channel_mults=channel_mults,
            groups=groups,
            refinement_channels=refinement_channels,
        )
        self.decomposition = ContentFactorDecomposition(
            self.encoder.channels_by_scale,
            groups=groups,
            degradation_factors=self.degradation_factors,
        )
        self.reliability_head = FactorReliabilityHead(
            self.encoder.channels_by_scale,
            groups=groups,
            degradation_factors=self.degradation_factors,
        )
        self.fusion = ReliabilityGuidedFusion(
            self.encoder.channels_by_scale,
            groups=groups,
            degradation_factors=self.degradation_factors,
        )
        self.factor_prediction_head = (
            FactorPredictionHead(
                channels_by_scale=self.encoder.channels_by_scale,
                degradation_factors=self.degradation_factors,
                hidden_channels=factor_prediction_hidden,
            )
            if use_factor_prediction_head
            else None
        )

    def forward(
        self, x_dark: torch.Tensor, x_bright: torch.Tensor, *, return_features: bool = True,
        predict_factors: bool = True,
    ) -> dict[str, Any]:
        feat_dark = self.encoder(x_dark)
        feat_bright = self.encoder(x_bright)
        content_dark, content_bright, degradation_factors_dark, degradation_factors_bright = self.decomposition(
            feat_dark,
            feat_bright,
        )
        features = {}
        if return_features:
            features = {
                "features_dark": feat_dark,
                "features_bright": feat_bright,
                "content_dark": content_dark,
                "content_bright": content_bright,
                "degradation_factors_dark": degradation_factors_dark,
                "degradation_factors_bright": degradation_factors_bright,
            }
        del feat_dark, feat_bright
        if predict_factors and self.factor_prediction_head is not None:
            dark_factor_predictions = self.factor_prediction_head(degradation_factors_dark)
            bright_factor_predictions = self.factor_prediction_head(degradation_factors_bright)
        else:
            dark_factor_predictions = {}
            bright_factor_predictions = {}
        reliability = self.reliability_head(
            content_dark,
            content_bright,
            degradation_factors_dark,
            degradation_factors_bright,
            use_uncertainty=self.use_uncertainty_context,
        )
        fusion_out = self.fusion(
            content_dark,
            content_bright,
            degradation_factors_dark,
            degradation_factors_bright,
            reliability,
            return_features=return_features,
            use_uncertainty=self.use_uncertainty_context,
        )
        fused_features = fusion_out.pop("fused")
        return {
            **features,
            **fusion_out,
            "degradation_factors": self.degradation_factors,
            "reliability": reliability,
            "fused_features": fused_features,
            "factor_predictions": {
                "dark": dark_factor_predictions,
                "bright": bright_factor_predictions,
            },
        }


class Decoder(nn.Module):
    """Combine RGB reflectance and low-frequency illumination into a coarse fusion."""

    def __init__(
        self,
        channels_by_scale: dict[str, int],
        out_channels: int = 3,
        hidden_channels: int = 64,
        retinex_downscale: int = 4,
        log_gain_range: float = 1.00,
        y_bias_range: float = 0.15,
        rgb_gain_range: float = 0.60,
        rgb_correction_range: float = 0.25,
        illumination_init: float = 0.65,
        illumination_floor: float = 0.15,
        use_input_base_blend: bool = True,
        input_base_blend_init: float = 0.60,
        max_input_base_blend: float = 0.65,
        use_natural_color_head: bool = True,
        natural_color_hidden_channels: int | None = None,
        natural_color_gain_range: float = 0.80,
        natural_color_residual_range: float = 0.35,
        natural_color_saturation_range: float = 1.50,
        natural_color_gate_init: float = 0.75,
        groups: int = 8,
        eps: float = 1e-4,
        refinement_channels: int | None = None,
    ) -> None:
        super().__init__()
        if retinex_downscale < 1:
            raise ValueError(f"retinex_downscale must be >= 1, got {retinex_downscale}.")
        if not 0.0 < illumination_init < 1.0:
            raise ValueError(f"illumination_init must be in (0,1), got {illumination_init}.")
        if not 0.0 <= illumination_floor < 1.0:
            raise ValueError(f"illumination_floor must be in [0,1), got {illumination_floor}.")
        if not 0.0 <= input_base_blend_init <= 1.0:
            raise ValueError(
                f"input_base_blend_init must be in [0,1], got {input_base_blend_init}."
            )
        if not 0.0 < max_input_base_blend <= 1.0:
            raise ValueError(
                f"max_input_base_blend must be in (0,1], got {max_input_base_blend}."
            )
        if input_base_blend_init > max_input_base_blend:
            raise ValueError(
                "input_base_blend_init must be <= max_input_base_blend, got "
                f"{input_base_blend_init} > {max_input_base_blend}."
            )
        for name, value in (
            ("log_gain_range", log_gain_range),
            ("y_bias_range", y_bias_range),
            ("rgb_gain_range", rgb_gain_range),
            ("rgb_correction_range", rgb_correction_range),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}.")

        c1 = channels_by_scale["s1"]
        c2 = channels_by_scale["s2"]
        c3 = channels_by_scale["s3"]
        self.retinex_downscale = int(retinex_downscale)
        self.log_gain_range = float(log_gain_range)
        self.y_bias_range = float(y_bias_range)
        self.rgb_gain_range = float(rgb_gain_range)
        self.rgb_correction_range = float(rgb_correction_range)
        self.illumination_floor = float(illumination_floor)
        self.use_input_base_blend = bool(use_input_base_blend)
        self.max_input_base_blend = float(max_input_base_blend)
        self.eps = float(eps)
        self.use_natural_color_head = bool(use_natural_color_head)
        self.illumination_init_logit = float(
            torch.logit(torch.tensor(float(illumination_init))).item()
        )
        normalized_blend_init = float(input_base_blend_init) / self.max_input_base_blend
        normalized_blend_init = min(max(normalized_blend_init, 1e-4), 1.0 - 1e-4)
        self.input_base_blend_init_logit = float(
            torch.logit(torch.tensor(normalized_blend_init)).item()
        )

        self.up32 = ConvBlock(c3, c2, groups=groups)
        self.dec2 = ResidualBlock(c2 + c2, c2, groups=groups)
        self.up21 = ConvBlock(c2, c1, groups=groups)
        self.dec1 = ResidualBlock(c1 + c1, c1, groups=groups)
        self.raw_out = nn.Conv2d(c1, out_channels, kernel_size=3, padding=1)
        self.map_head = nn.Sequential(
            ConvBlock(c1, hidden_channels, groups=groups),
            ResidualBlock(hidden_channels, hidden_channels, groups=groups),
            ResidualBlock(hidden_channels, hidden_channels, groups=groups),
            nn.Conv2d(hidden_channels, 8, kernel_size=3, padding=1),
        )
        self.base_blend_head = nn.Conv2d(c1, 1, kernel_size=3, padding=1)
        self.natural_color_head: NaturalColorHead | None = None
        if self.use_natural_color_head:
            self.natural_color_head = NaturalColorHead(
                feature_channels=c1,
                hidden_channels=int(natural_color_hidden_channels or hidden_channels),
                color_gain_range=natural_color_gain_range,
                color_residual_range=natural_color_residual_range,
                saturation_range=natural_color_saturation_range,
                gate_init=natural_color_gate_init,
            )
        final = self.map_head[-1]
        if isinstance(final, nn.Conv2d):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
        nn.init.zeros_(self.base_blend_head.weight)
        nn.init.constant_(self.base_blend_head.bias, self.input_base_blend_init_logit)
        if refinement_channels is None:
            self.refine3 = nn.Identity()
            self.refine2 = nn.Identity()
        else:
            self.refine3 = CoarseResidual(c3, refinement_channels, depth=2, groups=groups)
            self.refine2 = ResidualBlock(c2, groups=groups)

    def forward(
        self,
        fused_features: dict[str, torch.Tensor],
        x_dark: torch.Tensor | None = None,
        x_bright: torch.Tensor | None = None,
        a_dark: torch.Tensor | None = None,
        a_bright: torch.Tensor | None = None,
        uncertainty: torch.Tensor | None = None,
        scene_gain: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        s1 = fused_features["s1"]
        s2 = fused_features["s2"]
        s3 = self.refine3(fused_features["s3"])

        x = F.interpolate(s3, size=s2.shape[-2:], mode="nearest")
        x = self.up32(x)
        x = self.refine2(self.dec2(torch.cat([x, s2], dim=1)))
        x = F.interpolate(x, size=s1.shape[-2:], mode="nearest")
        x = self.up21(x)
        decoder_feature = self.dec1(torch.cat([x, s1], dim=1))

        reflectance = torch.sigmoid(self.raw_out(decoder_feature))
        height, width = reflectance.shape[-2:]
        low_size = (
            max(1, height // self.retinex_downscale),
            max(1, width // self.retinex_downscale),
        )
        features_low = F.interpolate(decoder_feature, size=low_size, mode="bilinear", align_corners=False)
        maps_low = self.map_head(features_low)
        if scene_gain is not None:
            maps_low = torch.cat((maps_low[:, :2] * scene_gain, maps_low[:, 2:]), dim=1)
        maps = F.interpolate(maps_low, size=(height, width), mode="bilinear", align_corners=False)
        illumination_base = self._illumination_prior(
            reflectance=reflectance,
            x_dark=x_dark,
            x_bright=x_bright,
            a_dark=a_dark,
            a_bright=a_bright,
            uncertainty=uncertainty,
        )
        input_base = base_blend = None
        if self.use_input_base_blend:
            input_base = self._input_base(reflectance, x_dark, x_bright, a_dark, a_bright, uncertainty)
            if input_base is not None:
                logits = F.interpolate(self.base_blend_head(features_low), size=(height, width),
                                       mode="bilinear", align_corners=False)
                base_blend = self.max_input_base_blend * torch.sigmoid(logits)
        ret_out = self._compose_retinex(
            reflectance=reflectance,
            maps=maps,
            illumination_base=illumination_base,
            input_base=input_base,
            base_blend=base_blend,
            decoder_feature=decoder_feature,
            x_dark=x_dark,
            x_bright=x_bright,
            a_dark=a_dark,
            a_bright=a_bright,
            uncertainty=uncertainty,
        )
        ret_out["decoder_feature"] = decoder_feature
        return ret_out

    def _input_base(
        self,
        reflectance: torch.Tensor,
        x_dark: torch.Tensor | None,
        x_bright: torch.Tensor | None,
        a_dark: torch.Tensor | None,
        a_bright: torch.Tensor | None,
        uncertainty: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if x_dark is None or x_bright is None or a_dark is None or a_bright is None:
            return None

        x_dark = x_dark.clamp(0.0, 1.0)
        x_bright = x_bright.clamp(0.0, 1.0)
        if x_dark.shape[-2:] != reflectance.shape[-2:]:
            x_dark = F.interpolate(x_dark, size=reflectance.shape[-2:], mode="bilinear", align_corners=False)
            x_bright = F.interpolate(x_bright, size=reflectance.shape[-2:], mode="bilinear", align_corners=False)
        if a_dark.shape[-2:] != reflectance.shape[-2:]:
            a_dark = F.interpolate(a_dark, size=reflectance.shape[-2:], mode="bilinear", align_corners=False)
            a_bright = F.interpolate(a_bright, size=reflectance.shape[-2:], mode="bilinear", align_corners=False)

        weighted = (a_dark * x_dark + a_bright * x_bright).clamp(0.0, 1.0)
        averaged = (0.5 * (x_dark + x_bright)).clamp(0.0, 1.0)
        if uncertainty is not None:
            if uncertainty.shape[-2:] != reflectance.shape[-2:]:
                uncertainty = F.interpolate(
                    uncertainty,
                    size=reflectance.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            return ((1.0 - uncertainty) * weighted + uncertainty * averaged).clamp(0.0, 1.0)
        return weighted

    def _illumination_prior(
        self,
        reflectance: torch.Tensor,
        x_dark: torch.Tensor | None,
        x_bright: torch.Tensor | None,
        a_dark: torch.Tensor | None,
        a_bright: torch.Tensor | None,
        uncertainty: torch.Tensor | None,
    ) -> torch.Tensor:
        if x_dark is None or x_bright is None or a_dark is None or a_bright is None:
            init_value = torch.sigmoid(reflectance.new_tensor(self.illumination_init_logit))
            return reflectance.new_full(
                (reflectance.shape[0], 1, reflectance.shape[2], reflectance.shape[3]),
                float(init_value.item()),
            )

        dark_max = x_dark.clamp(0.0, 1.0).max(dim=1, keepdim=True).values
        bright_max = x_bright.clamp(0.0, 1.0).max(dim=1, keepdim=True).values
        if dark_max.shape[-2:] != reflectance.shape[-2:]:
            dark_max = F.interpolate(dark_max, size=reflectance.shape[-2:], mode="bilinear", align_corners=False)
            bright_max = F.interpolate(bright_max, size=reflectance.shape[-2:], mode="bilinear", align_corners=False)
        if a_dark.shape[-2:] != reflectance.shape[-2:]:
            a_dark = F.interpolate(a_dark, size=reflectance.shape[-2:], mode="bilinear", align_corners=False)
            a_bright = F.interpolate(a_bright, size=reflectance.shape[-2:], mode="bilinear", align_corners=False)

        weighted = (a_dark * dark_max + a_bright * bright_max).clamp(0.0, 1.0)
        averaged = (0.5 * (dark_max + bright_max)).clamp(0.0, 1.0)
        if uncertainty is not None:
            if uncertainty.shape[-2:] != reflectance.shape[-2:]:
                uncertainty = F.interpolate(
                    uncertainty,
                    size=reflectance.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            base = ((1.0 - uncertainty) * weighted + uncertainty * averaged).clamp(0.0, 1.0)
        else:
            base = averaged

        if self.retinex_downscale > 1:
            low_size = (
                max(1, base.shape[-2] // self.retinex_downscale),
                max(1, base.shape[-1] // self.retinex_downscale),
            )
            base = F.interpolate(base, size=low_size, mode="bilinear", align_corners=False)
            base = F.interpolate(base, size=reflectance.shape[-2:], mode="bilinear", align_corners=False)
        return base.clamp(self.illumination_floor, 1.0)

    def _compose_retinex(
        self,
        reflectance: torch.Tensor,
        maps: torch.Tensor,
        illumination_base: torch.Tensor,
        input_base: torch.Tensor | None,
        base_blend: torch.Tensor | None,
        decoder_feature: torch.Tensor,
        x_dark: torch.Tensor | None,
        x_bright: torch.Tensor | None,
        a_dark: torch.Tensor | None,
        a_bright: torch.Tensor | None,
        uncertainty: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        reflectance_luma = rgb_to_luma(reflectance)
        illumination_raw = maps[:, 0:1]
        luma_bias_raw = maps[:, 1:2]
        rgb_gain_raw = maps[:, 2:5]
        rgb_correction_raw = maps[:, 5:8]

        log_luma_gain = self.log_gain_range * torch.tanh(illumination_raw)
        illumination_gain = torch.exp(log_luma_gain)
        luma_bias = self.y_bias_range * torch.tanh(luma_bias_raw)
        illumination = (illumination_base * illumination_gain + luma_bias).clamp(self.illumination_floor, 1.0)

        rgb_gain = 1.0 + self.rgb_gain_range * torch.tanh(rgb_gain_raw)
        rgb_correction = self.rgb_correction_range * torch.tanh(rgb_correction_raw)
        retinex_rgb = (reflectance * illumination).clamp(0.0, 1.0)
        retinex_corrected = (retinex_rgb * rgb_gain + rgb_correction).clamp(0.0, 1.0)
        if self.natural_color_head is not None:
            color_out = self.natural_color_head(
                decoder_feature=decoder_feature,
                base_rgb=reflectance,
                retinex_rgb=retinex_corrected,
                x_dark=x_dark,
                x_bright=x_bright,
                a_dark=a_dark,
                a_bright=a_bright,
                uncertainty=uncertainty,
            )
            corrected_rgb = color_out["natural_color_rgb"]
        else:
            color_out = {
                "natural_color_rgb": retinex_corrected,
                "color_gain": torch.ones_like(retinex_corrected),
                "color_residual": torch.zeros_like(retinex_corrected),
                "saturation_scale": torch.ones_like(illumination),
                "color_gate": torch.zeros_like(illumination),
            }
            corrected_rgb = retinex_corrected
        if input_base is not None and base_blend is not None:
            y_pred = (base_blend * input_base + (1.0 - base_blend) * corrected_rgb).clamp(0.0, 1.0)
        else:
            input_base = corrected_rgb
            base_blend = torch.zeros_like(illumination)
            y_pred = corrected_rgb
        pred_luma = rgb_to_luma(y_pred)

        return {
            "y_raw": reflectance,
            "y_pred": y_pred,
            "base_rgb": input_base,
            "reflectance": reflectance,
            "illumination": illumination,
            "illumination_base": illumination_base,
            "retinex_rgb": retinex_rgb,
            "retinex_corrected": retinex_corrected,
            "natural_color_rgb": color_out["natural_color_rgb"],
            "color_gain": color_out["color_gain"],
            "color_residual": color_out["color_residual"],
            "saturation_scale": color_out["saturation_scale"],
            "color_gate": color_out["color_gate"],
            "input_base": input_base,
            "base_blend": base_blend,
            "luma_gain": illumination,
            "luma_bias": luma_bias,
            "rgb_gain": rgb_gain,
            "rgb_correction": rgb_correction,
            "luma_raw": reflectance_luma,
            "luma_corrected": pred_luma,
            "log_luma_gain": log_luma_gain,
        }


def saturation_map(x: torch.Tensor) -> torch.Tensor:
    return (x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values).clamp(0.0, 1.0)


class NaturalColorHead(nn.Module):
    """Predict bounded color corrections from decoder features, input RGB and reliability maps."""

    def __init__(
        self,
        feature_channels: int,
        hidden_channels: int = 64,
        color_gain_range: float = 0.80,
        color_residual_range: float = 0.35,
        saturation_range: float = 1.50,
        gate_init: float = 0.75,
    ) -> None:
        super().__init__()
        for name, value in (
            ("color_gain_range", color_gain_range),
            ("color_residual_range", color_residual_range),
            ("saturation_range", saturation_range),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}.")
        if not 0.0 < gate_init < 1.0:
            raise ValueError(f"gate_init must be in (0,1), got {gate_init}.")

        self.color_gain_range = float(color_gain_range)
        self.color_residual_range = float(color_residual_range)
        self.saturation_range = float(saturation_range)

        in_channels = feature_channels + 3 + 3 + 3 + 3 + 3 + 1 + 3
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, 8, kernel_size=3, padding=1),
        )
        final = self.body[-1]
        if isinstance(final, nn.Conv2d):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
            final.bias.data[7] = torch.logit(torch.tensor(float(gate_init))).item()

    @staticmethod
    def _map_or_zeros(value: torch.Tensor | None, ref: torch.Tensor, channels: int) -> torch.Tensor:
        if not torch.is_tensor(value):
            return ref.new_zeros((ref.shape[0], channels, ref.shape[2], ref.shape[3]))
        if value.shape[-2:] != ref.shape[-2:]:
            value = F.interpolate(value, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        if value.shape[1] == channels:
            return value
        if value.shape[1] == 1 and channels == 3:
            return value.repeat(1, 3, 1, 1)
        return ref.new_zeros((ref.shape[0], channels, ref.shape[2], ref.shape[3]))

    def forward(
        self,
        decoder_feature: torch.Tensor,
        base_rgb: torch.Tensor,
        retinex_rgb: torch.Tensor,
        x_dark: torch.Tensor | None,
        x_bright: torch.Tensor | None,
        a_dark: torch.Tensor | None,
        a_bright: torch.Tensor | None,
        uncertainty: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        x_dark_t = self._map_or_zeros(x_dark, base_rgb, 3)
        x_bright_t = self._map_or_zeros(x_bright, base_rgb, 3)
        a_dark_t = self._map_or_zeros(a_dark, base_rgb, 1)
        a_bright_t = self._map_or_zeros(a_bright, base_rgb, 1)
        uncertainty_t = self._map_or_zeros(uncertainty, base_rgb, 1)

        head_input = torch.cat(
            [
                decoder_feature,
                x_dark_t,
                x_bright_t,
                base_rgb,
                retinex_rgb,
                rgb_chromaticity(base_rgb),
                saturation_map(base_rgb),
                a_dark_t,
                a_bright_t,
                uncertainty_t,
            ],
            dim=1,
        )
        raw = self.body(head_input)
        color_gain = 1.0 + self.color_gain_range * torch.tanh(raw[:, 0:3])
        color_residual = self.color_residual_range * torch.tanh(raw[:, 3:6])
        saturation_scale = torch.exp(self.saturation_range * torch.tanh(raw[:, 6:7]))
        color_gate = torch.sigmoid(raw[:, 7:8])

        color_linear = (retinex_rgb * color_gain + color_residual).clamp(0.0, 1.0)
        color_luma = rgb_to_luma(color_linear)
        color_chroma = color_linear - color_luma
        color_saturated = (color_luma + saturation_scale * color_chroma).clamp(0.0, 1.0)
        natural_color_rgb = ((1.0 - color_gate) * retinex_rgb + color_gate * color_saturated).clamp(0.0, 1.0)
        return {
            "natural_color_rgb": natural_color_rgb,
            "color_gain": color_gain,
            "color_residual": color_residual,
            "saturation_scale": saturation_scale,
            "color_gate": color_gate,
        }


class Fusion(nn.Module):
    """CFI backbone with an integrated Retinex-aware decoder."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
        channel_mults: tuple[int, ...] = (1, 2, 4),
        groups: int = 8,
        use_uncertainty_context: bool = True,
        degradation_factors: tuple[str, ...] | list[str] | None = None,
        retinex_downscale: int = 4,
        retinex_hidden_channels: int | None = None,
        log_gain_range: float = 1.00,
        y_bias_range: float = 0.15,
        rgb_gain_range: float = 0.60,
        rgb_correction_range: float = 0.25,
        illumination_init: float = 0.65,
        illumination_floor: float = 0.15,
        use_input_base_blend: bool = True,
        input_base_blend_init: float = 0.60,
        max_input_base_blend: float = 0.65,
        use_factor_prediction_head: bool = True,
        factor_prediction_hidden: int | None = None,
        use_natural_color_head: bool = True,
        natural_color_hidden_channels: int | None = None,
        natural_color_gain_range: float = 0.80,
        natural_color_residual_range: float = 0.35,
        natural_color_saturation_range: float = 1.50,
        natural_color_gate_init: float = 0.75,
        refinement_channels: int | None = None,
        use_exposure_refinement: bool = False,
        exposure_gate_channels: int = 12,
        conditional_refinement_channels: int | None = None,
        use_scene_exposure: bool = False,
    ) -> None:
        super().__init__()
        self.scene_exposure = SceneExposureControl() if use_scene_exposure else None
        self.backbone = CFIBackbone(
            in_channels=in_channels,
            base_channels=base_channels,
            channel_mults=channel_mults,
            groups=groups,
            use_uncertainty_context=use_uncertainty_context,
            degradation_factors=degradation_factors,
            use_factor_prediction_head=use_factor_prediction_head,
            factor_prediction_hidden=factor_prediction_hidden,
            refinement_channels=refinement_channels,
        )
        decoder_kwargs = {
            "channels_by_scale": self.backbone.encoder.channels_by_scale,
            "out_channels": out_channels,
            "hidden_channels": int(retinex_hidden_channels or max(32, base_channels * 2)),
            "retinex_downscale": retinex_downscale,
            "log_gain_range": log_gain_range,
            "y_bias_range": y_bias_range,
            "rgb_gain_range": rgb_gain_range,
            "rgb_correction_range": rgb_correction_range,
            "groups": groups,
        }
        self.decoder = Decoder(
            **decoder_kwargs,
            refinement_channels=refinement_channels,
            illumination_init=illumination_init,
            illumination_floor=illumination_floor,
            use_input_base_blend=use_input_base_blend,
            input_base_blend_init=input_base_blend_init,
            max_input_base_blend=max_input_base_blend,
            use_natural_color_head=use_natural_color_head,
            natural_color_hidden_channels=natural_color_hidden_channels,
            natural_color_gain_range=natural_color_gain_range,
            natural_color_residual_range=natural_color_residual_range,
            natural_color_saturation_range=natural_color_saturation_range,
            natural_color_gate_init=natural_color_gate_init,
        )
        factors = self.backbone.degradation_factors
        self.exposure_refinement = None
        if conditional_refinement_channels is not None:
            self.exposure_refinement = ConditionalExposureRefinement(factors, conditional_refinement_channels)
        elif use_exposure_refinement:
            self.exposure_refinement = ExposureRefinement(factors, exposure_gate_channels)

    def forward(
        self,
        x_dark: torch.Tensor,
        x_bright: torch.Tensor,
        return_features: bool = False,
        *,
        scene_stats: torch.Tensor | None = None,
        predict_factors: bool = True,
    ) -> dict[str, Any]:
        self._validate_inputs(x_dark, x_bright)
        x_dark = x_dark.clamp(0.0, 1.0)
        x_bright = x_bright.clamp(0.0, 1.0)

        scene_gain = protection = None
        if self.scene_exposure is not None:
            if scene_stats is None:
                scene_stats = exposure_statistics(x_dark, x_bright)
            scene_gain, protection = self.scene_exposure(scene_stats)
        backbone_out = self.backbone(x_dark, x_bright, return_features=return_features, predict_factors=predict_factors)
        fused_features = backbone_out["fused_features"]
        reliability = backbone_out["reliability"]["s1"]["factors"]
        map_names = ("a_dark", "a_bright", "uncertainty", "reliability_logits")
        factor_reliability = {
            factor: {key: self._resize_map(reliability[factor][key], x_dark) for key in map_names}
            for factor in self.backbone.degradation_factors
        }
        guide = factor_reliability.get("illumination")
        if guide is None:
            guide = {
                key: torch.stack([maps[key] for maps in factor_reliability.values()]).mean(dim=0)
                for key in ("a_dark", "a_bright", "uncertainty")
            }
        out = self.decoder(
            fused_features,
            x_dark=x_dark,
            x_bright=x_bright,
            a_dark=guide["a_dark"],
            a_bright=guide["a_bright"],
            uncertainty=guide["uncertainty"],
            scene_gain=scene_gain,
        )
        if out["y_raw"].shape[-2:] != x_dark.shape[-2:]:
            raise RuntimeError(
                "Decoder output shape mismatch: "
                f"{tuple(out['y_raw'].shape)} vs input {tuple(x_dark.shape)}."
            )
        out.pop("decoder_feature")
        out["factor_reliability"] = factor_reliability
        if return_features:
            out.update(backbone_out)
        else:
            for key in ("degradation_factors", "fused_features", "factor_predictions"):
                out[key] = backbone_out[key]
        if self.exposure_refinement is not None:
            out["y_coarse"] = out["y_pred"]
            inputs = (out["y_coarse"], x_dark, x_bright, factor_reliability)
            if isinstance(self.exposure_refinement, ConditionalExposureRefinement):
                out["y_pred"] = self.exposure_refinement(*inputs, protection=protection)
            else:
                out["y_pred"] = self.exposure_refinement(*inputs)
            out["luma_corrected"] = rgb_to_luma(out["y_pred"])
        return out

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        return sum(parameter.numel() for parameter in self.parameters())

    def load_state_dict(self, state_dict: dict[str, torch.Tensor], strict: bool = True):
        migrated: dict[str, torch.Tensor] = {}
        for key, value in model_weights(state_dict).items():
            new_key = key
            if new_key.startswith("retinex_decoder."):
                new_key = "decoder." + new_key.removeprefix("retinex_decoder.")
            if new_key.startswith("backbone.split."):
                new_key = "backbone.decomposition." + new_key.removeprefix("backbone.split.")
            migrated[new_key] = value
        return super().load_state_dict(migrated, strict=strict)

    @staticmethod
    def _resize_map(reliability_map: torch.Tensor, x_ref: torch.Tensor) -> torch.Tensor:
        if reliability_map.shape[-2:] == x_ref.shape[-2:]:
            return reliability_map
        return F.interpolate(
            reliability_map,
            size=x_ref.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def _validate_inputs(self, x_dark: torch.Tensor, x_bright: torch.Tensor) -> None:
        for name, tensor in (("x_dark", x_dark), ("x_bright", x_bright)):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor.")
            if tensor.ndim != 4:
                raise ValueError(f"{name} must have shape [B,3,H,W], got {tuple(tensor.shape)}.")
            if tensor.shape[1] != 3:
                raise ValueError(f"{name} must have 3 channels, got shape {tuple(tensor.shape)}.")
            if not tensor.is_floating_point():
                raise TypeError(f"{name} must be a floating point tensor.")
        if x_dark.shape != x_bright.shape:
            raise ValueError(
                "x_dark and x_bright must have the same shape, got "
                f"{tuple(x_dark.shape)} and {tuple(x_bright.shape)}."
            )


def full_pair_statistics(model, dark, bright, device):
    """Prepare the full-image input once before independent crops or overlapping tiles."""
    if getattr(model, "scene_exposure", None) is None:
        return None
    return exposure_statistics(dark, bright).to(device)


def predict_fused_rgb(model: nn.Module, dark: torch.Tensor, bright: torch.Tensor,
                      scene_stats: torch.Tensor | None = None) -> torch.Tensor:
    """Predict fused RGB from two exposures and optional scene statistics."""
    if isinstance(model, Fusion):
        return model(dark, bright, scene_stats=scene_stats, predict_factors=False)["y_pred"]
    result = model(dark, bright) if scene_stats is None else model(dark, bright, scene_stats=scene_stats)
    return result["y_pred"] if isinstance(result, dict) else result
