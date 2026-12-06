from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.checkpoint_compat import artifact_strength_row
from utils.factors import DEFAULT_FACTORS, normalize_degradation_factors

DEFAULT_DEGRADATION_FACTORS = DEFAULT_FACTORS


def _choose_groups(channels: int, max_groups: int) -> int:
    for groups in range(min(channels, max_groups), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    """Conv2d + GroupNorm + SiLU block used by CFI-MEF."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        groups: int = 8,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding),
            nn.GroupNorm(_choose_groups(out_channels, groups), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    """Two convolution blocks with a residual projection when needed."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        groups: int = 8,
    ) -> None:
        super().__init__()
        if out_channels is None:
            out_channels = in_channels
        self.conv1 = ConvBlock(in_channels, out_channels, groups=groups)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_choose_groups(out_channels, groups), out_channels),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.conv2(h)
        return self.act(h + self.skip(x))


class CoarseResidual(nn.Module):
    """Refine the quarter-resolution features in a wider internal representation."""

    def __init__(self, channels: int, hidden_channels: int, depth: int, groups: int = 8) -> None:
        super().__init__()
        self.expand = ConvBlock(channels, hidden_channels, groups=groups, kernel_size=1)
        self.blocks = nn.Sequential(*(ResidualBlock(hidden_channels, groups=groups) for _ in range(depth)))
        self.reduce = nn.Conv2d(hidden_channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.reduce(self.blocks(self.expand(x)))


class Encoder(nn.Module):
    """Multi-scale encoder shared by the dark and bright streams."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        channel_mults: tuple[int, ...] = (1, 2, 4),
        groups: int = 8,
        refinement_channels: int | None = None,
    ) -> None:
        super().__init__()
        if len(channel_mults) != 3:
            raise ValueError("Encoder expects exactly three scales, e.g. (1, 2, 4).")
        channels = [base_channels * mult for mult in channel_mults]
        self.channels_by_scale = {"s1": channels[0], "s2": channels[1], "s3": channels[2]}

        self.stem = ConvBlock(in_channels, channels[0], groups=groups)
        self.enc1 = ResidualBlock(channels[0], channels[0], groups=groups)
        self.down1 = ConvBlock(channels[0], channels[1], groups=groups, kernel_size=4, stride=2, padding=1)
        self.enc2 = ResidualBlock(channels[1], channels[1], groups=groups)
        self.down2 = ConvBlock(channels[1], channels[2], groups=groups, kernel_size=4, stride=2, padding=1)
        self.enc3 = ResidualBlock(channels[2], channels[2], groups=groups)
        if refinement_channels is None:
            self.refine2 = nn.Identity()
            self.refine3 = nn.Identity()
        else:
            self.refine2 = ResidualBlock(channels[1], groups=groups)
            self.refine3 = CoarseResidual(channels[2], refinement_channels, depth=3, groups=groups)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        s1 = self.enc1(self.stem(x))
        s2 = self.refine2(self.enc2(self.down1(s1)))
        s3 = self.refine3(self.enc3(self.down2(s2)))
        return {"s1": s1, "s2": s2, "s3": s3}


class ContentFactorDecomposition(nn.Module):
    """Project shared features into content and factorized degradation representations."""

    def __init__(
        self,
        channels_by_scale: dict[str, int],
        groups: int = 8,
        degradation_factors: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        super().__init__()
        self.degradation_factors = normalize_degradation_factors(degradation_factors)
        self.content_proj = nn.ModuleDict(
            {
                scale: ConvBlock(channels, channels, groups=groups, kernel_size=1, padding=0)
                for scale, channels in channels_by_scale.items()
            }
        )
        self.degradation_proj = nn.ModuleDict(
            {
                factor: nn.ModuleDict(
                    {
                        scale: ConvBlock(channels, channels, groups=groups, kernel_size=1, padding=0)
                        for scale, channels in channels_by_scale.items()
                    }
                )
                for factor in self.degradation_factors
            }
        )

    def _split_one(
        self,
        features: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]]]:
        content = {scale: self.content_proj[scale](feature) for scale, feature in features.items()}
        degradation = {
            factor: {
                scale: self.degradation_proj[factor][scale](feature)
                for scale, feature in features.items()
            }
            for factor in self.degradation_factors
        }
        return content, degradation

    def forward(
        self,
        feat_dark: dict[str, torch.Tensor],
        feat_bright: dict[str, torch.Tensor],
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        dict[str, dict[str, torch.Tensor]],
        dict[str, dict[str, torch.Tensor]],
    ]:
        content_dark, degradation_factors_dark = self._split_one(feat_dark)
        content_bright, degradation_factors_bright = self._split_one(feat_bright)
        return content_dark, content_bright, degradation_factors_dark, degradation_factors_bright


class FactorReliabilityHead(nn.Module):
    """Estimate factor-wise dark/bright reliability and independent uncertainty."""

    def __init__(
        self,
        channels_by_scale: dict[str, int],
        groups: int = 8,
        degradation_factors: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        super().__init__()
        self.degradation_factors = normalize_degradation_factors(degradation_factors)
        self.heads = nn.ModuleDict(
            {
                factor: nn.ModuleDict(
                    {
                        scale: nn.Sequential(
                            ConvBlock(channels * 6, channels, groups=groups),
                            ResidualBlock(channels, channels, groups=groups),
                            nn.Conv2d(channels, 3, kernel_size=3, padding=1),
                        )
                        for scale, channels in channels_by_scale.items()
                    }
                )
                for factor in self.degradation_factors
            }
        )

    def forward(
        self,
        content_dark: dict[str, torch.Tensor],
        content_bright: dict[str, torch.Tensor],
        degradation_factors_dark: dict[str, dict[str, torch.Tensor]],
        degradation_factors_bright: dict[str, dict[str, torch.Tensor]],
        *,
        use_uncertainty: bool = True,
    ) -> dict[str, dict[str, Any]]:
        outputs: dict[str, dict[str, Any]] = {}
        for scale in content_dark:
            c_dark = content_dark[scale]
            c_bright = content_bright[scale]
            content_difference = (c_dark - c_bright).abs()

            factor_outputs: dict[str, dict[str, torch.Tensor]] = {}
            for factor in self.degradation_factors:
                d_dark = degradation_factors_dark[factor][scale]
                d_bright = degradation_factors_bright[factor][scale]
                reliability_input = torch.cat(
                    [
                        c_dark,
                        c_bright,
                        content_difference,
                        d_dark,
                        d_bright,
                        torch.abs(d_dark - d_bright),
                    ],
                    dim=1,
                )
                raw = self.heads[factor][scale](reliability_input)
                reliability_logits = raw[:, :2]
                weights = torch.softmax(reliability_logits, dim=1)
                a_dark_f = weights[:, 0:1]
                a_bright_f = weights[:, 1:2]
                u_f = torch.sigmoid(raw[:, 2:3]) if use_uncertainty else torch.zeros_like(a_dark_f)
                factor_outputs[factor] = {
                    "a_dark": a_dark_f,
                    "a_bright": a_bright_f,
                    "uncertainty": u_f,
                    "reliability_logits": reliability_logits,
                }

            outputs[scale] = {"factors": factor_outputs}
        return outputs


class ReliabilityGuidedFusion(nn.Module):
    """Fuse content and factorized degradation features with learned reliability."""

    def __init__(
        self,
        channels_by_scale: dict[str, int],
        groups: int = 8,
        degradation_factors: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        super().__init__()
        self.degradation_factors = normalize_degradation_factors(degradation_factors)
        num_factors = len(self.degradation_factors)
        self.content_context_blocks = nn.ModuleDict()
        self.factor_context_blocks = nn.ModuleDict(
            {factor: nn.ModuleDict() for factor in self.degradation_factors}
        )
        self.factor_reduce_blocks = nn.ModuleDict()
        self.fuse_blocks = nn.ModuleDict()
        for scale, channels in channels_by_scale.items():
            self.content_context_blocks[scale] = nn.Sequential(
                ConvBlock(channels * (2 + 2 * num_factors), channels, groups=groups),
                ResidualBlock(channels, channels, groups=groups),
            )
            for factor in self.degradation_factors:
                self.factor_context_blocks[factor][scale] = nn.Sequential(
                    ConvBlock(channels * 4, channels, groups=groups),
                    ResidualBlock(channels, channels, groups=groups),
                )
            self.factor_reduce_blocks[scale] = nn.Sequential(
                ConvBlock(channels * num_factors, channels, groups=groups),
                ResidualBlock(channels, channels, groups=groups),
            )
            self.fuse_blocks[scale] = nn.Sequential(
                ConvBlock(channels * 2, channels, groups=groups),
                ResidualBlock(channels, channels, groups=groups),
            )

    def forward(
        self,
        content_dark: dict[str, torch.Tensor],
        content_bright: dict[str, torch.Tensor],
        degradation_factors_dark: dict[str, dict[str, torch.Tensor]],
        degradation_factors_bright: dict[str, dict[str, torch.Tensor]],
        reliability: dict[str, dict[str, Any]],
        *,
        return_features: bool = True,
        use_uncertainty: bool = True,
    ) -> dict[str, Any]:
        fused_features: dict[str, torch.Tensor] = {}
        content_fused: dict[str, torch.Tensor] = {}
        degradation_fused: dict[str, torch.Tensor] = {}
        degradation_fused_factors: dict[str, dict[str, torch.Tensor]] = {
            factor: {} for factor in self.degradation_factors
        }
        degradation_factor_concat: dict[str, torch.Tensor] = {}

        for scale in content_dark:
            factor_reliability = reliability[scale]["factors"]
            a_dark = torch.stack(
                [factor_reliability[factor]["a_dark"] for factor in self.degradation_factors],
                dim=0,
            ).mean(dim=0)
            a_bright = torch.stack(
                [factor_reliability[factor]["a_bright"] for factor in self.degradation_factors],
                dim=0,
            ).mean(dim=0)
            content_fused_scale = a_dark * content_dark[scale] + a_bright * content_bright[scale]
            if use_uncertainty:
                uncertainty = torch.stack([rel["uncertainty"] for rel in factor_reliability.values()]).mean(0)
                inputs = [content_dark[scale], content_bright[scale]]
                for factor in self.degradation_factors:
                    inputs.extend((degradation_factors_dark[factor][scale], degradation_factors_bright[factor][scale]))
                context = self.content_context_blocks[scale](torch.cat(inputs, dim=1))
                content_fused_scale = (1.0 - uncertainty) * content_fused_scale + uncertainty * context

            degradation_fused_values: list[torch.Tensor] = []
            for factor in self.degradation_factors:
                rel_f = factor_reliability[factor]
                a_dark_f = rel_f["a_dark"]
                a_bright_f = rel_f["a_bright"]
                d_dark_f = degradation_factors_dark[factor][scale]
                d_bright_f = degradation_factors_bright[factor][scale]
                degradation_fused_factor = a_dark_f * d_dark_f + a_bright_f * d_bright_f
                if use_uncertainty:
                    u_f = rel_f["uncertainty"]
                    context = self.factor_context_blocks[factor][scale](
                        torch.cat((content_dark[scale], content_bright[scale], d_dark_f, d_bright_f), dim=1)
                    )
                    degradation_fused_factor = (1.0 - u_f) * degradation_fused_factor + u_f * context
                if return_features:
                    degradation_fused_factors[factor][scale] = degradation_fused_factor
                degradation_fused_values.append(degradation_fused_factor)

            factor_concat = torch.cat(degradation_fused_values, dim=1)
            degradation_fused_scale = self.factor_reduce_blocks[scale](factor_concat)
            fused_features[scale] = self.fuse_blocks[scale](
                torch.cat([content_fused_scale, degradation_fused_scale], dim=1)
            )
            if return_features:
                content_fused[scale] = content_fused_scale
                degradation_fused[scale] = degradation_fused_scale
                degradation_factor_concat[scale] = factor_concat

        if not return_features:
            return {"fused": fused_features}
        return {
            "fused": fused_features,
            "content_fused": content_fused,
            "degradation_fused": degradation_fused,
            "degradation_fused_factors": degradation_fused_factors,
            "degradation_factor_concat": degradation_factor_concat,
        }


class FactorPredictionHead(nn.Module):
    """Predict image-level synthetic factor metadata from factorized degradation features.

    The head is shared by dark and bright views: it receives one view's factor
    features and predicts normalized degradation parameters, including channel-wise
    color corrections. Causal pretraining uses these predictions for supervision.
    """

    def __init__(
        self,
        channels_by_scale: dict[str, int],
        degradation_factors: tuple[str, ...] | list[str] | None = None,
        hidden_channels: int | None = None,
    ) -> None:
        super().__init__()
        self.degradation_factors = normalize_degradation_factors(degradation_factors)
        self.scales = tuple(channels_by_scale.keys())
        total_channels = sum(int(channels_by_scale[scale]) for scale in self.scales)
        hidden = int(hidden_channels) if hidden_channels is not None else max(64, total_channels // 2)
        self.output_dims = {
            "illumination": 3,
            "noise": 4,
            "color": 8,
            "clipping": 3,
            "artifact": 1,
        }
        self.heads = nn.ModuleDict(
            {
                factor: nn.Sequential(
                    nn.Linear(total_channels, hidden),
                    nn.SiLU(inplace=True),
                    nn.Linear(hidden, hidden),
                    nn.SiLU(inplace=True),
                    nn.Linear(hidden, self.output_dims.get(factor, 1)),
                )
                for factor in self.degradation_factors
            }
        )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        for suffix in ("weight", "bias"):
            key = prefix + "heads.artifact.4." + suffix
            if key in state_dict:
                state_dict[key] = artifact_strength_row(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def forward(
        self,
        degradation_factors_view: dict[str, dict[str, torch.Tensor]],
    ) -> dict[str, dict[str, torch.Tensor]]:
        predictions: dict[str, dict[str, torch.Tensor]] = {}
        for factor in self.degradation_factors:
            if factor not in degradation_factors_view:
                continue
            pooled_features: list[torch.Tensor] = []
            for scale in self.scales:
                feature = degradation_factors_view[factor].get(scale)
                if not torch.is_tensor(feature):
                    raise KeyError(f"Missing degradation feature for factor={factor!r}, scale={scale!r}.")
                pooled_features.append(F.adaptive_avg_pool2d(feature, 1).flatten(1))
            raw = self.heads[factor](torch.cat(pooled_features, dim=1))
            predictions[factor] = self._format_factor_prediction(factor, raw)
        return predictions

    @staticmethod
    def _safe(x: torch.Tensor) -> torch.Tensor:
        return torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)

    def _format_factor_prediction(self, factor: str, raw: torch.Tensor) -> dict[str, torch.Tensor]:
        if factor == "illumination":
            return {
                "exposure_ev_norm": self._safe(torch.tanh(raw[:, 0:1])),
                "gamma_norm": self._safe(torch.sigmoid(raw[:, 1:2])),
                "severity": self._safe(torch.sigmoid(raw[:, 2:3])),
            }
        if factor == "noise":
            return {
                "read_sigma_norm": self._safe(torch.sigmoid(raw[:, 0:1])),
                "shot_sigma_norm": self._safe(torch.sigmoid(raw[:, 1:2])),
                "noise_sigma_norm": self._safe(torch.sigmoid(raw[:, 2:3])),
                "severity": self._safe(torch.sigmoid(raw[:, 3:4])),
            }
        if factor == "color":
            return {
                "wb_gain_delta_norm": self._safe(torch.tanh(raw[:, 0:3])),
                "rgb_bias_norm": self._safe(torch.tanh(raw[:, 3:6])),
                "tint_strength_norm": self._safe(torch.sigmoid(raw[:, 6:7])),
                "severity": self._safe(torch.sigmoid(raw[:, 7:8])),
            }
        if factor == "clipping":
            return {
                "under_clip_ratio": self._safe(torch.sigmoid(raw[:, 0:1])),
                "over_clip_ratio": self._safe(torch.sigmoid(raw[:, 1:2])),
                "severity": self._safe(torch.sigmoid(raw[:, 2:3])),
            }
        if factor == "artifact":
            return {"artifact_strength": self._safe(torch.sigmoid(raw))}
        return {"severity": self._safe(torch.sigmoid(raw[:, 0:1]))}
