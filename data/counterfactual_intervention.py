from __future__ import annotations

import math
import random
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import torch
import torch.nn.functional as F

from data.exposure_brackets import SICEBrackets
from utils.config import merge_dict
from utils.factors import DEFAULT_FACTORS, normalize_degradation_factors
from utils.image_tensors import rgb_to_luma

DEFAULT_FACTOR_NAMES = DEFAULT_FACTORS
SET_SCHEMA_VERSION = 3
SEVERITY_LEVELS = ("mild", "medium", "strong", "extreme")
SEVERITY_SCORE = {"mild": 0.15, "medium": 0.40, "strong": 0.70, "extreme": 1.0}
PROFILE_FACTORS = {
    "exposure_only": ("illumination",),
    "exposure_noise_coupled": ("illumination", "noise"),
    "exposure_clip_coupled": ("illumination", "clipping"),
    "exposure_color_coupled": ("illumination", "color"),
    "color_only": ("color",),
    "noise_only": ("noise",),
    "clipping_only": ("clipping",),
    "artifact_only": ("artifact",),
    "full_mixed": DEFAULT_FACTORS,
    "dark_noise_color": ("illumination", "noise", "color"),
    "bright_clipping_blur": ("illumination", "clipping", "artifact"),
}
PROFILE_NAMES = tuple(PROFILE_FACTORS)
PROFILE_SLOTS = {"dark_noise_color": "dark", "bright_clipping_blur": "bright"}


class CounterfactualInterventionGenerator:
    """Generate matched exposure pairs with known degradation factors."""

    def __init__(self, cfg: Mapping[str, Any] | None = None, **kwargs: Any) -> None:
        config: dict[str, Any] = dict(cfg or {})
        config.update(kwargs)
        self.config = config
        self.revision = int(config.get("generator_revision", 2))
        if self.revision not in (2, 3):
            raise ValueError(f"Unsupported generator revision: {self.revision}")
        self.schema_version = SET_SCHEMA_VERSION
        self.factor_names = normalize_degradation_factors(config.get("factor_names"))
        self.factor_cfg = self._build_factor_config(config.get("factors", {}))
        self.set_cfg = dict(config.get("set", {})) if isinstance(config.get("set", {}), Mapping) else {}
        self.curriculum_cfg = (
            dict(config.get("curriculum", {}))
            if isinstance(config.get("curriculum", {}), Mapping)
            else {}
        )
        self.safety_cfg = {
            "enabled": True, "max_joint_invalid_ratio": 0.15, "max_attempts": 3,
            **dict(config.get("safety", {})),
        }
        self._validate_factor_ranges()
        table = config.get("sice_bracket_table")
        self.sice_brackets = SICEBrackets(table, config.get("bright_bracket_probability", 0.0)) if table else None
        self.prediction_normalizers = self._prediction_normalizers()

        seed = config.get("seed")
        self._generator: torch.Generator | None = None
        if seed is not None:
            self._generator = torch.Generator()
            self._generator.manual_seed(int(seed))

    def generate_counterfactual_set(
        self,
        target: torch.Tensor,
        epoch: int | None = None,
        global_step: int | None = None,
        total_epochs: int | None = None,
        mode: str = "train",
        force_num_pairs: int | None = None,
        force_pair_specs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Render an anchor exposure pair and its configured interventions from one reference."""
        target_b, squeeze = self._as_batched_rgb(target)
        target_b = target_b.clamp(0.0, 1.0)
        policy = self.get_curriculum_phase(
            epoch=epoch,
            global_step=global_step,
            total_epochs=total_epochs,
            mode=mode,
        )
        specs = self.sample_pair_specs(
            target_b,
            policy,
            force_num_pairs=force_num_pairs,
            force_pair_specs=force_pair_specs,
            global_step=global_step if mode == "train" else None,
        )
        pairs: list[dict[str, Any]] = []
        for index, spec in enumerate(specs):
            reference_plans = pairs[0]["intervention_plan"] if pairs else None
            safety_active = mode == "train" and force_pair_specs is None and self.safety_cfg["enabled"]
            attempts = int(self.safety_cfg["max_attempts"]) if safety_active else 1
            pair_id = str(spec.get("pair_id", f"cf{index}"))
            for attempt in range(attempts):
                pair = self.generate_pair_from_spec(target_b, spec, pair_id, reference_plans)
                invalid = pair["meta"]["pair"]["introduced_joint_invalid_ratio"]
                if not bool((invalid > self.safety_cfg["max_joint_invalid_ratio"]).any()) or not safety_active:
                    break
            fallback = safety_active and bool((invalid > self.safety_cfg["max_joint_invalid_ratio"]).any())
            if fallback:
                mild_spec = dict(spec, under_level="mild", over_level="mild", pair_type="mild_under_mild_over")
                mild_spec.pop("sice_bracket", None)
                pair = self.generate_pair_from_spec(target_b, mild_spec, pair_id, reference_plans)
            pair["meta"]["safety"] = {
                "attempts": attempt + 1, "fallback_to_mild": fallback,
                "requested_under_level": spec["under_level"], "requested_over_level": spec["over_level"],
                "unresolved": bool((pair["meta"]["pair"]["introduced_joint_invalid_ratio"] > self.safety_cfg["max_joint_invalid_ratio"]).any()),
            }
            pairs.append(pair)

        if len(pairs) < 2:
            raise RuntimeError("generate_counterfactual_set requires at least two pairs.")

        anchor_index = 0
        if policy.get("anchor_policy", "least_severe") != "first":
            anchor_index = min(range(len(pairs)), key=lambda i: pairs[i]["severity_score"].detach().float().mean().item())
        for index, pair in enumerate(pairs):
            pair["set_role"] = "anchor" if index == anchor_index else "comparison"
            pair["meta"]["set_role"] = pair["set_role"]

        comparison_mode = str(policy.get("comparison_mode", "anchor_vs_all"))
        max_comparisons = int(policy.get("max_comparisons", 3))
        comparisons = self._build_comparisons(pairs, comparison_mode, max_comparisons, anchor_index=anchor_index)

        meta_pairs = [
            {
                "pair_id": pair["pair_id"],
                "pair_type": pair["pair_type"],
                "under_level": pair["under_level"],
                "over_level": pair["over_level"],
                "profile": pair["profile"],
                "set_role": pair["set_role"],
                "severity_score": pair["severity_score"],
                "severity_score_mean": pair["severity_score"].detach().float().mean(),
                "dark": pair["meta"]["dark"],
                "bright": pair["meta"]["bright"],
                "pair": pair["meta"]["pair"],
                "safety": pair["meta"]["safety"],
                "controlled_intervention": pair["meta"].get("controlled_intervention"),
            }
            for pair in pairs
        ]
        severity_values = torch.stack([pair["severity_score"] for pair in pairs], dim=0)
        profile_values = [pair["profile"] for pair in pairs]
        level_pairs = [(pair["under_level"], pair["over_level"]) for pair in pairs]
        meta = {
            "schema_version": SET_SCHEMA_VERSION,
            "factor_names": self.factor_names,
            "factors": self.factor_cfg,
            "prediction_normalizers": self.prediction_normalizers,
            "safety": self.safety_cfg,
            "set": {
                "num_pairs": len(pairs),
                "mode": mode,
                "curriculum_phase": policy.get("phase_name", "none"),
                "comparison_mode": comparison_mode,
                "max_comparisons": max_comparisons,
                "avg_severity": severity_values.mean(dim=0),
                "max_severity": severity_values.max(dim=0).values,
                "extreme_ratio": target_b.new_tensor(
                    float(sum("extreme" in levels for levels in level_pairs)) / float(len(pairs))
                ),
                "full_mixed_ratio": target_b.new_tensor(
                    float(sum(profile == "full_mixed" for profile in profile_values)) / float(len(pairs))
                ),
            },
            "pairs": meta_pairs,
            "comparisons": comparisons,
            "anchor_index": anchor_index,
            "sampling": {
                "policy": str(self.set_cfg.get("mode", "stochastic")),
                "allowed_levels": tuple(policy.get("allowed_levels", SEVERITY_LEVELS)),
                "allowed_profiles": tuple(policy.get("allowed_profiles", PROFILE_NAMES)),
                "pair_sampling": dict(policy.get("pair_sampling", {})),
                "profile_sampling": dict(policy.get("profile_sampling", {})),
            },
            "target_stats": self.compute_view_summary(target_b),
            "generator_config": self._safe_config_summary(),
        }
        # Drop temporary rendering plans once the exposures and their metadata are ready.
        for pair in pairs:
            pair.pop("intervention_plan", None)

        target_out = target_b.squeeze(0) if squeeze else target_b
        cf_set: dict[str, Any] = {
            "schema_version": SET_SCHEMA_VERSION,
            "factor_names": self.factor_names,
            "pairs": pairs,
            "comparisons": comparisons,
            "meta": meta,
            "target": target_out,
        }
        if squeeze:
            for pair in cf_set["pairs"]:
                pair["x_dark"] = pair["x_dark"].squeeze(0)
                pair["x_bright"] = pair["x_bright"].squeeze(0)
        return cf_set

    def generate_pair_from_spec(
        self,
        target: torch.Tensor,
        spec: Mapping[str, Any],
        pair_id: str,
        reference_plans: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Render one exposure pair from its underexposure, overexposure and degradation settings."""
        target_b, _ = self._as_batched_rgb(target)
        under_level = self._normalize_severity(str(spec.get("under_level", "mild")))
        over_level = self._normalize_severity(str(spec.get("over_level", "mild")))
        profile = self._normalize_profile(str(spec.get("profile", "full_mixed")))
        pair_type = str(spec.get("pair_type", f"{under_level}_under_{over_level}_over"))
        set_role = str(spec.get("set_role", "comparison"))

        dark_curve, bright_curve = None, None
        if spec.get("sice_bracket"):
            dark_curve, bright_curve = self.sice_brackets.sample(target_b, self._generator)
        dark_plan = self.sample_view_plan(target_b, "dark", under_level, profile, dark_curve)
        bright_plan = self.sample_view_plan(target_b, "bright", over_level, profile, bright_curve)
        if dark_curve is not None:
            under_level = over_level = "sice"
            pair_type = "sice_bracket"
        controlled_factor = spec.get("intervened_factor")
        controlled_slot = spec.get("intervened_slot")
        targets = spec.get("intervention_targets")
        if controlled_factor is not None:
            if controlled_slot not in {"dark", "bright"}:
                raise ValueError("A single-factor intervention needs a dark or bright slot.")
            targets = {controlled_slot: (controlled_factor,)}
        elif dark_plan["noise"]["enabled"] and bright_plan["noise"]["enabled"]:
            # Noise strength must not be identifiable solely from the exposure slot.
            swap = self._rand(target_b, (target_b.shape[0], 1, 1, 1)) < 0.5
            for key in ("read_sigma", "shot_sigma"):
                dark_value, bright_value = dark_plan["noise"][key], bright_plan["noise"][key]
                dark_plan["noise"][key] = torch.where(swap, bright_value, dark_value)
                bright_plan["noise"][key] = torch.where(swap, dark_value, bright_value)
        if targets is not None:
            if reference_plans is None:
                raise ValueError("A matched intervention requires the reference exposure plans.")
            sampled = {"dark": dark_plan, "bright": bright_plan}
            plans = deepcopy(reference_plans)
            for slot, factors in targets.items():
                for factor in factors:
                    plans[slot][factor] = sampled[slot][factor]
                if self.revision == 3 and "clipping" in factors:
                    level = under_level if slot == "dark" else over_level
                    tail = {"mild": 0.01, "medium": 0.05, "strong": 0.10, "extreme": 0.20}[level]
                    plans[slot]["clipping"]["quantile"] = tail if slot == "dark" else 1 - tail
            dark_plan, bright_plan = plans["dark"], plans["bright"]
        x_dark, dark_meta = self.apply_view_intervention(target_b, dark_plan, role="dark")
        x_bright, bright_meta = self.apply_view_intervention(target_b, bright_plan, role="bright")
        pair_core = self.build_pair_metadata(
            dark_meta,
            bright_meta,
            pair_id=pair_id,
            severity=f"{under_level}_{over_level}",
            pair_type=pair_type,
            under_level=under_level,
            over_level=over_level,
            profile=profile,
        )
        target_luma = rgb_to_luma(target_b)
        target_valid = (target_luma > 0.01) & (target_luma < 0.99)
        joint_invalid = (dark_meta["content_valid_mask"] <= 0) & (bright_meta["content_valid_mask"] <= 0)
        pair_core["introduced_joint_invalid_ratio"] = (joint_invalid & target_valid).float().mean((2, 3), keepdim=True).detach()
        pair_core["target_invalid_ratio"] = (~target_valid).float().mean((2, 3), keepdim=True).detach()
        if self.revision == 3:
            pair_core["observable_mask"] = torch.maximum(dark_meta["detail_valid_mask"], bright_meta["detail_valid_mask"])
        pair_meta = {
            "pair_id": pair_id,
            "severity": f"{under_level}_{over_level}",
            "dark": dark_meta,
            "bright": bright_meta,
            "pair": pair_core,
            "pair_type": pair_type,
            "under_level": under_level,
            "over_level": over_level,
            "profile": profile,
            "set_role": set_role,
        }
        if targets is not None:
            details = {"targets": targets, "reference_pair_id": "cf0", "fixed_other_exogenous_parameters": True}
            if controlled_factor is not None:
                details.update(factor=controlled_factor, slot=controlled_slot)
            pair_meta["controlled_intervention"] = details
        severity_score = self.compute_pair_severity_score(pair_meta, target_b)
        pair_meta["pair"]["severity_score"] = severity_score.detach()
        pair_meta["severity_score"] = severity_score.detach()
        return {
            "pair_id": pair_id,
            "x_dark": x_dark.clamp(0.0, 1.0),
            "x_bright": x_bright.clamp(0.0, 1.0),
            "meta": pair_meta,
            "pair_type": pair_type,
            "under_level": under_level,
            "over_level": over_level,
            "profile": profile,
            "set_role": set_role,
            "severity_score": severity_score.detach(),
            "intervention_plan": {"dark": dark_plan, "bright": bright_plan},
        }

    def generate_counterfactual_grid(
        self,
        target: torch.Tensor,
        levels: tuple[str, ...] = SEVERITY_LEVELS,
        profiles: tuple[str, ...] = ("exposure_only", "exposure_clip_coupled", "full_mixed"),
        max_pairs: int | None = None,
    ) -> dict[str, Any]:
        specs: list[dict[str, Any]] = []
        for profile in profiles:
            for under_level in levels:
                for over_level in levels:
                    specs.append(
                        {
                            "under_level": self._normalize_severity(under_level),
                            "over_level": self._normalize_severity(over_level),
                            "profile": self._normalize_profile(profile),
                            "pair_type": f"{under_level}_under_{over_level}_over",
                            "set_role": "comparison",
                        }
                    )
        if max_pairs is not None:
            specs = specs[: max(2, int(max_pairs))]
        if specs:
            specs[0]["set_role"] = "anchor"
        return self.generate_counterfactual_set(
            target,
            mode="eval",
            force_pair_specs=specs,
            force_num_pairs=len(specs),
        )

    def get_curriculum_phase(
        self,
        epoch: int | None,
        global_step: int | None,
        total_epochs: int | None,
        mode: str,
    ) -> dict[str, Any]:
        """Return the current counterfactual set sampling policy."""
        set_policy = self._default_set_policy()
        set_policy = merge_dict(set_policy, self.set_cfg)
        phase_name = "none"
        mode = str(mode).lower()
        if mode in {"debug", "eval"} or not bool(self.curriculum_cfg.get("enabled", False)):
            if mode in {"debug", "eval"}:
                phase_name = mode
            set_policy["phase_name"] = phase_name
            return set_policy

        if epoch is None or total_epochs is None or int(total_epochs) <= 0:
            phase_name = str(self.curriculum_cfg.get("default_phase", "main"))
        else:
            progress = max(0.0, min(1.0, float(epoch) / max(float(total_epochs), 1.0)))
            warmup_ratio = float(self.curriculum_cfg.get("warmup_ratio", 0.20))
            main_ratio = float(self.curriculum_cfg.get("main_ratio", 0.60))
            if progress <= warmup_ratio:
                phase_name = "warmup"
            elif progress <= warmup_ratio + main_ratio:
                phase_name = "main"
            else:
                phase_name = "late"

        phase_defaults = self._default_curriculum_phases().get(phase_name, {})
        phases = self.curriculum_cfg.get("phases", {})
        phase_override = phases.get(phase_name, {}) if isinstance(phases, Mapping) else {}
        phase_policy = merge_dict(dict(phase_defaults), dict(phase_override))
        set_policy = merge_dict(set_policy, phase_policy)
        set_policy["phase_name"] = phase_name
        return set_policy

    def sample_pair_specs(
        self,
        target: torch.Tensor,
        policy: Mapping[str, Any],
        force_num_pairs: int | None = None,
        force_pair_specs: list[dict[str, Any]] | None = None,
        *,
        global_step: int | None = None,
    ) -> list[dict[str, Any]]:
        if force_pair_specs is not None:
            specs = [dict(spec) for spec in force_pair_specs]
            for index, spec in enumerate(specs):
                spec.setdefault("under_level", "mild")
                spec.setdefault("over_level", "mild")
                spec.setdefault("pair_id", f"cf{index}")
                spec.setdefault("pair_type", f"{spec['under_level']}_under_{spec['over_level']}_over")
                spec.setdefault("profile", "full_mixed")
                spec.setdefault("set_role", "anchor" if index == 0 else "comparison")
            return specs

        allowed_levels = tuple(str(level) for level in policy.get("allowed_levels", SEVERITY_LEVELS))
        allowed_profiles = tuple(str(profile) for profile in policy.get("allowed_profiles", PROFILE_NAMES))
        matched = policy.get("mode") == "matched_triplet"
        num_pairs = int(force_num_pairs if force_num_pairs is not None else policy.get("num_pairs", 3))
        min_pairs = int(policy.get("min_pairs", 2))
        max_pairs = int(policy.get("max_pairs", max(num_pairs, min_pairs)))
        num_pairs = min(max(num_pairs, min_pairs), max_pairs)

        pair_sampling = dict(policy.get("pair_sampling", {}))
        profile_sampling = dict(policy.get("profile_sampling", {}))
        caps = policy.get("caps", {}) if isinstance(policy.get("caps", {}), Mapping) else {}
        max_extreme_ratio = float(caps.get("max_extreme_pair_prob", 0.10))
        max_full_mixed_ratio = float(caps.get("max_full_mixed_prob", 0.08))
        lowest = min(allowed_levels, key=lambda level: SEVERITY_SCORE.get(level, 1.0))
        anchor_profile = "exposure_only" if "exposure_only" in allowed_profiles else allowed_profiles[0]
        anchor_weight = 1.0
        if self.revision == 3 and not matched:
            anchor_profile, anchor_weight = self._sample_profile(target, allowed_profiles, profile_sampling, max_full_mixed_ratio)
        specs = [
            {
                "pair_id": "cf0",
                "under_level": lowest,
                "over_level": lowest,
                "profile": anchor_profile,
                "pair_type": f"{lowest}_under_{lowest}_over",
                "set_role": "anchor",
                "sampled_weight": anchor_weight,
                "curriculum_phase": policy.get("phase_name", "none"),
            }
        ]
        if (self.sice_brackets is not None and "exposure_only" in allowed_profiles
                and "illumination" in self.factor_names and self.factor_cfg["illumination"].get("enabled", True)):
            specs[0].update(sice_bracket=True, profile="exposure_only", sampled_weight=1.0)

        factor_profiles = {
            "illumination": "exposure_only", "noise": "noise_only", "color": "color_only",
            "clipping": "clipping_only", "artifact": "artifact_only",
        }
        active = [factor for factor in self.factor_names if self.factor_cfg[factor].get("enabled", True)]
        controlled_factors = [factor for factor, profile in factor_profiles.items()
                              if factor in active and profile in allowed_profiles]
        # Revision 2 resamples noise each time it renders a view.
        if self.revision == 2 and anchor_profile != "exposure_only":
            controlled_factors = []
        strata = [(factor, slot) for factor in controlled_factors for slot in ("dark", "bright")]
        if matched:
            profile_targets = {name: self._profile_targets(name, active) for name in allowed_profiles}
            allowed_profiles = tuple(name for name, targets in profile_targets.items() if targets)
        if matched or policy.get("mode") == "stratified":
            block_size = len(strata) if matched else int(policy["controlled_block_size"])
            if block_size < max(1, len(strata)):
                raise ValueError("controlled_block_size must cover every active factor and exposure slot.")
            controlled_probability = len(strata) / block_size
        else:
            block_size = 0
            controlled_probability = float(policy.get("controlled_probability", 0.30))
            if not 0.0 <= controlled_probability <= 1.0:
                raise ValueError("controlled_probability must be in [0,1].")

        while len(specs) < num_pairs:
            under_level, over_level, pair_weight = self._sample_level_pair(
                target, allowed_levels, pair_sampling, max_extreme_ratio,
            )
            profile, profile_weight = self._sample_profile(target, allowed_profiles, profile_sampling, max_full_mixed_ratio)
            control: dict[str, Any] = {}
            intervention = None
            if matched and len(specs) > 1:
                control["intervention_targets"] = profile_targets[profile]
            elif block_size and global_step is not None:
                index = global_step if matched else global_step * (num_pairs - 1) + len(specs) - 1
                intervention = self._stratified_control(strata, index, block_size)
            elif controlled_factors and float(self._rand(target, (1,))) < controlled_probability:
                factor = controlled_factors[self._weighted_index(target, [1.0] * len(controlled_factors))]
                slot = "dark" if float(self._rand(target, (1,))) < 0.5 else "bright"
                intervention = (factor, slot)
            if intervention is not None:
                factor, slot = intervention
                profile = factor_profiles[factor]
                profile_weight = controlled_probability / len(strata)
                control = {"intervened_factor": factor, "intervened_slot": slot}
            elif not control:
                profile_weight *= 1.0 - controlled_probability if controlled_factors else 1.0
            specs.append(
                {
                    "pair_id": f"cf{len(specs)}",
                    "under_level": under_level,
                    "over_level": over_level,
                    "profile": profile,
                    "pair_type": f"{under_level}_under_{over_level}_over",
                    "set_role": "comparison",
                    "sampled_weight": float(pair_weight * profile_weight),
                    "curriculum_phase": policy.get("phase_name", "none"),
                    **control,
                }
            )
        return specs

    @staticmethod
    def _profile_targets(profile: str, active: list[str]) -> dict[str, tuple[str, ...]]:
        slot = PROFILE_SLOTS.get(profile)
        factors = tuple(f for f in PROFILE_FACTORS[profile] if f in active and not (slot and f == "illumination"))
        return dict.fromkeys((slot,) if slot else ("dark", "bright"), factors) if factors else {}

    def _stratified_control(
        self, strata: list[tuple[str, str]], index: int, block_size: int,
    ) -> tuple[str, str] | None:
        # The saved training step reconstructs the shuffled block after a restart.
        block, offset = divmod(index, block_size)
        seed = self._generator.initial_seed() if self._generator is not None else torch.initial_seed()
        schedule: list[tuple[str, str] | None] = list(strata)
        schedule.extend([None] * (block_size - len(strata)))
        random.Random(f"{seed}/{block}").shuffle(schedule)
        return schedule[offset]

    def sample_view_plan(
        self,
        target: torch.Tensor,
        role: str,
        severity: str,
        profile: str = "full_mixed",
        exposure_curve: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Sample a factor intervention plan for one view."""
        target_b, _ = self._as_batched_rgb(target)
        batch = target_b.shape[0]
        shape1 = (batch, 1, 1, 1)
        shape3 = (batch, 3, 1, 1)
        severity = self._normalize_severity(severity)
        role = self._normalize_role(role)
        profile = self._normalize_profile(profile)
        factors = PROFILE_FACTORS[profile]
        if PROFILE_SLOTS.get(profile, role) != role:
            factors = ("illumination",)
        enabled = {
            factor: (factor in factors or (self.revision == 3 and factor == "illumination"))
            and factor in self.factor_names and bool(self.factor_cfg[factor].get("enabled", True))
            for factor in DEFAULT_FACTORS
        }

        illum_cfg = self.factor_cfg["illumination"][role][severity]
        noise_cfg = self.factor_cfg["noise"][role][severity]
        color_cfg = self.factor_cfg["color"][severity]
        clipping_cfg = self.factor_cfg["clipping"][role][severity]
        artifact_cfg = self.factor_cfg["artifact"]["mild" if profile == "bright_clipping_blur" else severity]

        if exposure_curve is not None:
            exposure_ev, gamma = exposure_curve
        elif enabled["illumination"]:
            exposure_ev = self._uniform(target_b, shape1, illum_cfg["exposure_ev"])
            gamma = self._uniform(target_b, shape1, illum_cfg["gamma"])
        else:
            exposure_ev, gamma = target_b.new_zeros(shape1), target_b.new_ones(shape1)
        gain = torch.pow(target_b.new_tensor(2.0), exposure_ev)

        read_sigma = self._uniform(target_b, shape1, noise_cfg["read_sigma"]) if enabled["noise"] else target_b.new_zeros(shape1)
        shot_sigma = self._uniform(target_b, shape1, noise_cfg["shot_sigma"]) if enabled["noise"] else target_b.new_zeros(shape1)

        wb_gain = self._uniform(target_b, shape3, color_cfg["wb_gain"]) if enabled["color"] else target_b.new_ones(shape3)
        rgb_bias = self._uniform(target_b, shape3, color_cfg["rgb_bias"]) if enabled["color"] else target_b.new_zeros(shape3)

        under_threshold = self._uniform(target_b, shape1, clipping_cfg.get("under_threshold", (0.0, 0.0))) if enabled["clipping"] else target_b.new_zeros(shape1)
        over_threshold = self._uniform(target_b, shape1, clipping_cfg.get("over_threshold", (1.0, 1.0))) if enabled["clipping"] else target_b.new_ones(shape1)

        blur_sigma = self._uniform(target_b, shape1, artifact_cfg["blur_sigma"]) if enabled["artifact"] else target_b.new_zeros(shape1)

        plan = {
            "role": role,
            "severity": severity,
            "illumination": {
                "enabled": bool(self.factor_cfg["illumination"].get("enabled", True)) and enabled["illumination"],
                "exposure_ev": exposure_ev,
                "gamma": gamma,
                "gain": gain,
                "lowfreq_strength": target_b.new_zeros(shape1),
            },
            "noise": {
                "enabled": bool(self.factor_cfg["noise"].get("enabled", True)) and enabled["noise"],
                "read_sigma": read_sigma,
                "shot_sigma": shot_sigma,
            },
            "color": {
                "enabled": bool(self.factor_cfg["color"].get("enabled", True)) and enabled["color"],
                "wb_gain": wb_gain,
                "rgb_bias": rgb_bias,
            },
            "clipping": {
                "enabled": bool(self.factor_cfg["clipping"].get("enabled", True)) and enabled["clipping"],
                "under_threshold": under_threshold,
                "over_threshold": over_threshold,
            },
            "artifact": {
                "enabled": bool(self.factor_cfg["artifact"].get("enabled", True)) and enabled["artifact"],
                "blur_sigma": blur_sigma,
            },
        }
        if self.revision == 3:
            # A counterfactual keeps the noise draw even when its amplitude changes.
            plan["noise_seed"] = int(torch.randint(2**31, (), generator=self._generator))
        return plan

    def apply_view_intervention(
        self,
        target: torch.Tensor,
        plan: dict[str, Any],
        role: str,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Apply the exposure and degradation operations to a single view."""
        target_b, _ = self._as_batched_rgb(target)
        target_b = target_b.clamp(0.0, 1.0)
        batch, _, height, width = target_b.shape
        shape1 = (batch, 1, 1, 1)
        role = self._normalize_role(role)
        eps = target_b.new_tensor(1.0e-6)

        illum = plan["illumination"]
        x = target_b
        if illum["enabled"]:
            x = (x * illum["gain"]).clamp(0.0, 4.0)
            x = torch.pow(x.clamp_min(eps), illum["gamma"]).clamp(0.0, 1.5)

        color = plan["color"]
        if color["enabled"]:
            x = (x * color["wb_gain"] + color["rgb_bias"]).clamp_max(1.5)

        clipping = plan["clipping"]
        under_threshold, over_threshold = clipping["under_threshold"], clipping["over_threshold"]
        # Count introduced saturation, not white/black pixels already in target.
        natural_under = (x < 0.0) & (target_b > 0.0)
        natural_over = (x >= 1.0) & (target_b < 1.0)
        if clipping["enabled"]:
            luma_before_clip = rgb_to_luma(x.clamp(0.0, 1.0))
            if "quantile" in clipping:
                values = luma_before_clip.flatten(1)
                rank = math.ceil(clipping["quantile"] * values.shape[1])
                cutoff = values.float().kthvalue(rank, dim=1).values.view(shape1)
                if role == "dark":
                    under_threshold = torch.maximum(under_threshold, cutoff)
                else:
                    over_threshold = torch.minimum(over_threshold, cutoff)
            under_clip_mask = (luma_before_clip < under_threshold).to(dtype=target_b.dtype)
            over_clip_mask = (luma_before_clip > over_threshold).to(dtype=target_b.dtype)
            x = torch.where(under_clip_mask.bool(), torch.zeros_like(x), x)
            x = torch.where(over_clip_mask.bool(), torch.ones_like(x), x)
        else:
            under_clip_mask = target_b.new_zeros((batch, 1, height, width))
            over_clip_mask = target_b.new_zeros((batch, 1, height, width))
        under_clip_mask = (natural_under | (under_clip_mask.bool() & (target_b > 0.0))).float().mean(dim=1, keepdim=True)
        over_clip_mask = (natural_over | (over_clip_mask.bool() & (target_b < 1.0))).float().mean(dim=1, keepdim=True)
        x = x.clamp(0.0, 1.0)

        noise = plan["noise"]
        luma = rgb_to_luma(x)
        noise_sigma = noise["read_sigma"] + noise["shot_sigma"] * torch.sqrt((1.0 - luma).clamp_min(0.0) + 1.0e-4).mean(dim=(2, 3), keepdim=True)
        pixel_sigma = noise["read_sigma"] + noise["shot_sigma"] * torch.sqrt((1.0 - luma).clamp_min(0.0) + 1.0e-4)
        content_valid_mask = ((luma > 0.01) & (luma < 0.99) & (luma > pixel_sigma)
                              & (under_clip_mask < 1.0) & (over_clip_mask < 1.0)).to(target_b.dtype)
        if noise["enabled"]:
            noisy = x + self._randn_like(x, plan.get("noise_seed")) * pixel_sigma
            under_clip_mask = torch.maximum(under_clip_mask, ((noisy < 0) & (target_b > 0)).float().mean(1, keepdim=True))
            over_clip_mask = torch.maximum(over_clip_mask, ((noisy > 1) & (target_b < 1)).float().mean(1, keepdim=True))
            x = noisy.clamp(0.0, 1.0)
        under_clip_ratio = under_clip_mask.mean(dim=(2, 3), keepdim=True)
        over_clip_ratio = over_clip_mask.mean(dim=(2, 3), keepdim=True)

        artifact = plan["artifact"]
        artifact_strength = self._artifact_strength(artifact["blur_sigma"])
        if artifact["enabled"]:
            x = self._apply_artifact_proxy(x, artifact["blur_sigma"]).clamp(0.0, 1.0)

        tint_strength = (
            (color["wb_gain"] - 1.0).abs().mean(dim=1, keepdim=True)
            + color["rgb_bias"].abs().mean(dim=1, keepdim=True)
        ).clamp(0.0, 1.0)
        illum_severity = self._illumination_severity(role, illum["exposure_ev"], under_clip_ratio, over_clip_ratio)
        noise_scale = self.prediction_normalizers["noise"]["sigma_scale"] if self.revision == 3 else 0.15
        noise_severity = (noise_sigma / noise_scale).clamp(0.0, 1.0)
        color_severity = (tint_strength / 0.50).clamp(0.0, 1.0)
        clipping_severity = (under_clip_ratio + over_clip_ratio).clamp(0.0, 1.0)

        meta = {
            "role": role,
            "content_valid_mask": content_valid_mask.detach(),
            "factors": {
                "illumination": {
                    "enabled": bool(illum["enabled"]),
                    "exposure_ev": illum["exposure_ev"].detach(),
                    "gamma": illum["gamma"].detach(),
                    "gain": illum["gain"].detach(),
                    "lowfreq_strength": illum["lowfreq_strength"].detach(),
                    "severity": illum_severity.detach(),
                },
                "noise": {
                    "enabled": bool(noise["enabled"]),
                    "read_sigma": noise["read_sigma"].detach(),
                    "shot_sigma": noise["shot_sigma"].detach(),
                    "noise_sigma": noise_sigma.detach(),
                    "severity": noise_severity.detach(),
                },
                "color": {
                    "enabled": bool(color["enabled"]),
                    "wb_gain": color["wb_gain"].detach(),
                    "rgb_bias": color["rgb_bias"].detach(),
                    "tint_strength": tint_strength.detach(),
                    "severity": color_severity.detach(),
                },
                "clipping": {
                    "enabled": bool(clipping["enabled"]),
                    "under_threshold": under_threshold.detach(),
                    "over_threshold": over_threshold.detach(),
                    "under_clip_ratio": under_clip_ratio.detach(),
                    "over_clip_ratio": over_clip_ratio.detach(),
                    "under_clip_mask": under_clip_mask.detach(),
                    "over_clip_mask": over_clip_mask.detach(),
                    "severity": clipping_severity.detach(),
                },
                "artifact": {
                    "enabled": bool(artifact["enabled"]),
                    "blur_sigma": artifact["blur_sigma"].detach(),
                    "artifact_strength": artifact_strength.detach(),
                    "severity": artifact_strength.detach(),
                },
            },
            "summary": self.compute_view_summary(x),
        }
        for factor, normalizers in self.prediction_normalizers.items():
            meta["factors"][factor]["normalization"] = normalizers
        if self.revision == 3:
            # Estimate surviving detail before random noise can create spurious texture.
            contrast = self._local_contrast(luma)
            rendered_contrast = contrast
            if artifact["enabled"]:
                rendered_contrast = self._local_contrast(self._apply_artifact_proxy(luma, artifact["blur_sigma"]))
            has_texture = self._local_contrast(rgb_to_luma(target_b)) > 1.0 / 255
            visible = ~has_texture | (rendered_contrast > (2 * pixel_sigma).clamp_min(1.0 / 255))
            valid = content_valid_mask * visible * (under_clip_mask < 1) * (over_clip_mask < 1)
            meta["detail_valid_mask"] = valid.detach()
            severity = {
                "illumination": self._illumination_severity(role, illum["exposure_ev"], under_clip_mask, over_clip_mask),
                "noise": pixel_sigma / noise_scale,
                "color": color_severity,
                "clipping": under_clip_mask + over_clip_mask,
                "artifact": (contrast - rendered_contrast) / contrast.clamp_min(1.0 / 255),
            }
            meta["source_quality"] = {
                factor: (valid * (1 - severity[factor].clamp(0, 1))).detach() for factor in self.factor_names
            }
        return x.clamp(0.0, 1.0), meta

    @staticmethod
    def _local_contrast(luma: torch.Tensor) -> torch.Tensor:
        """Peak-to-peak luma contrast in a 3x3 neighborhood."""
        return F.max_pool2d(luma, 3, stride=1, padding=1) + F.max_pool2d(-luma, 3, stride=1, padding=1)

    def compute_view_summary(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x_b, _ = self._as_batched_rgb(x)
        x_b = x_b.clamp(0.0, 1.0)
        luma = rgb_to_luma(x_b)
        saturation = (x_b.max(dim=1, keepdim=True).values - x_b.min(dim=1, keepdim=True).values).clamp(0.0, 1.0)
        return {
            "mean_luma": luma.mean(dim=(2, 3), keepdim=True).detach(),
            "std_luma": luma.flatten(2).std(dim=2, unbiased=False).view(x_b.shape[0], 1, 1, 1).detach(),
            "dark_ratio": (luma < 0.05).to(dtype=x_b.dtype).mean(dim=(2, 3), keepdim=True).detach(),
            "bright_ratio": (luma > 0.95).to(dtype=x_b.dtype).mean(dim=(2, 3), keepdim=True).detach(),
            "saturation_mean": saturation.mean(dim=(2, 3), keepdim=True).detach(),
            "rgb_mean": x_b.mean(dim=(2, 3), keepdim=True).detach(),
        }

    def build_pair_metadata(
        self,
        dark_meta: dict[str, Any],
        bright_meta: dict[str, Any],
        pair_id: str,
        severity: str,
        pair_type: str | None = None,
        under_level: str | None = None,
        over_level: str | None = None,
        profile: str = "full_mixed",
    ) -> dict[str, Any]:
        dark_factors = dark_meta["factors"]
        bright_factors = bright_meta["factors"]
        relative = {
            "illumination_delta_ev": (
                bright_factors["illumination"]["exposure_ev"]
                - dark_factors["illumination"]["exposure_ev"]
            ).detach(),
            "noise_delta": (
                bright_factors["noise"]["noise_sigma"]
                - dark_factors["noise"]["noise_sigma"]
            ).detach(),
            "color_delta": (
                bright_factors["color"]["tint_strength"]
                - dark_factors["color"]["tint_strength"]
            ).detach(),
            "under_clip_delta": (
                dark_factors["clipping"]["under_clip_ratio"]
                - bright_factors["clipping"]["under_clip_ratio"]
            ).detach(),
            "over_clip_delta": (
                bright_factors["clipping"]["over_clip_ratio"]
                - dark_factors["clipping"]["over_clip_ratio"]
            ).detach(),
            "artifact_delta": (
                bright_factors["artifact"]["artifact_strength"]
                - dark_factors["artifact"]["artifact_strength"]
            ).detach(),
        }
        ranking_targets = {
            factor: self._ranking_target(
                dark_factors[factor]["severity"],
                bright_factors[factor]["severity"],
            )
            for factor in self.factor_names
        }
        return {
            "pair_type": pair_type or f"{severity}_under_over",
            "dark_role": "under",
            "bright_role": "over",
            "under_level": under_level or severity,
            "over_level": over_level or severity,
            "profile": profile,
            "relative": relative,
            "ranking_targets": ranking_targets,
            "joint_invalid_ratio": ((dark_meta["content_valid_mask"] <= 0) &
                                    (bright_meta["content_valid_mask"] <= 0)).float().mean((2, 3), keepdim=True).detach(),
        }

    def compute_pair_severity_score(
        self,
        pair_meta: Mapping[str, Any],
        target: torch.Tensor,
    ) -> torch.Tensor:
        target_b, _ = self._as_batched_rgb(target)
        scores: list[torch.Tensor] = []
        for view in ("dark", "bright"):
            view_meta = pair_meta.get(view)
            if not isinstance(view_meta, Mapping):
                continue
            factors = view_meta.get("factors")
            if not isinstance(factors, Mapping):
                continue
            for factor in self.factor_names:
                factor_meta = factors.get(factor)
                if not isinstance(factor_meta, Mapping):
                    continue
                severity = factor_meta.get("severity")
                if torch.is_tensor(severity):
                    scores.append(severity.to(device=target_b.device, dtype=target_b.dtype).clamp(0.0, 1.0))
        if not scores:
            return target_b.new_zeros((target_b.shape[0], 1, 1, 1))
        return torch.stack(scores, dim=0).mean(dim=0).clamp(0.0, 1.0)

    def _build_comparisons(
        self,
        pairs: list[dict[str, Any]],
        comparison_mode: str,
        max_comparisons: int,
        anchor_index: int,
    ) -> list[dict[str, Any]]:
        comparison_mode = str(comparison_mode).lower()
        num_pairs = len(pairs)
        if num_pairs < 2:
            return []
        if num_pairs == 2:
            indices = [(0, 1)]
        elif comparison_mode == "all_pairs":
            indices = [(i, j) for i in range(num_pairs) for j in range(i + 1, num_pairs)]
        elif comparison_mode == "adjacent":
            ordered = sorted(range(num_pairs), key=lambda i: pairs[i]["severity_score"].detach().float().mean().item())
            indices = [(ordered[i], ordered[i + 1]) for i in range(len(ordered) - 1)]
        elif comparison_mode == "random_pairs":
            all_pairs = [(i, j) for i in range(num_pairs) for j in range(i + 1, num_pairs)]
            indices = []
            while all_pairs and (max_comparisons <= 0 or len(indices) < max_comparisons):
                raw = int((self._rand(pairs[0]["severity_score"], (1,)) * len(all_pairs)).item())
                raw = min(raw, len(all_pairs) - 1)
                indices.append(all_pairs.pop(raw))
        else:
            indices = [(anchor_index, index) for index in range(num_pairs) if index != anchor_index]
        if max_comparisons > 0:
            indices = indices[:max_comparisons]
        if not indices:
            indices = [(0, 1)]

        comparisons = []
        for left, right in indices:
            left_score = pairs[left]["severity_score"]
            right_score = pairs[right]["severity_score"]
            comparisons.append(
                {
                    "left": int(left),
                    "right": int(right),
                    "left_pair_id": pairs[left]["pair_id"],
                    "right_pair_id": pairs[right]["pair_id"],
                    "comparison_type": comparison_mode,
                    "severity_delta": (right_score - left_score).detach(),
                }
            )
        return comparisons

    def _sample_level_pair(
        self,
        target: torch.Tensor,
        allowed_levels: tuple[str, ...],
        pair_sampling: Mapping[str, Any],
        extreme_cap: float = 1.0,
    ) -> tuple[str, str, float]:
        candidates: list[tuple[str, str, float]] = []
        for under_level in allowed_levels:
            for over_level in allowed_levels:
                key = f"{under_level}_{over_level}"
                weight = float(pair_sampling.get(key, pair_sampling.get(f"{under_level}_{over_level}_over", 1.0)))
                if weight > 0:
                    candidates.append((under_level, over_level, weight))
        if not candidates:
            level = allowed_levels[0]
            return level, level, 1.0
        weights = self._capped_weights([c[2] for c in candidates],
                                       ["extreme" in c[:2] for c in candidates], extreme_cap)
        index = self._weighted_index(target, weights)
        return candidates[index][0], candidates[index][1], weights[index] / sum(weights)

    def _sample_profile(
        self,
        target: torch.Tensor,
        allowed_profiles: tuple[str, ...],
        profile_sampling: Mapping[str, Any],
        full_mixed_cap: float = 1.0,
    ) -> tuple[str, float]:
        candidates = [
            (profile, float(profile_sampling.get(profile, 1.0)))
            for profile in allowed_profiles
            if float(profile_sampling.get(profile, 1.0)) > 0
        ]
        if not candidates:
            return allowed_profiles[0], 1.0
        weights = self._capped_weights([c[1] for c in candidates],
                                       [c[0] == "full_mixed" for c in candidates], full_mixed_cap)
        index = self._weighted_index(target, weights)
        return candidates[index][0], weights[index] / sum(weights)

    @staticmethod
    def _capped_weights(weights: list[float], marked: list[bool], cap: float) -> list[float]:
        """Limit the probability of drawing a category."""
        if not 0.0 <= cap <= 1.0 or any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("Sampling weights must be finite/nonnegative and caps in [0,1].")
        total = sum(weights)
        mass = sum(w for w, flag in zip(weights, marked) if flag)
        if total <= 0:
            raise ValueError("Sampling requires at least one positive weight.")
        probability = mass / total
        if probability <= cap:
            return weights
        if mass == total:
            raise ValueError("A probability cap below one requires at least one non-capped candidate.")
        return [w * cap / probability if flag else w * (1.0 - cap) / (1.0 - probability)
                for w, flag in zip(weights, marked)]

    def _weighted_index(self, target: torch.Tensor, weights: list[float]) -> int:
        total = float(sum(max(weight, 0.0) for weight in weights))
        if total <= 0:
            return 0
        sample = float((self._rand(target, (1,)) * total).item())
        running = 0.0
        for index, weight in enumerate(weights):
            if weight <= 0:
                continue
            running += max(float(weight), 0.0)
            if sample <= running:
                return index
        return len(weights) - 1

    @staticmethod
    def _default_set_policy() -> dict[str, Any]:
        return {
            "enabled": False,
            "schema_version": SET_SCHEMA_VERSION,
            "mode": "stochastic",
            "num_pairs": 2,
            "min_pairs": 2,
            "max_pairs": 4,
            "comparison_mode": "anchor_vs_all",
            "max_comparisons": 3,
            "anchor_policy": "least_severe",
            "controlled_probability": 0.30,
            "allowed_levels": SEVERITY_LEVELS,
            "allowed_profiles": PROFILE_NAMES,
            "pair_sampling": {
                "mild_mild": 0.20,
                "mild_medium": 0.15,
                "mild_strong": 0.12,
                "mild_extreme": 0.08,
                "medium_mild": 0.12,
                "medium_medium": 0.12,
                "medium_strong": 0.08,
                "medium_extreme": 0.04,
                "strong_mild": 0.08,
                "strong_medium": 0.06,
                "strong_strong": 0.04,
                "strong_extreme": 0.02,
                "extreme_mild": 0.04,
                "extreme_medium": 0.03,
                "extreme_strong": 0.02,
                "extreme_extreme": 0.01,
            },
            "profile_sampling": {
                "exposure_only": 0.20,
                "exposure_noise_coupled": 0.20,
                "exposure_clip_coupled": 0.20,
                "exposure_color_coupled": 0.10,
                "color_only": 0.10,
                "noise_only": 0.08,
                "clipping_only": 0.05,
                "artifact_only": 0.10,
                "full_mixed": 0.04,
                "dark_noise_color": 0.0,
                "bright_clipping_blur": 0.0,
            },
            "caps": {
                "max_extreme_pair_prob": 0.10,
                "max_full_mixed_prob": 0.08,
            },
        }

    @staticmethod
    def _default_curriculum_phases() -> dict[str, dict[str, Any]]:
        return {
            "warmup": {
                "allowed_levels": ("mild", "medium"),
                "allowed_profiles": ("exposure_only", "color_only", "noise_only", "clipping_only", "artifact_only"),
            },
            "main": {
                "allowed_levels": ("mild", "medium", "strong"),
                "allowed_profiles": (
                    "exposure_only",
                    "exposure_noise_coupled",
                    "exposure_clip_coupled",
                    "exposure_color_coupled",
                    "color_only",
                    "noise_only",
                    "clipping_only",
                    "artifact_only",
                    "full_mixed",
                ),
            },
            "late": {
                "allowed_levels": SEVERITY_LEVELS,
                "allowed_profiles": PROFILE_NAMES,
            },
        }

    @property
    def rng(self) -> torch.Generator | None:
        return self._generator

    def reset_seed(self, seed: int) -> None:
        self._generator = torch.Generator()
        self._generator.manual_seed(int(seed))

    def _ranking_target(self, dark_severity: torch.Tensor, bright_severity: torch.Tensor) -> dict[str, torch.Tensor]:
        dark = dark_severity.clamp(0.0, 1.0)
        bright = bright_severity.clamp(0.0, 1.0)
        denom = (dark + bright).clamp_min(1.0e-6)
        prefer_dark = (bright / denom).clamp(0.0, 1.0)
        prefer_bright = (dark / denom).clamp(0.0, 1.0)
        half = torch.full_like(prefer_dark, 0.5)
        neutral = (dark + bright) < 1.0e-6
        prefer_dark = torch.where(neutral, half, prefer_dark)
        prefer_bright = torch.where(neutral, half, prefer_bright)
        return {
            "prefer_dark": prefer_dark.detach(),
            "prefer_bright": prefer_bright.detach(),
            "uncertainty_target_dark": dark.detach(),
            "uncertainty_target_bright": bright.detach(),
        }

    def _illumination_severity(
        self,
        role: str,
        exposure_ev: torch.Tensor,
        under_clip_ratio: torch.Tensor,
        over_clip_ratio: torch.Tensor,
    ) -> torch.Tensor:
        scale = 4.0 if role == "dark" else 3.5
        if self.revision == 3:
            scale = self.prediction_normalizers["illumination"]["ev_scale"]
        ev, clipped = (-exposure_ev, under_clip_ratio) if role == "dark" else (exposure_ev, over_clip_ratio)
        return (torch.relu(ev) / scale + clipped).clamp(0.0, 1.0)

    def _artifact_strength(self, blur_sigma: torch.Tensor) -> torch.Tensor:
        return (blur_sigma / 1.2).clamp(0.0, 1.0)

    def _apply_artifact_proxy(self, x: torch.Tensor, blur_sigma: torch.Tensor) -> torch.Tensor:
        # Lightweight differentiable artifact proxy. For speed and stability it
        # only blends a 3x3 average blur according to normalized blur strength.
        strength = (blur_sigma / 1.2).clamp(0.0, 1.0)
        if float(strength.max().detach().cpu()) <= 1.0e-6:
            return x
        blurred = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        return x * (1.0 - strength) + blurred * strength

    def _safe_config_summary(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generator_revision": self.revision,
            "factor_names": self.factor_names,
            "set": {
                "num_pairs": self.set_cfg.get("num_pairs", 2),
                "comparison_mode": self.set_cfg.get("comparison_mode", "anchor_vs_all"),
            },
        }

    def _build_factor_config(self, user_factors: Any) -> dict[str, Any]:
        default = self._default_factor_config()
        if not isinstance(user_factors, Mapping):
            return default
        merged = default
        for factor, factor_cfg in user_factors.items():
            if factor in merged and isinstance(factor_cfg, Mapping):
                merged[factor] = merge_dict(merged[factor], dict(factor_cfg))
        return merged

    def _validate_factor_ranges(self) -> None:
        if not 0 <= float(self.safety_cfg["max_joint_invalid_ratio"]) <= 1:
            raise ValueError("max_joint_invalid_ratio must be in [0,1].")
        if not 1 <= int(self.safety_cfg["max_attempts"]) <= 8:
            raise ValueError("safety.max_attempts must be between 1 and 8.")
        def visit(value: Any, path: str) -> None:
            if isinstance(value, Mapping):
                for key, item in value.items():
                    if key.startswith("jpeg"):
                        raise ValueError(f"JPEG proxy has been removed; delete factors.{path}.{key}.")
                    visit(item, f"{path}.{key}")
            elif isinstance(value, (list, tuple)):
                if len(value) != 2:
                    raise ValueError(f"Expected [min,max] at factors.{path}.")
                low, high = map(float, value)
                if not math.isfinite(low) or not math.isfinite(high) or low > high:
                    raise ValueError(f"Invalid finite range at factors.{path}: {value}")
                key = path.rsplit(".", 1)[-1]
                if key in {"gamma", "wb_gain"} and low <= 0:
                    raise ValueError(f"factors.{path} must be positive.")
                if key in {"read_sigma", "shot_sigma", "blur_sigma"} and low < 0:
                    raise ValueError(f"factors.{path} must be nonnegative.")
                if key.endswith("threshold") and not 0 <= low <= high <= 1:
                    raise ValueError(f"factors.{path} must be in [0,1].")
                if key == "blur_sigma" and high > 1.2:
                    raise ValueError("blur_sigma is a blend control in [0,1.2], not Gaussian sigma.")
        visit(self.factor_cfg, "")

    def _prediction_normalizers(self) -> dict[str, dict[str, float]]:
        """Use the same bounds for all severity levels, including the identity setting."""
        illumination = [self.factor_cfg["illumination"][role][level]
                        for role in ("dark", "bright") for level in SEVERITY_LEVELS]
        noise = [self.factor_cfg["noise"][role][level]
                 for role in ("dark", "bright") for level in SEVERITY_LEVELS]
        colors = [self.factor_cfg["color"][level] for level in SEVERITY_LEVELS]
        gamma_min = min(0.4, *(p["gamma"][0] for p in illumination))
        return {
            "illumination": {
                "ev_scale": max(4.0, self.sice_brackets.ev_bound if self.sice_brackets else 0.0,
                                *(abs(v) for p in illumination for v in p["exposure_ev"])),
                "gamma_min": gamma_min,
                "gamma_span": max(2.0, max(p["gamma"][1] for p in illumination) - gamma_min),
            },
            "noise": {
                "read_scale": max(0.12, *(p["read_sigma"][1] for p in noise)),
                "shot_scale": max(0.12, *(p["shot_sigma"][1] for p in noise)),
                "sigma_scale": max(0.15, *(p["read_sigma"][1] + p["shot_sigma"][1] * math.sqrt(1.0001) for p in noise)),
            },
            "color": {
                "gain_scale": max(0.4, *(abs(v - 1) for p in colors for v in p["wb_gain"])),
                "bias_scale": max(0.08, *(abs(v) for p in colors for v in p["rgb_bias"])),
                "tint_scale": max(0.6, *(max(abs(v - 1) for v in p["wb_gain"]) + max(abs(v) for v in p["rgb_bias"]) for p in colors)),
            },
            "clipping": {}, "artifact": {"blur_scale": 1.2},
        }

    @staticmethod
    def _default_factor_config() -> dict[str, Any]:
        return {
            "illumination": {
                "enabled": True,
                "dark": {
                    "mild": {"exposure_ev": (-0.9, -0.3), "gamma": (1.0, 1.12)},
                    "medium": {"exposure_ev": (-1.8, -0.8), "gamma": (1.05, 1.25)},
                    "strong": {"exposure_ev": (-2.8, -1.6), "gamma": (1.1, 1.4)},
                    "extreme": {"exposure_ev": (-4.0, -2.8), "gamma": (1.15, 1.6)},
                },
                "bright": {
                    "mild": {"exposure_ev": (0.2, 0.8), "gamma": (0.9, 1.0)},
                    "medium": {"exposure_ev": (0.7, 1.5), "gamma": (0.85, 1.0)},
                    "strong": {"exposure_ev": (1.3, 2.4), "gamma": (0.8, 0.95)},
                    "extreme": {"exposure_ev": (2.2, 3.5), "gamma": (0.75, 0.9)},
                },
            },
            "noise": {
                "enabled": True,
                "coupled_to_illumination": True,
                "dark": {
                    "mild": {"read_sigma": (0.001, 0.006), "shot_sigma": (0.002, 0.008)},
                    "medium": {"read_sigma": (0.003, 0.012), "shot_sigma": (0.004, 0.016)},
                    "strong": {"read_sigma": (0.008, 0.025), "shot_sigma": (0.010, 0.035)},
                    "extreme": {"read_sigma": (0.015, 0.045), "shot_sigma": (0.020, 0.060)},
                },
                "bright": {
                    "mild": {"read_sigma": (0.000, 0.004), "shot_sigma": (0.000, 0.006)},
                    "medium": {"read_sigma": (0.001, 0.008), "shot_sigma": (0.002, 0.010)},
                    "strong": {"read_sigma": (0.003, 0.015), "shot_sigma": (0.005, 0.020)},
                    "extreme": {"read_sigma": (0.005, 0.025), "shot_sigma": (0.008, 0.035)},
                },
            },
            "color": {
                "enabled": True,
                "mild": {"wb_gain": (0.92, 1.08), "rgb_bias": (-0.015, 0.015)},
                "medium": {"wb_gain": (0.88, 1.12), "rgb_bias": (-0.025, 0.025)},
                "strong": {"wb_gain": (0.80, 1.25), "rgb_bias": (-0.040, 0.040)},
                "extreme": {"wb_gain": (0.70, 1.35), "rgb_bias": (-0.060, 0.060)},
            },
            "clipping": {
                "enabled": True,
                "dark": {
                    "mild": {"under_threshold": (0.0, 0.003), "over_threshold": (1.0, 1.0)},
                    "medium": {"under_threshold": (0.001, 0.008), "over_threshold": (1.0, 1.0)},
                    "strong": {"under_threshold": (0.003, 0.020), "over_threshold": (1.0, 1.0)},
                    "extreme": {"under_threshold": (0.005, 0.035), "over_threshold": (1.0, 1.0)},
                },
                "bright": {
                    "mild": {"under_threshold": (0.0, 0.0), "over_threshold": (0.990, 1.0)},
                    "medium": {"under_threshold": (0.0, 0.0), "over_threshold": (0.980, 0.995)},
                    "strong": {"under_threshold": (0.0, 0.0), "over_threshold": (0.960, 0.990)},
                    "extreme": {"under_threshold": (0.0, 0.0), "over_threshold": (0.930, 0.980)},
                },
            },
            "artifact": {
                "enabled": True,
                "mild": {"blur_sigma": (0.0, 0.15)},
                "medium": {"blur_sigma": (0.1, 0.35)},
                "strong": {"blur_sigma": (0.25, 0.65)},
                "extreme": {"blur_sigma": (0.50, 0.95)},
            },
        }

    def _uniform(self, ref: torch.Tensor, shape: tuple[int, ...], value_range: Any) -> torch.Tensor:
        low, high = self._read_numeric_range(value_range)
        return low + (high - low) * self._rand(ref, shape)

    def _rand(self, ref: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        if self._generator is not None:
            value = torch.rand(shape, generator=self._generator, dtype=torch.float32)
            return value.to(device=ref.device, dtype=ref.dtype)
        return torch.rand(shape, device=ref.device, dtype=ref.dtype)

    def _randn_like(self, ref: torch.Tensor, seed: int | None = None) -> torch.Tensor:
        generator = self._generator if seed is None else torch.Generator().manual_seed(seed)
        if generator is not None:
            value = torch.randn(ref.shape, generator=generator, dtype=torch.float32)
            return value.to(device=ref.device, dtype=ref.dtype)
        return torch.randn_like(ref)

    @staticmethod
    def _read_numeric_range(value: Any) -> tuple[float, float]:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"Expected numeric range [min,max], got {value!r}.")
        low, high = float(value[0]), float(value[1])
        if high < low:
            raise ValueError(f"Invalid numeric range [{low}, {high}].")
        return low, high

    @staticmethod
    def _normalize_role(role: str) -> str:
        role = str(role).lower()
        if role == "under":
            role = "dark"
        if role == "over":
            role = "bright"
        if role not in {"dark", "bright"}:
            raise ValueError(f"role must be 'dark'/'bright', got {role!r}.")
        return role

    @staticmethod
    def _normalize_severity(severity: str) -> str:
        severity = str(severity).lower()
        if severity == "random":
            return "medium"
        if severity not in set(SEVERITY_LEVELS):
            raise ValueError(f"severity must be mild/medium/strong/extreme/random, got {severity!r}.")
        return severity

    @staticmethod
    def _normalize_profile(profile: str) -> str:
        profile = str(profile).strip().lower()
        aliases = {
            "under_only_probe": "exposure_only",
            "over_only_probe": "exposure_only",
            "noise_only_probe": "noise_only",
            "color_only_probe": "color_only",
            "clipping_only_probe": "clipping_only",
            "artifact_only_probe": "artifact_only",
            "full": "full_mixed",
            "mixed": "full_mixed",
        }
        profile = aliases.get(profile, profile)
        if profile not in PROFILE_FACTORS:
            raise ValueError(f"Unknown counterfactual profile {profile!r}.")
        return profile

    @staticmethod
    def _as_batched_rgb(target: torch.Tensor) -> tuple[torch.Tensor, bool]:
        if not isinstance(target, torch.Tensor):
            raise TypeError("target must be a torch.Tensor.")
        if target.ndim == 3:
            if target.shape[0] != 3:
                raise ValueError(f"Expected [3,H,W], got {tuple(target.shape)}.")
            return target.unsqueeze(0), True
        if target.ndim == 4 and target.shape[1] == 3:
            return target, False
        raise ValueError(f"target must have shape [B,3,H,W] or [3,H,W], got {tuple(target.shape)}.")

    __call__ = generate_counterfactual_set
