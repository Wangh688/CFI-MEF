"""Paired data loading, model construction and fine-tuning optimizer groups."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from data import PairExposureDataset, build_pair_transform
from engine.runtime import make_optimizer
from models import Fusion
from models.factory import build_fusion


def build_model(cfg: dict[str, Any], device: torch.device) -> Fusion:
    model_cfg = cfg["model"]
    name = str(model_cfg.get("name", "fusion")).lower()
    if name != "fusion":
        raise ValueError(f"Unsupported model.name={name!r}. Supported model is 'fusion'.")
    return build_fusion(model_cfg, profile="finetune").to(device)


def build_loader(
    manifest: Path,
    transform_cfg: dict[str, Any],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    require_target: bool,
    include_scene_stats: bool = False,
    align_exposures: bool = True,
) -> DataLoader:
    transform = build_pair_transform(**transform_cfg)
    dataset = PairExposureDataset(
        manifest_csv=manifest,
        transform=transform,
        require_target=require_target,
        include_scene_stats=include_scene_stats,
        align_exposures=align_exposures,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=align_exposures and num_workers > 0,
        drop_last=False,
    )


def set_decoder_trainable_state(model: Fusion, cfg: dict[str, Any], epoch: int) -> str:
    model_cfg = cfg["model"]
    train_cfg = cfg.get("train", {})
    freeze_all = bool(model_cfg.get("freeze_backbone_for_decoder", False))
    freeze_epochs = int(train_cfg.get("freeze_backbone_epochs", 0))
    unfreeze_after = bool(train_cfg.get("unfreeze_after_decoder_warmup", False))
    freeze_backbone = freeze_all or (
        unfreeze_after and freeze_epochs > 0 and epoch <= freeze_epochs
    )

    model.requires_grad_(True)
    if freeze_backbone:
        model.backbone.requires_grad_(False)
        return "decoder_only"
    return "all"


def apply_trainable_policy(model: torch.nn.Module, cfg: dict[str, Any]) -> str:
    if isinstance(model, Fusion):
        return set_decoder_trainable_state(model, cfg, epoch=1)
    return "all"


def build_optimizer_for_model(
    model: torch.nn.Module, cfg: dict[str, Any]
) -> torch.optim.Optimizer:
    options = cfg["optim"]
    staged_unfreeze = cfg.get("train", {}).get("unfreeze_after_decoder_warmup", False)
    if not (isinstance(model, Fusion) and staged_unfreeze and not cfg["model"].get("freeze_backbone_for_decoder")):
        return make_optimizer((p for p in model.parameters() if p.requires_grad), options)

    # Keep frozen backbone parameters in AdamW so the same optimizer can unfreeze them.
    rates = {
        "backbone": float(options.get("backbone_lr", options["lr"])),
        "decoder": float(options.get("decoder_lr", options["lr"])),
        "head": float(options.get("head_lr", options.get("decoder_lr", options["lr"]))),
    }
    groups = {name: [] for name in rates}
    for name, param in model.named_parameters():
        prefix = name.partition(".")[0]
        if prefix in ("backbone", "decoder"):
            groups[prefix].append(param)
        elif param.requires_grad:
            groups["head"].append(param)
    return make_optimizer([{"params": params, "lr": rates[name]} for name, params in groups.items() if params], options)
