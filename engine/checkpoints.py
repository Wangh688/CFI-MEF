"""Save inference weights after each epoch and training state for resumption."""

from __future__ import annotations

from pathlib import Path

import torch

from engine.runtime import TrainingRun, log_message
from models import Fusion
from utils.checkpoint_compat import (
    atomic_save_checkpoint,
    load_optimizer_state,
    model_weights,
    restore_rng_state,
    training_state,
)


def load_checkpoint(
    path: Path,
    model: Fusion,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler | None,
    intervention_rng: torch.Generator | None = None,
) -> tuple[int, int]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "optimizer" not in checkpoint:
        raise ValueError("Resuming training requires latest.pt with its optimizer state.")
    model.load_state_dict(model_weights(checkpoint), strict=True)
    load_optimizer_state(model, optimizer, checkpoint["optimizer"])
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    if checkpoint.get("rng_state") is not None:
        restore_rng_state(checkpoint["rng_state"], intervention_rng)
    return int(checkpoint["epoch"]) + 1, int(checkpoint.get("global_step", 0))


def load_pretrained_weights(
    path: Path,
    model: torch.nn.Module,
    log_file: Path | None = None,
) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(model_weights(checkpoint), strict=True)
    log_message(f"Loaded pretrained checkpoint: {path}", log_file)


def save_epoch(run: TrainingRun, epoch: int) -> None:
    directory = run.paths.checkpoints
    payload = training_state(run.model, run.optimizer, run.scaler, epoch, run.global_step, run.cfg, run.intervention_rng)
    weights = {"model": payload["model"], "config": {"model": run.cfg["model"]}}
    atomic_save_checkpoint(directory / f"epoch_{epoch:04d}.pt", weights)
    atomic_save_checkpoint(directory / "latest.pt", payload)
