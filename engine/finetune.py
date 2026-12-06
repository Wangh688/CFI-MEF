"""Fine-tune the pretrained network on real SICE exposure pairs."""

from __future__ import annotations

import argparse
import time
from typing import Any

import torch

from engine.checkpoints import load_checkpoint, load_pretrained_weights, save_epoch
from engine.runtime import (
    EpochAverages,
    RunPaths,
    TrainingMetrics,
    TrainingRun,
    initialize_device,
    log_message,
    make_scaler,
    resolve_project_path,
)
from engine.supervised import (
    apply_trainable_policy,
    build_loader,
    build_model,
    build_optimizer_for_model,
    set_decoder_trainable_state,
)
from losses.supervised import SupervisedLoss
from models import Fusion


def restore_training(run: TrainingRun, args: argparse.Namespace) -> int:
    if args.resume is not None:
        if args.pretrained is not None:
            run.log("--resume was provided, so --pretrained is ignored.")
        path = resolve_project_path(args.resume)
        if path is None or not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        epoch, run.global_step = load_checkpoint(
            path, run.model, run.optimizer, run.scaler, run.intervention_rng
        )
        run.log(f"Restored supervised epoch {epoch - 1}, step {run.global_step} from {path}")
        if not run.cfg["train"].get("reset_epoch_on_resume", False):
            return epoch
        run.global_step = 0
    elif args.pretrained is not None:
        path = resolve_project_path(args.pretrained)
        if path is None or not path.is_file():
            raise FileNotFoundError(f"Pretrained checkpoint not found: {path}")
        load_pretrained_weights(path, run.model, run.paths.log)
    return 1


def train_one_epoch(
    run: TrainingRun, loader, epoch: int, objective: SupervisedLoss, metrics: TrainingMetrics
):
    started = time.perf_counter()
    averages = EpochAverages(metrics.averages)
    interval = int(run.cfg["train"]["log_interval"])
    for batch in loader:
        dark = batch["x_dark"].to(run.device, non_blocking=True)
        bright = batch["x_bright"].to(run.device, non_blocking=True)
        target = batch["target"]
        if not torch.is_tensor(target):
            raise ValueError("Training requires batch['target'] to be a tensor.")
        target = target.to(run.device, non_blocking=True)
        scene_stats = batch.get("scene_stats")
        if scene_stats is not None:
            scene_stats = scene_stats.to(run.device, non_blocking=True)
        run.optimizer.zero_grad(set_to_none=True)
        with run.autocast():
            out = run.model(dark, bright, scene_stats=scene_stats, predict_factors=False)
            losses = objective(out["y_pred"], target)
            total = losses["loss_total"]
        run.update(total)
        values = {
            "loss": total.detach().item(),
            **{"loss_" + k: losses["loss_" + k].detach().item() for k in objective.components},
        }
        averages.add(values)
        if run.global_step % interval == 0:
            summary = " ".join(f"{key}={value:.6f}" for key, value in values.items())
            run.log(
                f"epoch={epoch} step={run.global_step} {summary} lr={run.optimizer.param_groups[0]['lr']:.6e}"
            )
            metrics.write(
                run,
                "step",
                epoch,
                started,
                {
                    **values,
                    **{k: v.detach().item() for k, v in losses.items() if k.startswith("weighted_")},
                },
            )
    means = averages.means()
    message = f"Epoch {epoch} finished. avg_loss={means['loss']:.6f}"
    run.log(message)
    metrics.write(run, "epoch", epoch, started, means)


def run_finetuning(cfg: dict[str, Any], args: argparse.Namespace, *, model: Fusion | None = None) -> None:
    device = initialize_device(cfg, stage="train")
    train_loader = build_loader(
        manifest=resolve_project_path(cfg["data"]["train_manifest"]),
        transform_cfg=cfg["transform"]["train"],
        batch_size=int(cfg["loader"]["batch_size"]),
        shuffle=bool(cfg["loader"]["shuffle"]),
        num_workers=int(cfg["runtime"]["num_workers"]),
        pin_memory=bool(cfg["runtime"]["pin_memory"]),
        require_target=True,
        include_scene_stats=bool(cfg["model"].get("use_scene_exposure")),
        align_exposures=bool(cfg["data"].get("align_training_exposures", True)),
    )
    paths = RunPaths.prepare(cfg, "train")
    if model is None:
        model = build_model(cfg, device)
    else:
        model = model.to(device)
        log_message("Starting supervised fine-tuning with the final pretraining weights.", paths.log)
    objective = SupervisedLoss(cfg["loss"]["components"]).to(device)
    trainable = apply_trainable_policy(model, cfg)
    run = TrainingRun(
        cfg, paths, device, model, build_optimizer_for_model(model, cfg), make_scaler(cfg, device),
    )
    start = restore_training(run, args)
    metrics = TrainingMetrics(paths, ("loss", *("loss_" + k for k in objective.components)),
                              tuple("weighted_" + k for k in objective.components))
    run.log(f"Started training at {time.strftime('%Y-%m-%d %H:%M:%S')} on {device}")
    run.log(f"Train samples: {len(train_loader.dataset)}")
    run.log(f"Trainable params: {model.count_parameters() / 1e6:.2f}M; policy: {trainable}")
    run.log(f"Metrics CSV: {metrics.path}")
    for epoch in range(start, int(cfg["train"]["epochs"]) + 1):
        model.train()
        epoch_policy = set_decoder_trainable_state(model, cfg, epoch)
        if epoch_policy != trainable:
            trainable = epoch_policy
            run.log(f"Epoch {epoch} trainable policy: {trainable}")
        train_one_epoch(run, train_loader, epoch, objective, metrics)
        run.optimizer.zero_grad(set_to_none=True)
        save_epoch(run, epoch)
    run.log(f"Training finished. Checkpoints: {paths.checkpoints}")
