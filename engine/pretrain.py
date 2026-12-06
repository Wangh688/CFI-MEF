"""Natural-image pretraining with degradations generated per counterfactual set."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader

from data import (
    CounterfactualInterventionGenerator,
    NormalImageDataset,
    summarize_counterfactual_metadata_numeric,
)
from data.counterfactual_metadata import numeric_summary_fields
from engine.checkpoints import load_checkpoint, save_epoch
from engine.runtime import (
    EpochAverages,
    RunPaths,
    TrainingMetrics,
    TrainingRun,
    initialize_device,
    make_optimizer,
    make_scaler,
    resolve_project_path,
)
from losses.causal_losses import CausalMEFLoss
from models import Fusion
from models.factory import build_fusion
from utils import get_by_dotted_key
from utils.samples import save_intervention_samples
from engine.counterfactual import (
    SET_METRIC_KEYS,
    compute_counterfactual_set_loss,
    forward_counterfactual_pairs,
)


def build_dataset(cfg: dict[str, Any]) -> NormalImageDataset:
    data_cfg = cfg["data"]
    transform_cfg = cfg["transform"]
    return NormalImageDataset(
        root_dir=resolve_project_path(data_cfg.get("normal_root"), expand_user=False),
        manifest_path=resolve_project_path(data_cfg.get("normal_manifest"), expand_user=False),
        image_glob=str(data_cfg.get("image_glob", "**/*.*")),
        mode=str(transform_cfg.get("mode", "train")),
        crop_size=transform_cfg.get("crop_size"),
        resize_to=transform_cfg.get("resize_to"),
        hflip=bool(transform_cfg.get("hflip", True)),
        rot90=bool(transform_cfg.get("rot90", False)),
    )


def is_causal_enabled(cfg: dict[str, Any]) -> bool:
    return bool(get_by_dotted_key(cfg, "causal.enabled", False))


def build_causal_generator(cfg: dict[str, Any]) -> CounterfactualInterventionGenerator:
    causal_cfg = dict(cfg.get("causal", {}))
    causal_cfg.setdefault("seed", get_by_dotted_key(cfg, "runtime.seed", None))
    return CounterfactualInterventionGenerator(causal_cfg)


def build_model(cfg: dict[str, Any], device: torch.device) -> Fusion:
    return build_fusion(cfg["model"], profile="pretrain").to(device)


def build_criterion(cfg):
    return CausalMEFLoss(cfg, stage="pretrain")


@dataclass
class PretrainObjective:
    criterion: CausalMEFLoss
    generator: CounterfactualInterventionGenerator
    return_aux: bool
    comparison_mode: str
    max_comparisons: int

    @classmethod
    def from_config(cls, cfg, device):
        criterion = build_criterion(cfg).to(device)
        auxiliary = (criterion.use_content_invariance, criterion.use_factor_reliability,
                     criterion.use_factor_rank, criterion.use_factor_prediction)
        setting = cfg["causal"].get("set", {})
        return cls(criterion, build_causal_generator(cfg), cfg["model"].get("return_aux", True) or any(auxiliary),
                   setting.get("comparison_mode", "anchor_vs_all"), int(setting.get("max_comparisons", 3)))

    def generate(self, target, run, epoch, mode, *, step=None):
        return self.generator.generate_counterfactual_set(
            target, epoch=epoch, global_step=run.global_step if step is None else step,
            total_epochs=int(run.cfg["train"]["epochs"]), mode=mode,
        )

    def compute_loss(self, model, exposures, target):
        loss, terms, outputs, _ = compute_counterfactual_set_loss(
            model, exposures, target, self.criterion, self.return_aux,
            comparison_mode=self.comparison_mode, max_comparisons=self.max_comparisons,
        )
        return loss, terms, outputs


def pretraining_metrics(cfg, paths, criterion=None):
    if criterion is None:
        criterion = build_criterion(cfg)
    detailed = cfg.get("logging", {}).get("detailed_losses", False)
    keys = criterion.loss_keys if detailed else criterion.group_loss_keys
    unweighted = {"loss_total", "loss_content_inv_global", "loss_content_inv_spatial"}
    weighted = tuple(
        "weighted_" + key.removeprefix("loss_")
        for key in keys
        if key.startswith("loss_") and key not in unweighted
    )
    metadata = numeric_summary_fields() if cfg.get("causal", {}).get("log_metadata", False) else ()
    previous_columns = {
        "loss_total": ("loss_total", "paper_loss_pre"),
        "group_reconstruction": ("paper_loss_rec",),
        "group_invariance": ("paper_loss_inv",),
        "group_factor_supervision": ("paper_loss_causal",),
        "group_factor_prediction": ("paper_loss_fac",),
        "group_reliability": ("paper_loss_rel",),
    }
    return TrainingMetrics(paths, (*keys, *SET_METRIC_KEYS), (*weighted, *metadata),
                           previous_columns=previous_columns)


def _loss_summary(row, detailed, prefix=""):
    if detailed:
        names = (key for key in row if key.startswith("loss_") and key not in {
            "loss_content_inv_global", "loss_content_inv_spatial"
        })
        labels = {"total": "loss", "factor_reliability": "factor_rel", "factor_prediction": "factor_pred"}
        terms = ((labels.get(key[5:], key[5:]), key) for key in names)
    else:
        terms = ((key.removeprefix("group_"), key) for key in CausalMEFLoss.group_loss_keys)
    return " ".join(f"{prefix}{label}={row[key]:.6f}" for label, key in terms if key in row)


def write_samples(run, exposures, outputs, step, prefix, directory=None):
    options = run.cfg["sample"]
    save_intervention_samples(
        exposures, outputs, directory or run.paths.samples, step=step, prefix=prefix,
        num_samples=int(options["num_samples"]), max_pairs_to_visualize=int(options.get("max_pairs_to_visualize", 4)),
    )


@torch.no_grad()
def save_epoch_samples(run: TrainingRun, loader, epoch: int, objective: PretrainObjective):
    interval = int(run.cfg["train"]["sample_interval"])
    if interval <= 0 or epoch % interval:
        return
    target = next(iter(loader))["target"][:int(run.cfg["sample"]["num_samples"])].to(run.device, non_blocking=True)
    was_training = run.model.training
    run.model.eval()
    try:
        exposures = objective.generate(target, run, epoch, "debug")
        outputs = forward_counterfactual_pairs(run.model, exposures, return_aux=objective.return_aux)
        write_samples(run, exposures, outputs, epoch, "epoch")
    finally:
        run.model.train(was_training)


def train_one_epoch(
    run: TrainingRun, loader, epoch: int, objective: PretrainObjective, metrics: TrainingMetrics
):
    started = time.perf_counter()
    cfg = run.cfg
    model = run.model
    model.train()
    averages = EpochAverages(metrics.averages)
    interval = int(cfg["train"]["log_interval"])
    detailed = bool(cfg.get("logging", {}).get("detailed_losses", False))
    for batch in loader:
        target = batch["target"].to(run.device, non_blocking=True)
        cf = objective.generate(target, run, epoch, "train")
        run.optimizer.zero_grad(set_to_none=True)
        with run.autocast():
            loss, losses, _ = objective.compute_loss(model, cf, target)
        run.update(loss)
        values = {
            key: losses[key].detach().item() if key in losses else 0.0 for key in metrics.averages
        }
        averages.add(values)
        if run.global_step % interval == 0:
            extra = {
                key: val.detach().item()
                for key, val in losses.items()
                if key.startswith("weighted_") and key in metrics.fields
            }
            if cfg["causal"].get("log_metadata", False) and "meta" in cf:
                extra.update(summarize_counterfactual_metadata_numeric(cf["meta"]))
            run.log(
                f"epoch={epoch} step={run.global_step} {_loss_summary(values, detailed)} "
                f"pairs={values['set_num_pairs']:.0f} comps={values['set_num_comparisons']:.0f} "
                f"sev_avg={values['set_avg_severity']:.3f} sev_max={values['set_max_severity']:.3f} lr={run.optimizer.param_groups[0]['lr']:.6e}"
            )
            metrics.write(run, "step", epoch, started, {**values, **extra})
    means = averages.means()
    run.log(
        f"Epoch {epoch} finished. {_loss_summary(means, detailed, 'avg_')} "
        f"avg_pairs={means['set_num_pairs']:.2f} avg_comps={means['set_num_comparisons']:.2f} avg_sev={means['set_avg_severity']:.3f}"
    )
    metrics.write(run, "epoch", epoch, started, means)


def run_pretraining(cfg: dict[str, Any], args: argparse.Namespace, *, model: Fusion | None = None) -> None:
    if not is_causal_enabled(cfg):
        raise ValueError("Causal intervention pretraining requires causal.enabled: true.")
    if model is None:
        device = initialize_device(cfg, stage="pretrain")
        model = build_model(cfg, device)
    else:
        device = next(model.parameters()).device
    dataset = build_dataset(cfg)
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["train"].get("batch_size", 8)),
        shuffle=True,
        num_workers=int(cfg.get("runtime", {}).get("num_workers", 0)),
        pin_memory=bool(cfg.get("runtime", {}).get("pin_memory", False)),
        drop_last=False,
    )
    paths = RunPaths.prepare(cfg, "pretrain")
    options = cfg.setdefault("optim", {})
    options.setdefault("lr", cfg["train"].get("lr", 1e-4))
    objective = PretrainObjective.from_config(cfg, device)
    optimizer = make_optimizer(model.parameters(), options)
    run = TrainingRun(cfg, paths, device, model, optimizer, make_scaler(cfg, device),
                      intervention_rng=objective.generator.rng)
    start = 1
    if args.resume is not None:
        path = resolve_project_path(args.resume, expand_user=False)
        if path is None or not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        start, run.global_step = load_checkpoint(
            path, model, optimizer, run.scaler, run.intervention_rng
        )
        run.log(f"Restored pretraining epoch {start - 1}, step {run.global_step} from {path}")
    metrics = pretraining_metrics(cfg, paths, objective.criterion)
    run.log(
        f"Started causal intervention pretraining at {time.strftime('%Y-%m-%d %H:%M:%S')} on {device}"
    )
    run.log(
        f"Normal images: {len(dataset)}. Trainable params: {model.count_parameters() / 1e6:.2f}M"
    )
    run.log(f"Metrics CSV: {metrics.path}")
    epochs = int(cfg["train"]["epochs"])
    if epochs < 1 or start - 1 > epochs:
        raise ValueError(f"Cannot finish pretraining at epoch {epochs} from completed epoch {start - 1}.")
    for epoch in range(start, epochs + 1):
        train_one_epoch(run, loader, epoch, objective, metrics)
        save_epoch_samples(run, loader, epoch, objective)
        save_epoch(run, epoch)
    run.log(
        f"Causal intervention pretraining finished. Samples: {paths.samples}. Checkpoints: {paths.checkpoints}"
    )
