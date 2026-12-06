"""Shared paths, logging and optimizer updates for the two training stages."""

from __future__ import annotations

import argparse
import random
import time
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from utils.config import get_by_dotted_key, load_config
from utils.csv_metrics import append_metrics_csv, metrics_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_project_path(path: str | Path | None, *, expand_user: bool = True) -> Path | None:
    if path is None:
        return None
    path = Path(path).expanduser() if expand_user else Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def resolve_device(device_name: str, *, fallback_indexed_cuda: bool = True) -> torch.device:
    requested_cuda = (
        device_name.startswith("cuda") if fallback_indexed_cuda else device_name == "cuda"
    )
    if requested_cuda and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False


def build_parser(stage: str) -> argparse.ArgumentParser:
    pretrain = stage == "pretrain"
    parser = argparse.ArgumentParser(
        description=(
            "Causally pretrain CFI-MEF on natural reference images."
            if pretrain
            else "Train CFI-MEF with optional causal pretraining followed by paired supervision."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs") / ("pretrain.yaml" if pretrain else "train.yaml"),
    )
    parser.add_argument("--resume", type=Path, help="Resume this stage (supervised fine-tuning for train).")
    parser.add_argument("--device")
    parser.add_argument("--data-root", type=Path, help="SICE directory containing the split CSVs and image paths.")
    parser.add_argument("--epochs", type=int, help="Number of epochs for this stage (fine-tuning for train).")
    parser.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int)
    parser.add_argument("--lr", type=float)
    if not pretrain:
        parser.add_argument("--pretrained", type=Path, help="Start fine-tuning from these weights.")
        parser.add_argument("--resume-pretrain", type=Path, help="Resume pretraining, then run fine-tuning.")
        parser.add_argument("--pretrain-epochs", type=int, help="Override the pretraining epoch count.")
    return parser


def set_data_root(cfg, root):
    if root is None:
        return
    root = root.expanduser().resolve()
    data = cfg["data"]
    if "normal_root" in data:
        data["normal_root"] = str(root)
    for key in ("normal_manifest", "train_manifest"):
        if data.get(key):
            data[key] = str(root / Path(data[key]).name)


def apply_cli_overrides(
    cfg: dict[str, Any], args: argparse.Namespace, *, stage: str
) -> dict[str, Any]:
    for attr, section, option in (
        ("device", "runtime", "device"),
        ("epochs", "train", "epochs"),
        ("batch_size", "train" if stage == "pretrain" else "loader", "batch_size"),
        ("lr", "optim", "lr"),
    ):
        value = getattr(args, attr)
        if value is not None:
            cfg[section][option] = value
    set_data_root(cfg, getattr(args, "data_root", None))
    return cfg


def load_run_config(args: argparse.Namespace, stage: str) -> dict[str, Any]:
    path = resolve_project_path(args.config, expand_user=stage != "pretrain")
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    return apply_cli_overrides(load_config(path), args, stage=stage)


def save_config_copy(cfg: dict[str, Any], output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "config_used.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False, allow_unicode=True)


def log_message(message: str, log_file: Path | None = None) -> None:
    print(message)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")


@dataclass(frozen=True)
class RunPaths:
    root: Path
    checkpoints: Path
    samples: Path
    log: Path

    @classmethod
    def prepare(cls, cfg: dict[str, Any], stage: str) -> RunPaths:
        output = cfg["output"]

        def directory(key: str) -> Path:
            value = resolve_project_path(output[key], expand_user=stage != "pretrain")
            if value is None:
                raise ValueError(f"Missing output.{key}")
            return value

        root = directory("root_dir")
        checkpoints = directory("checkpoint_dir")
        samples = directory("sample_dir") if output.get("sample_dir") else root / "samples"
        logs = directory("log_dir")
        for path in (checkpoints, logs):
            path.mkdir(parents=True, exist_ok=True)
        save_config_copy(cfg, root)
        return cls(root, checkpoints, samples, logs / f"{stage}.log")


class EpochAverages:
    def __init__(self, fields: Iterable[str]):
        self.totals = dict.fromkeys(fields, 0.0)
        self.batches = 0

    def add(self, values: Mapping[str, float]) -> None:
        for field in self.totals:
            self.totals[field] += values[field]
        self.batches += 1

    def means(self) -> dict[str, float]:
        count = max(self.batches, 1)
        return {key: value / count for key, value in self.totals.items()}


@dataclass
class TrainingRun:
    cfg: dict[str, Any]
    paths: RunPaths
    device: torch.device
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scaler: Any
    global_step: int = 0
    intervention_rng: torch.Generator | None = None

    def autocast(self):
        return torch.amp.autocast("cuda") if self.scaler is not None else nullcontext()

    def update(self, loss: torch.Tensor) -> None:
        clip = float(self.cfg["train"]["grad_clip"])
        if self.scaler is None:
            loss.backward()
        else:
            self.scaler.scale(loss).backward()
            if clip > 0:
                self.scaler.unscale_(self.optimizer)
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
        if self.scaler is None:
            self.optimizer.step()
        else:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        self.global_step += 1

    def log(self, message: str) -> None:
        log_message(message, self.paths.log)


def make_optimizer(parameters, options):
    return torch.optim.AdamW(parameters, lr=float(options["lr"]), weight_decay=float(options.get("weight_decay", 0)),
                             betas=tuple(float(value) for value in options.get("betas", (0.9, 0.999))))


def make_scaler(cfg: dict[str, Any], device: torch.device):
    enabled = bool(get_by_dotted_key(cfg, "train.use_amp", True)) and device.type == "cuda"
    if not enabled:
        return None
    return torch.amp.GradScaler("cuda", init_scale=float(cfg["train"].get("amp_init_scale", 128)))


def initialize_device(cfg: dict[str, Any], *, stage: str) -> torch.device:
    runtime = cfg.get("runtime", {})
    set_seed(int(runtime.get("seed", 42)), bool(runtime.get("deterministic", False)))
    return resolve_device(
        str(runtime.get("device", "cuda")), fallback_indexed_cuda=stage != "pretrain"
    )


class TrainingMetrics:
    """Use the same loss columns for step and epoch records."""

    def __init__(
        self, paths: RunPaths, averages: Sequence[str], extras: Sequence[str], *,
        previous_columns: Mapping[str, tuple[str, ...]] | None = None,
    ):
        self.averages = tuple(averages)
        self.fields = tuple(
            dict.fromkeys(
                ("type", "epoch", "global_step", *averages, *extras, "lr", "elapsed_sec")
            )
        )
        base = paths.log.with_name("metrics.csv")
        self.path = metrics_path(base, self.fields)
        self._previous_columns = {}
        if previous_columns and self.path != base and not self.path.exists():
            old_fields = tuple(col for key in self.fields for col in previous_columns.get(key, (key,)))
            old_path = metrics_path(base, old_fields)
            if old_path.is_file():
                self.path, self.fields = old_path, old_fields
                self._previous_columns = previous_columns

    def write(
        self, run: TrainingRun, kind: str, epoch: int, started: float, values: Mapping[str, Any]
    ) -> None:
        row = {
            "type": kind,
            "epoch": epoch,
            "global_step": run.global_step,
            **values,
            "lr": run.optimizer.param_groups[0]["lr"],
            "elapsed_sec": time.perf_counter() - started,
        }
        if self._previous_columns:
            row = {col: value for key, value in row.items() for col in self._previous_columns.get(key, (key,))}
        append_metrics_csv(self.path, row, fields=self.fields)
