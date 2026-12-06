from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

import torch

from data.counterfactual_metadata import detach_metadata_to_cpu
from losses.causal_losses import normalize_model_output
from utils import image_grid
from utils.file_io import write_json

make_horizontal_grid = partial(image_grid.make_horizontal_grid, channels="features")


def save_intervention_samples(
    cf_set: Mapping[str, Any],
    outputs: list[dict[str, Any]],
    output_dir: str | Path,
    step: int = 0,
    num_samples: int = 4,
    prefix: str = "step",
    max_pairs_to_visualize: int = 4,
) -> None:
    """Save canonical counterfactual-set images and compact metadata."""
    pairs = cf_set.get("pairs")
    if int(cf_set.get("schema_version", 0)) != 3 or not isinstance(pairs, list):
        raise ValueError("Causal visualization requires a schema-v3 counterfactual set.")
    normalized_outputs = [normalize_model_output(output) for output in outputs]
    if len(normalized_outputs) != len(pairs):
        raise ValueError(
            f"Expected one model output per pair, got {len(normalized_outputs)} outputs "
            f"for {len(pairs)} pairs."
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    write_json(
        output_path / f"{prefix}_{step:06d}_counterfactual_set_metadata.json",
        detach_metadata_to_cpu(cf_set.get("meta", {})), ensure_ascii=False,
    )

    target = cf_set.get("target")
    if not torch.is_tensor(target):
        raise TypeError("Counterfactual set must include tensor key 'target'.")
    target = target.detach().clamp(0.0, 1.0)
    count = min(int(num_samples), int(target.shape[0]))
    pair_count = min(len(pairs), max(1, int(max_pairs_to_visualize)))

    stem = f"{prefix}_{step:06d}"
    predictions = [out["y_pred"][:count].detach().clamp(0, 1) for out in normalized_outputs[:pair_count]]
    for index in range(count):
        images = [target[index]]
        for pair_index, (pair, batch_pred) in enumerate(zip(pairs, predictions)):
            dark, bright = pair["x_dark"][index], pair["x_bright"][index]
            pred = batch_pred[index]
            error = (pred - target[index]).abs().mean(dim=0, keepdim=True)
            images.extend((dark.detach().clamp(0, 1), bright.detach().clamp(0, 1), pred, error))
            pair_id = _safe_name(str(pair.get("pair_id", f"pair{pair_index}")))
            kind = _safe_name(str(pair.get("pair_type", "pair")))
            profile = _safe_name(str(pair.get("profile", "profile")))
            make_horizontal_grid([dark, bright, pred, target[index]]).save(
                output_path / f"{stem}_{index:03d}_{pair_id}_{kind}_{profile}.png"
            )
        make_horizontal_grid(images).save(output_path / f"{stem}_cfset_{index:03d}.png")


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in value)[:96]
