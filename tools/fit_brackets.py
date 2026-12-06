"""Fit paired display-domain exposure curves to the SICE training split."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RGB_WEIGHTS = np.array([0.299, 0.587, 0.114])
LEVELS = np.arange(256) / 255.0
QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]


def histogram(path):
    with Image.open(path) as image:
        image.draft("RGB", (128, 128))
        image.thumbnail((192, 192), Image.Resampling.BOX)
        counts = np.asarray(image.convert("RGB").histogram()).reshape(3, 256)
    return RGB_WEIGHTS @ counts / counts[0].sum()


def quantiles(hist):
    return LEVELS[np.searchsorted(hist.cumsum(), QUANTILES)]


def fit_pair(reference, dark, bright):
    """Match both mean brightnesses; choose one shared gamma by tonal quantiles."""
    means = np.array([dark @ LEVELS, bright @ LEVELS])
    observed = np.stack([quantiles(dark), quantiles(bright)])
    source_quantiles = quantiles(reference)
    best_error = np.inf
    for gamma in np.linspace(0.6, 2.4, 19):
        low, high = np.full(2, -10.0), np.full(2, 10.0)
        for _ in range(18):
            ev = (low + high) / 2
            curves = np.minimum((np.exp2(ev[:, None]) * LEVELS) ** gamma, 1.0)
            too_dark = (curves @ reference) < means
            low, high = np.where(too_dark, ev, low), np.where(too_dark, high, ev)
        ev = (low + high) / 2
        fitted = np.minimum((np.exp2(ev[:, None]) * source_quantiles) ** gamma, 1.0)
        error = np.square(fitted - observed).mean()
        if error < best_error:
            best_error = error
            best = (ev.mean(), ev[1] - ev[0], gamma)
    return *best, means.mean(), means[1] - means[0]


def fit_training_split(root, output):
    with (root / "train_pairs.csv").open(encoding="utf-8-sig", newline="") as file:
        scenes = list(csv.DictReader(file))
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["scene_id", "center_ev", "span_ev", "gamma", "mean_y", "gap_y"])
        for scene in scenes:
            curves = fit_pair(*(histogram(root / scene[key]) for key in
                                ("target_path", "dark_path", "bright_path")))
            writer.writerow([scene["scene_id"], *(f"{value:.6f}" for value in curves)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "data/SICE_uo")
    parser.add_argument("--output", type=Path, default=ROOT / "configs/sice_train_brackets.csv")
    args = parser.parse_args(argv)
    fit_training_split(args.root, args.output)
