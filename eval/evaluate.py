"""Evaluate saved RGB images with the SICE and MEFB table metrics."""

import argparse
import math
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from data.image_io import auto_orient_swapped_hw, ensure_same_hw, read_rgb, resize_like
from data.manifest import read_manifest
from eval.mef_ms_ssim import mef_ms_ssim
from eval.metrics import ag, entropy, ms_ssim, psnr, qabf, sd, ssim
from losses.perceptual import LPIPSDistance

METRICS = {
    "sice": ("psnr", "ssim", "ms_ssim", "lpips", "en"),
    "mefb": ("mef_ms_ssim", "qabf", "en", "sd", "ag"),
}
RESIZE_MODES = ("none", "fused_to_ref", "all_to_fused")


class Benchmark:
    def __init__(self, dataset, names="auto", device="cpu", resize_mode="none"):
        allowed = METRICS[dataset]
        selected = allowed if names == "auto" else tuple(n.strip() for n in names.split(","))
        if not selected or set(selected) - set(allowed) or len(set(selected)) != len(selected):
            raise ValueError(f"Choose distinct {dataset.upper()} metrics from {', '.join(allowed)}")
        self.names = selected
        self.device = torch.device(device)
        self.perceptual = LPIPSDistance().to(self.device) if "lpips" in selected else None
        self.resize_mode = resize_mode

    @torch.inference_mode()
    def score(self, sample, fused_path):
        dark = read_rgb(sample["input1"])
        bright = auto_orient_swapped_hw(read_rgb(sample["input2"]), dark)
        fused = auto_orient_swapped_hw(read_rgb(fused_path), dark)
        uses_ref = any(name in ("psnr", "ssim", "ms_ssim", "lpips") for name in self.names)
        target = None
        if uses_ref:
            if not sample.get("ref"):
                raise ValueError(f"Scene {sample['scene_id']} needs a reference image for the requested metrics.")
            target = auto_orient_swapped_hw(read_rgb(sample["ref"]), dark)
        if self.resize_mode == "fused_to_ref":
            fused = resize_like(fused, target if target is not None else dark)
        elif self.resize_mode == "all_to_fused":
            dark, bright = resize_like(dark, fused), resize_like(bright, fused)
            target = resize_like(target, fused) if target is not None else None
        ensure_same_hw(dark, bright, fused, target)

        functions = {
            "psnr": (psnr, (target, fused)), "ssim": (ssim, (target, fused)),
            "ms_ssim": (ms_ssim, (target, fused)), "lpips": (self._lpips, (target, fused)),
            "mef_ms_ssim": (mef_ms_ssim, (dark, bright, fused)), "qabf": (qabf, (dark, bright, fused)),
            "en": (entropy, (fused,)), "sd": (sd, (fused,)), "ag": (ag, (fused,)),
        }
        scores = {}
        for name in self.names:
            fn, args = functions[name]
            value = fn(*args)
            if not math.isfinite(value) and not (name == "psnr" and value == math.inf):
                raise ValueError(f"{name} is undefined for scene {sample['scene_id']} ({fused.shape[:2]} pixels).")
            scores[name] = value
        return {"scene_id": sample["scene_id"], **scores}

    def _lpips(self, reference, fused):
        def tensor(img):
            return torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)

        return self.perceptual(tensor(fused), tensor(reference)).item()


def save_scores(rows, directory, names):
    """Write per-scene scores and the unweighted mean across scenes."""
    table = pd.DataFrame(rows, columns=["method", "scene_id", *names])
    directory.mkdir(parents=True, exist_ok=True)
    table.to_csv(directory / "raw_metrics.csv", index=False)
    table.groupby("method", sort=False)[list(names)].mean().to_csv(directory / "summary_mean.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m tools evaluate", description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", choices=METRICS, required=True)
    parser.add_argument("--fused-root", type=Path, required=True, help="Directory containing one fused PNG per scene")
    parser.add_argument("--method-name", default="CFI-MEF")
    parser.add_argument("--fused-pattern", default="{scene_id}.png")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--metrics", default="auto", help="All table metrics for the dataset, or a comma-separated subset")
    parser.add_argument("--device", default="cpu", help="Device for LPIPS")
    parser.add_argument("--resize-mode", default="none", choices=RESIZE_MODES)
    args = parser.parse_args(argv)
    samples = read_manifest(args.manifest)
    benchmark = Benchmark(args.dataset, args.metrics, args.device, args.resize_mode)
    rows = []
    for sample in tqdm(samples, desc=args.method_name):
        path = args.fused_root / args.fused_pattern.format(scene_id=sample["scene_id"])
        rows.append({"method": args.method_name, **benchmark.score(sample, path)})
    save_scores(rows, args.out_dir, benchmark.names)
    print(f"Scored {len(rows)} scenes. Results: {args.out_dir}")
