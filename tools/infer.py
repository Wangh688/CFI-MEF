"""Fuse a manifest of dark and bright exposures at native resolution."""

import argparse
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from data.image_io import read_rgb8
from data.manifest import read_manifest
from models.checkpoint import load_cfi_mef_checkpoint
from models.inference import DEFAULT_EXPOSURE_ALIGNMENT, DEFAULT_TILE_SIZE, render_rgb_pair


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m tools infer", description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--overlap", type=int, help="Overlap in pixels, defaults to half the tile size")
    parser.add_argument("--tile-batch-size", type=int, default=1)
    alignment = parser.add_mutually_exclusive_group()
    alignment.add_argument("--align-exposures", nargs="?", const=DEFAULT_EXPOSURE_ALIGNMENT,
                           default=DEFAULT_EXPOSURE_ALIGNMENT, choices=("common", "midpoint"),
                           help="Automatically register a displaced pair to the common view or midpoint canvas")
    alignment.add_argument("--no-align-exposures", dest="align_exposures", action="store_const", const=None)
    parser.add_argument("--limit", type=int, help="Fuse only the first N scenes")
    parser.add_argument("--eval-each", action="store_true", help="Score the saved RGB8 file after each scene")
    parser.add_argument("--eval-dataset", choices=("sice", "mefb"), default="sice")
    parser.add_argument("--eval-metrics", default="auto", help="Comma-separated subset of the dataset's table metrics")
    parser.add_argument("--eval-out-dir", type=Path, help="Defaults to <out-dir>/../eval")
    parser.add_argument("--eval-method-name", default="CFI-MEF")
    parser.add_argument("--eval-device", help="Device for LPIPS, defaults to --device")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    samples = read_manifest(args.manifest)[:args.limit]
    device = torch.device(args.device)
    model = load_cfi_mef_checkpoint(args.checkpoint, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.eval_each:
        from eval.evaluate import Benchmark, save_scores

        benchmark = Benchmark(args.eval_dataset, args.eval_metrics, args.eval_device or device)
        directory = args.eval_out_dir or args.out_dir.parent / "eval"
        rows = []
    for sample in tqdm(samples, desc="CFI-MEF"):
        dark, bright = (read_rgb8(sample[key]) for key in ("input1", "input2"))
        rgb, _ = render_rgb_pair(dark, bright, model, device, args.tile_size, args.overlap,
                                 tile_batch_size=args.tile_batch_size, align_exposures=args.align_exposures)
        path = args.out_dir / f"{sample['scene_id']}.png"
        Image.fromarray(rgb).save(path)
        if args.eval_each:
            rows.append({"method": args.eval_method_name, **benchmark.score(sample, path)})
            save_scores(rows, directory, benchmark.names)
