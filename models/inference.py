from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch

from data.alignment import align_exposures as register_pair, reframe_rgb
from models.fusion import full_pair_statistics, predict_fused_rgb

DEFAULT_EXPOSURE_ALIGNMENT = "common"
DEFAULT_TILE_SIZE = 512


def tensor_to_uint8_rgb(t: torch.Tensor) -> np.ndarray:
    t = t.detach().float().cpu().squeeze(0)
    lo, hi = torch.aminmax(t)
    if not (math.isfinite(lo.item()) and math.isfinite(hi.item())):
        raise ValueError("Non-finite RGB fusion output.")
    t = t.clamp(0.0, 1.0)
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if t.shape[0] == 1:
        t = t.repeat(3, 1, 1)
    arr = (t.numpy().transpose(1, 2, 0) * 255.0 + 0.5).astype(np.uint8)
    return arr


def tile_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    step = tile_size - overlap
    if step <= 0:
        raise ValueError("tile_size must be larger than overlap")
    starts = list(range(0, length - tile_size + 1, step))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def _adjacent_overlaps(starts: list[int], index: int, size: int) -> tuple[int, int]:
    before = size - (starts[index] - starts[index - 1]) if index > 0 else 0
    after = size - (starts[index + 1] - starts[index]) if index + 1 < len(starts) else 0
    return before, after


def tile_weight(height, width, vertical, horizontal):
    """Feather each edge by its actual overlap with the neighboring tile."""
    axes = []
    for length, (before, after) in ((height, vertical), (width, horizontal)):
        weights = torch.ones(length, dtype=torch.float32)
        if before:
            weights[:before] *= torch.arange(before, dtype=weights.dtype) / before
        if after:
            weights[-after:] *= 1 - torch.arange(after, dtype=weights.dtype) / after
        axes.append(weights)
    return axes[0][:, None] * axes[1][None, :]


def run_tiled(inputs: torch.Tensor, predict_tile: Callable, tile_size: int, overlap: int,
              tile_batch_size: int = 1) -> torch.Tensor:
    """Fuse on a regular tile grid and accumulate the linear blends in CPU memory."""
    if not 0 <= overlap < tile_size or tile_batch_size < 1:
        raise ValueError("Tiling requires 0 <= overlap < tile size and a positive batch size.")
    height, width = inputs.shape[-2:]
    stride = tile_size - overlap
    pad_y = (tile_size - height) % stride if height > tile_size else 0
    pad_x = (tile_size - width) % stride if width > tile_size else 0
    if pad_x or pad_y:
        inputs = torch.nn.functional.pad(inputs, (0, pad_x, 0, pad_y), mode="reflect")
    h, w = inputs.shape[-2:]
    ys = tile_starts(h, tile_size, overlap)
    xs = tile_starts(w, tile_size, overlap)
    grid = [(i, j, y, x) for i, y in enumerate(ys) for j, x in enumerate(xs)]
    result = torch.zeros((1, 3, h, w), dtype=torch.float32)
    weights = torch.zeros((1, 1, h, w), dtype=torch.float32)
    for start in range(0, len(grid), tile_batch_size):
        batch = grid[start:start + tile_batch_size]
        tiles = torch.cat([inputs[..., y:y + tile_size, x:x + tile_size] for _, _, y, x in batch])
        predictions = predict_tile(tiles).detach().float().cpu()
        ph, pw = predictions.shape[-2:]
        for pred, (i, j, y, x) in zip(predictions, batch, strict=True):
            blend = tile_weight(ph, pw, _adjacent_overlaps(ys, i, ph), _adjacent_overlaps(xs, j, pw))
            result[..., y:y + ph, x:x + pw] += pred * blend
            weights[..., y:y + ph, x:x + pw] += blend
    return (result / weights.clamp_min(1e-6))[..., :height, :width]


@torch.inference_mode()
def fuse_rgb_pair(dark: np.ndarray, bright: np.ndarray, model, device: torch.device,
                  tile_size: int, overlap: int, *, tile_batch_size: int = 1,
                  use_amp: bool = False) -> torch.Tensor:
    """Fuse two native uint8 RGB frames using one scene descriptor for the entire pair."""
    network = getattr(model, "model", model)
    inputs = torch.from_numpy(np.concatenate((dark, bright), axis=2)).permute(2, 0, 1).unsqueeze(0)
    stats = full_pair_statistics(network, inputs[:, :3], inputs[:, 3:], device)

    def predict(tile: torch.Tensor) -> torch.Tensor:
        tile = tile.to(device=device, dtype=torch.float32).div_(255)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            return predict_fused_rgb(network, tile[:, :3], tile[:, 3:], stats)

    return run_tiled(inputs, predict, tile_size, overlap, tile_batch_size=tile_batch_size)


def render_rgb_pair(
    dark: np.ndarray, bright: np.ndarray, model, device: torch.device,
    tile_size: int = DEFAULT_TILE_SIZE, overlap: int | None = None,
    *, tile_batch_size: int = 1, use_amp: bool = False,
    align_exposures: str | None = DEFAULT_EXPOSURE_ALIGNMENT,
) -> tuple[np.ndarray, bool]:
    """Fuse RGB8 inputs with automatic registration and half-overlapping tiles by default."""
    if overlap is None:
        overlap = tile_size // 2
    crop = None
    if align_exposures:
        dark, bright, crop = register_pair(dark, bright)
    fused = fuse_rgb_pair(dark, bright, model, device, tile_size, overlap, tile_batch_size=tile_batch_size,
                          use_amp=use_amp)
    rgb = tensor_to_uint8_rgb(fused)
    if crop is not None and align_exposures == "common":
        rgb = reframe_rgb(rgb, crop)
    return rgb, crop is not None
