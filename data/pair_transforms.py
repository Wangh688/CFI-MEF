"""Synchronized geometry for a dark exposure, a bright exposure and an optional target."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

if TYPE_CHECKING:
    from data.training_alignment import TrainingGeometry


PilPairSample = dict[str, Image.Image | None]
TensorPairSample = dict[str, torch.Tensor | None]


def random_quarter_turn(*images: Image.Image | None) -> tuple[Image.Image | None, ...]:
    """Draw one angle for every image in the same scene."""
    angle = 90 * random.randrange(4)
    return tuple(image.rotate(angle, expand=True) if image is not None else None for image in images)


def _crop_box(width: int, height: int, size: int, random_crop: bool):
    dy, dx = height - size, width - size
    if min(dy, dx) < 0:
        raise ValueError(f"crop_size={size} exceeds image size {(width, height)}.")
    if random_crop:
        return torch.randint(dy + 1, (1,)).item(), torch.randint(dx + 1, (1,)).item(), size, size
    return dy // 2, dx // 2, size, size


def build_pair_transform(
    mode: str,
    crop_size: int | None = None,
    resize_to: int | tuple[int, int] | None = None,
    hflip: bool = True,
    vflip: bool = False,
    rot90: bool = False,
    wide_crop_probability: float = 0.0,
) -> PairTransform:
    mode = mode.lower()
    if mode not in {"train", "val", "test"}:
        raise ValueError(f"Unknown transform mode: {mode!r}")
    if crop_size is not None and crop_size <= 0:
        raise ValueError("crop_size must be positive.")
    if resize_to is not None:
        if isinstance(resize_to, int):
            if resize_to <= 0:
                raise ValueError("resize_to must be positive.")
        else:
            if len(resize_to) != 2 or min(resize_to) <= 0:
                raise ValueError("resize_to must contain positive height and width.")
            resize_to = tuple(map(int, resize_to))
    return PairTransform(mode == "train", crop_size, resize_to, hflip, vflip, rot90, wide_crop_probability)


@dataclass(frozen=True)
class PairTransform:
    train: bool
    crop_size: int | None
    resize_to: tuple[int, int] | None
    hflip: bool
    vflip: bool
    rot90: bool
    wide_crop_probability: float

    def __call__(self, sample: PilPairSample, *, geometry: TrainingGeometry | None = None) -> TensorPairSample:
        keys = ["dark", "bright"]
        if sample.get("target") is not None:
            keys.append("target")
        images = []
        for key in keys:
            image = sample.get(key)
            if not isinstance(image, Image.Image):
                raise TypeError(f"sample[{key!r}] must be a PIL image.")
            images.append(image if image.mode == "RGB" else image.convert("RGB"))

        dark_size = images[0].size
        images = [im if im.size == dark_size else TF.resize(im, dark_size[::-1], InterpolationMode.BILINEAR)
                  for im in images]
        if geometry is not None:
            from data.training_alignment import render_training_region
        if self.resize_to is not None:
            if geometry is not None:
                images = render_training_region(images, geometry, geometry.box)
                geometry = None
            images = [TF.resize(im, self.resize_to, InterpolationMode.BILINEAR) for im in images]

        box = geometry.box if geometry is not None else (0, 0, *images[0].size)
        if self.crop_size is not None:
            x0, y0, x1, y1 = box
            width, height = x1 - x0, y1 - y0
            side = min(self.crop_size, width, height) if geometry is not None else self.crop_size
            if self.train and self.wide_crop_probability and torch.rand(()).item() < self.wide_crop_probability:
                side = max(side, min(width, height))
            top, left, _, _ = _crop_box(width, height, side, self.train)
            box = (x0 + left, y0 + top, x0 + left + side, y0 + top + side)
        if geometry is not None:
            images = render_training_region(images, geometry, box)
        elif self.crop_size is not None:
            images = [im.crop(box) for im in images]
        if self.crop_size is not None and side != self.crop_size:
            method = Image.Resampling.BOX if side > self.crop_size else Image.Resampling.BILINEAR
            images = [im.resize((self.crop_size, self.crop_size), method) for im in images]

        if self.train:
            if self.hflip and torch.rand(1).item() < 0.5:
                images = [TF.hflip(im) for im in images]
            if self.vflip and torch.rand(1).item() < 0.5:
                images = [TF.vflip(im) for im in images]
            if self.rot90:
                images = random_quarter_turn(*images)

        result = {key: TF.to_tensor(im) for key, im in zip(keys, images)}
        result.setdefault("target", None)
        return result
