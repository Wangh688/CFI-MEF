from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import RandomCrop
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

from data.pair_transforms import random_quarter_turn


class NormalImageDataset(Dataset):
    """Normal-light SICE references used to synthesize counterfactual exposure pairs."""

    def __init__(
        self,
        root_dir: str | Path | None = None,
        manifest_path: str | Path | None = None,
        image_glob: str = "**/*.*",
        mode: str = "train",
        crop_size: int | None = 256,
        resize_to: int | tuple[int, int] | None = None,
        hflip: bool = True,
        allowed_exts: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"),
        *,
        rot90: bool = False,
    ) -> None:
        self.root_dir = Path(root_dir).expanduser() if root_dir is not None else None
        self.manifest_path = Path(manifest_path).expanduser() if manifest_path is not None else None
        self.image_glob = image_glob
        self.mode = mode.lower()
        self.crop_size = crop_size
        self.resize_to = resize_to
        self.hflip = bool(hflip)
        self.rot90 = rot90
        self.allowed_exts = tuple(ext.lower() for ext in allowed_exts)

        if self.mode not in {"train", "val", "test"}:
            raise ValueError(f"mode must be 'train', 'val', or 'test', got {mode!r}.")

        self.image_paths = self._collect_paths()
        if not self.image_paths:
            source = self.manifest_path if self.manifest_path is not None else self.root_dir
            raise FileNotFoundError(f"No normal images found from: {source}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_path = self.image_paths[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        image = self._apply_transforms(image)
        target = TF.to_tensor(image).to(dtype=torch.float32)
        return {
            "target": target,
            "image_path": str(image_path),
            "image_name": image_path.stem,
        }

    def _collect_paths(self) -> list[Path]:
        if self.manifest_path is not None:
            if not self.manifest_path.is_file():
                raise FileNotFoundError(f"Normal image manifest not found: {self.manifest_path}")
            paths = self._read_manifest(self.manifest_path)
        else:
            if self.root_dir is None:
                raise ValueError("root_dir is required when manifest_path is None.")
            if not self.root_dir.is_dir():
                raise FileNotFoundError(f"Normal image root directory not found: {self.root_dir}")
            paths = [path for path in self.root_dir.glob(self.image_glob)]

        filtered = []
        for path in paths:
            resolved = path.expanduser()
            if resolved.suffix.lower() in self.allowed_exts and resolved.is_file():
                filtered.append(resolved)
        return sorted(filtered)

    def _read_manifest(self, manifest_path: Path) -> list[Path]:
        suffix = manifest_path.suffix.lower()
        if suffix == ".csv":
            with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                if reader.fieldnames is None:
                    raise ValueError(f"CSV manifest has no header: {manifest_path}")
                candidates = ("path", "image_path", "label_path", "target_path")
                column = next((name for name in candidates if name in reader.fieldnames), None)
                if column is None:
                    raise ValueError(
                        f"CSV manifest must contain one of {candidates}, got {reader.fieldnames}."
                    )
                raw_paths = [row[column].strip() for row in reader if row.get(column, "").strip()]
        else:
            with manifest_path.open("r", encoding="utf-8") as file:
                raw_paths = [
                    line.strip()
                    for line in file
                    if line.strip() and not line.lstrip().startswith("#")
                ]
        return [self._resolve_image_path(raw, manifest_path.parent) for raw in raw_paths]

    def _resolve_image_path(self, raw_path: str, manifest_dir: Path) -> Path:
        path = Path(raw_path).expanduser()
        if path.is_absolute():
            return path

        candidates = []
        if self.root_dir is not None:
            candidates.append(self.root_dir / path)
        candidates.append(manifest_dir / path)
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return candidates[0]

    def _apply_transforms(self, image: Image.Image) -> Image.Image:
        if self.resize_to is not None:
            image = TF.resize(image, self._resize_size(self.resize_to), interpolation=InterpolationMode.BICUBIC)

        if self.crop_size is not None:
            image = self._ensure_min_size(image, self.crop_size)
            if self.mode == "train":
                top, left, height, width = RandomCrop.get_params(
                    image,
                    output_size=(self.crop_size, self.crop_size),
                )
                image = TF.crop(image, top, left, height, width)
            else:
                image = TF.center_crop(image, [self.crop_size, self.crop_size])

        if self.mode == "train" and self.hflip and random.random() < 0.5:
            image = TF.hflip(image)
        if self.mode == "train" and self.rot90:
            image, = random_quarter_turn(image)
        return image

    @staticmethod
    def _resize_size(size: int | tuple[int, int]) -> list[int]:
        if isinstance(size, int):
            return [size, size]
        if len(size) != 2:
            raise ValueError(f"resize_to must be int or tuple[int, int], got {size}.")
        return [int(size[0]), int(size[1])]

    @staticmethod
    def _ensure_min_size(image: Image.Image, min_size: int) -> Image.Image:
        width, height = image.size
        if width >= min_size and height >= min_size:
            return image
        scale = max(min_size / max(width, 1), min_size / max(height, 1))
        new_width = max(min_size, int(round(width * scale)))
        new_height = max(min_size, int(round(height * scale)))
        return TF.resize(image, [new_height, new_width], interpolation=InterpolationMode.BICUBIC)
