import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

from data.pair_transforms import PairTransform, build_pair_transform
from utils.image_tensors import exposure_statistics


@dataclass(frozen=True)
class _PairRecord:
    scene_id: str
    dark_path: Path
    bright_path: Path
    target_path: Path | None
    row_number: int


class PairExposureDataset(Dataset):
    """Dataset for pre-paired dark/bright exposure images."""

    def __init__(
        self,
        manifest_csv: str | Path,
        transform: Callable | None = None,
        require_target: bool = False,
        *,
        include_scene_stats: bool = False,
        align_exposures: bool = True,
    ) -> None:
        self.manifest_csv = Path(manifest_csv).expanduser()
        self.transform = transform if transform is not None else build_pair_transform(mode="test")
        self.include_scene_stats = include_scene_stats
        self.require_target = require_target
        self.align_exposures = align_exposures
        self._registration = {}

        if not self.manifest_csv.is_file():
            raise FileNotFoundError(f"Manifest CSV not found: {self.manifest_csv}")

        self.records = self._load_manifest()

        if not self.records:
            raise ValueError(f"Manifest CSV contains no samples: {self.manifest_csv}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | None]:
        record = self.records[index]

        dark = self._load_rgb_image(record.dark_path, "dark_path", record)
        bright = self._load_rgb_image(record.bright_path, "bright_path", record)
        target = self._load_rgb_image(record.target_path, "target_path", record) if record.target_path else None
        sample = {"dark": dark, "bright": bright, "target": target}
        stats = None
        if self.align_exposures:
            for key, image in sample.items():
                if image is not None and image.size != dark.size:
                    sample[key] = image.resize(dark.size, Image.Resampling.BILINEAR)
            geometry, stats = self._training_geometry(index, sample)
            if isinstance(self.transform, PairTransform):
                transformed = self.transform(sample, geometry=geometry)
            else:
                from data.training_alignment import render_training_region

                keys = [k for k, image in sample.items() if image is not None]
                views = render_training_region([sample[k] for k in keys], geometry, geometry.box)
                transformed = self.transform({**sample, **dict(zip(keys, views))})
        else:
            transformed = self.transform(sample)
            if self.include_scene_stats:
                stats = exposure_statistics(pil_to_tensor(dark)[None], pil_to_tensor(bright)[None]).squeeze(0)

        result = {
            "x_dark": transformed["dark"],
            "x_bright": transformed["bright"],
            "target": transformed["target"],
            "scene_id": record.scene_id,
            "dark_path": str(record.dark_path),
            "bright_path": str(record.bright_path),
            "target_path": str(record.target_path) if record.target_path is not None else "",
        }
        if stats is not None:
            result["scene_stats"] = stats
        return result

    def _training_geometry(self, index, sample):
        if index not in self._registration:
            from data.training_alignment import estimate_training_geometry
            from data.alignment import warp_exposure_pair

            dark, bright = (np.asarray(sample[k]) for k in ("dark", "bright"))
            supervised = self.transform.train if isinstance(self.transform, PairTransform) else self.require_target
            target = sample["target"] if supervised else None
            geometry = estimate_training_geometry(dark, bright, np.asarray(target) if target is not None else None)
            stats = None
            if self.include_scene_stats:
                if geometry.dark is None:
                    frames = (pil_to_tensor(sample[k]) for k in ("dark", "bright"))
                else:
                    views = warp_exposure_pair(dark, bright, geometry.dark, geometry.bright)
                    frames = (torch.from_numpy(view).permute(2, 0, 1) for view in views)
                stats = exposure_statistics(*(frame[None] for frame in frames)).squeeze(0)
            self._registration[index] = geometry, stats
        return self._registration[index]

    def _load_manifest(self) -> list[_PairRecord]:
        records: list[_PairRecord] = []

        with self.manifest_csv.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            required = {"scene_id", "dark_path", "bright_path", "target_path"}
            if missing := required.difference(reader.fieldnames or ()):
                raise ValueError(f"Manifest CSV is missing required columns: {', '.join(sorted(missing))}")
            for row in reader:
                fields = {key: (row[key] or "").strip() for key in required}
                for key, value in fields.items():
                    if not value and (key != "target_path" or self.require_target):
                        raise ValueError(f"Missing {key!r} in manifest row {reader.line_num}.")
                records.append(_PairRecord(
                    scene_id=fields["scene_id"],
                    dark_path=self._path(fields["dark_path"]),
                    bright_path=self._path(fields["bright_path"]),
                    target_path=self._path(fields["target_path"]) if fields["target_path"] else None,
                    row_number=reader.line_num,
                ))
        return records

    def _path(self, value: str) -> Path:
        return self.manifest_csv.parent / Path(value).expanduser()

    @staticmethod
    def _load_rgb_image(path: Path, column: str, record: _PairRecord) -> Image.Image:
        if not path.is_file():
            raise FileNotFoundError(
                f"Image from '{column}' not found for scene '{record.scene_id}' "
                f"in manifest row {record.row_number}: {path}"
            )

        with Image.open(path) as image:
            return image.convert("RGB")
