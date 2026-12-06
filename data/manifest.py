"""Read the project exposure-pair CSVs and evaluation manifests."""

import csv
import json
from pathlib import Path
from typing import Any


def read_manifest(path: Path) -> list[dict[str, Any]]:
    """Read pairs, resolve paths relative to the manifest and preserve scene IDs as strings."""
    rows = _read_rows(path)
    seen = set()
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    for row in rows:
        scene = str(row["scene_id"]).strip() if row.get("scene_id") is not None else ""
        if not scene or scene in {".", ".."} or "/" in scene or "\\" in scene or scene in seen:
            raise ValueError(f"Invalid or duplicate scene ID {scene!r} in {path}")
        seen.add(scene)
        row["scene_id"] = scene
        for key in ("input1", "input2", "ref"):
            if row.get(key):
                row[key] = path.parent / row[key]
    return rows


def _read_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        if suffix == ".csv":
            reader = csv.DictReader(handle)
            rows = [{key: value or None for key, value in row.items()} for row in reader]
            columns = set(reader.fieldnames or ())
            if {"dark_path", "bright_path"} <= columns and "input1" not in columns:
                for row in rows:
                    row["input1"] = row["dark_path"]
                    row["input2"] = row["bright_path"]
                    row["ref"] = row.get("target_path")
            return rows
        if suffix == ".jsonl":
            return [json.loads(line) for line in handle if line.strip()]
        if suffix == ".json":
            data = json.load(handle)
            if isinstance(data, dict):
                data = data.get("samples")
            if not isinstance(data, list):
                raise ValueError("JSON manifest must contain a list or a samples list.")
            return data
    raise ValueError(f"Unsupported manifest format: {suffix}")
