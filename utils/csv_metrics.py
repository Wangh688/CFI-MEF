"""Append records by header name and select a compatible table on resume."""

from collections.abc import Mapping, Sequence
import csv
import hashlib
from pathlib import Path
from typing import Any


def _csv_header(path: Path) -> list[str]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return next(csv.reader(handle), [])


def metrics_path(path: Path, fields: Sequence[str]) -> Path:
    """Use the existing table if it can hold every field, otherwise start a separate table."""
    header = _csv_header(path)
    if not header or set(fields).issubset(header):
        return path
    digest = hashlib.sha256("\n".join(fields).encode()).hexdigest()[:12]
    return path.with_name(f"{path.stem}.{digest}{path.suffix}")


def append_metrics_csv(
    path: Path, row: Mapping[str, Any], *, fields: Sequence[str] | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = _csv_header(path)
    columns = header or list(fields or row)
    extra = row.keys() - set(columns)
    if extra:
        raise ValueError(f"Metrics columns missing from {path}: {sorted(extra)}")
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if not header:
            writer.writeheader()
        writer.writerow(row)
