"""Canonical order of the five CFI-MEF degradation factors."""

from collections.abc import Iterable

DEFAULT_FACTORS = ("illumination", "noise", "color", "clipping", "artifact")


def normalize_degradation_factors(factor_names: Iterable[str] | None) -> tuple[str, ...]:
    """Return ordered, unique factor names usable as model and metadata keys."""
    if factor_names is None:
        return DEFAULT_FACTORS
    names = []
    for raw_name in factor_names:
        name = str(raw_name).strip().lower()
        if not name:
            continue
        if not name.isidentifier():
            raise ValueError(f"Invalid degradation factor name: {raw_name!r}.")
        if name in names:
            raise ValueError(f"Duplicate degradation factor name: {name!r}.")
        names.append(name)
    if not names:
        raise ValueError("At least one non-empty degradation factor is required.")
    return tuple(names)
