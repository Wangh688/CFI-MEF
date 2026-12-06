from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""
    yaml_path = Path(path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"YAML config file not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML config must contain a mapping at top level: {yaml_path}")
    return data


def merge_dict(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge override into base and return a new dictionary."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(base.get(key), dict) and isinstance(value, Mapping):
            merged[key] = merge_dict(base[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(
    config_path: str | Path,
    default_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load a config file, optionally merged over a default config."""
    config = load_yaml(config_path)
    model_config = config.pop("model_config", None)
    if model_config:
        architecture = load_yaml(Path(config_path).parent / model_config)
        config["model"] = merge_dict(architecture, config.get("model", {}))
    if default_path is None:
        return config

    default_config = load_yaml(default_path)
    return merge_dict(default_config, config)


def get_by_dotted_key(config: dict[str, Any], key: str, default: Any = None) -> Any:
    """Read a nested config value with a dotted key such as 'data.manifest_csv'."""
    current: Any = config
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current
