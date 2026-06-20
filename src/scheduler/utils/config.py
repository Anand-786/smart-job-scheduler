"""Minimal YAML config loader with a one-level `defaults:` merge. See configs/."""
from __future__ import annotations

from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"


def load_config(path: str | Path) -> dict:
    """Load a YAML config, shallow-merging a parent named by a top-level `defaults:` key."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = CONFIG_DIR / path
    with open(path) as f:
        cfg = yaml.safe_load(f)

    parent_name = cfg.pop("defaults", None)
    if parent_name:
        parent = load_config(parent_name)
        cfg = _deep_merge(parent, cfg)
    return cfg


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
