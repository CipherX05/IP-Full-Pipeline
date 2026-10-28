"""Config loading. Always UTF-8: on Windows open() defaults to cp1252 and breaks on non-ASCII comments."""
from __future__ import annotations

import yaml


def load_config(path: str = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
