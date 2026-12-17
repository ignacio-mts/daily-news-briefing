"""Resolve and load the pipeline's YAML configuration.

Lookup order:

1. ``$NEWS_BRIEFING_CONFIG`` (path), if set and non-empty.
2. ``config.yaml`` in the working directory (the author's own config).
3. ``config.example.yaml`` (generic template shipped with the repo).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

import yaml

logger = logging.getLogger("news_briefing")

CONFIG_ENV_VAR = "NEWS_BRIEFING_CONFIG"
DEFAULT_CONFIG = "config.yaml"
EXAMPLE_CONFIG = "config.example.yaml"


def resolve_config_path() -> str:
    """Return the config file to use (does not guarantee that it exists)."""
    override = (os.getenv(CONFIG_ENV_VAR) or "").strip()
    if override:
        return override
    if os.path.exists(DEFAULT_CONFIG):
        return DEFAULT_CONFIG
    if os.path.exists(EXAMPLE_CONFIG):
        return EXAMPLE_CONFIG
    return DEFAULT_CONFIG


def load_config_file() -> Dict[str, Any]:
    """Parse the resolved config file. Raises FileNotFoundError if missing."""
    path = resolve_config_path()
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

