"""YAML configuration loading and repository-relative path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file relative to the repository root if not absolute."""
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def resolve_repo_path(path: str | Path) -> Path:
    """Resolve a path relative to the repository root unless already absolute."""
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p)
