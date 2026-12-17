"""Shared trial identity, JSON loading, and root-bounded path helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = ["member", "read_json", "trial_id"]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def trial_id(row: dict[str, Any]) -> str:
    return f"{row['task']}/{row['scene']}/{row['seed']}"


def member(root: Path, rel: str | Path) -> Path:
    root = root.resolve()
    path = (root / rel).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"path escapes root {root}: {rel}")
    return path
