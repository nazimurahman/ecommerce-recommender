"""
I/O helpers for JSON and directory management.

Centralizing these avoids the same try/except boilerplate scattered
across modules.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def ensure_directory(path: Path) -> Path:
    """Create a directory and all parents if it does not exist."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Any, path: Path) -> Path:
    """Serialize data to JSON with default=str for non-serializable types."""
    path = Path(path)
    ensure_directory(path.parent)
    path.write_text(json.dumps(data, default=str, indent=2))
    return path


def load_json(path: Path) -> Any:
    """Read JSON from disk, raising FileNotFoundError if absent."""
    return json.loads(Path(path).read_text())