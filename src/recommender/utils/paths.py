"""
Path helpers.

`project_root` walks up from the current file until it finds a marker
file (pyproject.toml). This makes relative paths work regardless of
where the process is launched from.
"""

from __future__ import annotations

from pathlib import Path


def project_root(start: Path | None = None) -> Path:
    """Find the project root by walking up to find pyproject.toml."""
    current = (start or Path(__file__)).resolve()
    for parent in [current, *current.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    # Fallback: current working directory.
    return Path.cwd()