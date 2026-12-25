"""
Model registry.

A registry maps model names and versions to artifact paths. In
production, this is backed by MLflow's Model Registry or a similar
service. Here we use a lightweight JSON-backed registry that captures
the essential semantics: versioned models with metadata.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from recommender.exceptions import ModelNotFoundError
from recommender.logging_config import get_logger

logger = get_logger(__name__)


class ModelRegistry:
    """JSON-backed model registry."""

    def __init__(self, registry_path: Optional[Path] = None) -> None:
        self.registry_path = registry_path or Path("artifacts/model_registry.json")
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        if self.registry_path.exists():
            return json.loads(self.registry_path.read_text())
        return {"models": {}}

    def _save(self) -> None:
        self.registry_path.write_text(json.dumps(self._data, indent=2))

    def register(
        self,
        name: str,
        version: str,
        artifact_path: Path,
        metrics: Optional[Dict[str, float]] = None,
    ) -> None:
        """Register a model version with metadata."""
        self._data["models"].setdefault(name, {})[version] = {
            "artifact_path": str(artifact_path),
            "metrics": metrics or {},
            "registered_at": datetime.now(timezone.utc).isoformat(),
        }
        self._save()
        logger.info("model_registered", name=name, version=version)

    def get(self, name: str, version: Optional[str] = None) -> Dict[str, Any]:
        """Fetch a model version (or the latest if version is None)."""
        if name not in self._data["models"]:
            raise ModelNotFoundError(f"Model not found: {name}")
        versions = self._data["models"][name]
        if version is None:
            # Latest by registered_at.
            version = max(versions, key=lambda v: versions[v]["registered_at"])
        if version not in versions:
            raise ModelNotFoundError(f"Version {version} not found for model {name}")
        return versions[version]