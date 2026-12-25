"""
Data versioning via SHA-256 hashing and a JSON registry.

Rationale: DVC tracks versions at the pipeline level, but we also want
per-file metadata (hash, size, timestamp, stage) available at runtime
so the API can report the exact dataset version used to train a model.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from recommender.logging_config import get_logger

logger = get_logger(__name__)


class DataVersioner:
    """Computes file hashes and stores version metadata in a JSON registry."""

    def __init__(self, registry_path: Optional[Path] = None) -> None:
        # The registry is a plain JSON file so it is human-readable and
        # can be committed to version control if desired.
        self.registry_path = registry_path or Path("artifacts/data_registry.json")
        # Ensure the parent directory exists before we try to write.
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        # Load existing registry so we do not lose prior versions.
        self._registry: Dict[str, Any] = self._load_registry()

    def _load_registry(self) -> Dict[str, Any]:
        """Read the registry from disk, or return empty if absent."""
        if self.registry_path.exists():
            return json.loads(self.registry_path.read_text())
        return {}

    def _save_registry(self) -> None:
        """Persist the registry. indent=2 keeps diffs readable in git."""
        self.registry_path.write_text(json.dumps(self._registry, indent=2))

    @staticmethod
    def compute_hash(file_path: Path, chunk_size: int = 8192) -> str:
        """
        Stream-hash a file to avoid loading gigabyte datasets into RAM.
        SHA-256 gives negligible collision probability for our purposes.
        """
        hasher = hashlib.sha256()
        with open(file_path, "rb") as handle:
            # iter with a sentinel of b"" reads chunk_size bytes until EOF.
            for chunk in iter(lambda: handle.read(chunk_size), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def register(self, file_path: Path, stage: str = "raw") -> Dict[str, Any]:
        """Register a file as a new version and return its metadata."""
        if not file_path.exists():
            raise FileNotFoundError(f"Cannot register missing file: {file_path}")

        file_hash = self.compute_hash(file_path)
        # Human-readable ID: stage + first 12 hex chars of the hash.
        version_id = f"{stage}-{file_hash[:12]}"
        metadata = {
            "file_path": str(file_path),
            "hash": file_hash,
            "version_id": version_id,
            "stage": stage,
            "size_bytes": file_path.stat().st_size,
            # Timezone-aware UTC timestamp for audit trails.
            "registered_at": datetime.now(timezone.utc).isoformat(),
        }
        self._registry[version_id] = metadata
        self._save_registry()
        logger.info("registered_data_version", version_id=version_id, size=metadata["size_bytes"])
        return metadata

    def get_versions(self, stage: Optional[str] = None) -> Dict[str, Any]:
        """Return all versions, optionally filtered by pipeline stage."""
        if stage is None:
            return self._registry
        return {k: v for k, v in self._registry.items() if v.get("stage") == stage}

    def verify(self, file_path: Path, version_id: str) -> bool:
        """Check that a file's current contents match a registered hash."""
        if version_id not in self._registry:
            return False
        return self.compute_hash(file_path) == self._registry[version_id]["hash"]