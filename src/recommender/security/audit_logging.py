"""
Audit logging.

Records security-relevant events (authentication attempts, data access,
model deployments) with actor, action, resource, and outcome. These
logs are typically shipped to a tamper-evident store.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


class AuditLogger:
    """Append-only JSONL audit logger."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or Path("artifacts/audit.jsonl")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        actor: str,
        action: str,
        resource: str,
        outcome: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append one audit event."""
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "actor": actor,
            "action": action,
            "resource": resource,
            "outcome": outcome,
            "metadata": metadata or {},
        }
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")