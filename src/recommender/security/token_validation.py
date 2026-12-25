"""
JWT token validation.

Validates signature and expiration. Supports RS256 (recommended) and
HS256 (for local development). Keys are loaded from environment so they
can be rotated without code changes.
"""

from __future__ import annotations

import os
from typing import Any, Dict

from recommender.exceptions import AuthenticationError


def validate_token(token: str) -> Dict[str, Any]:
    """Decode and validate a JWT. Returns the payload on success."""
    try:
        import jwt

        secret = os.environ.get("JWT_SECRET")
        algorithm = os.environ.get("JWT_ALGORITHM", "HS256")
        if not secret:
            raise AuthenticationError("JWT_SECRET not configured")
        return jwt.decode(token, secret, algorithms=[algorithm])
    except Exception as exc:  # noqa: BLE001
        raise AuthenticationError(f"Invalid token: {exc}") from exc