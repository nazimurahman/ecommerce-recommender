"""
API key authentication.

We use a simple header-based API key. In production this would be
backed by a secret manager (AWS Secrets Manager, Vault) and support
key rotation and per-key scopes.
"""

from __future__ import annotations

import os

from fastapi import Header, HTTPException

from recommender.exceptions import AuthenticationError


async def verify_api_key(x_api_key: str | None = Header(default=None)) -> str:
    """
    FastAPI dependency that validates the X-API-Key header.

    Raises 401 if the key is missing or does not match the configured key.
    """
    expected = os.environ.get("API_KEY")
    if expected is None:
        # If no key is configured, authentication is disabled. This is
        # deliberate for local development.
        return "anonymous"
    if x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key