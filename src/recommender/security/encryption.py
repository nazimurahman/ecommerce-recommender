"""
Symmetric encryption for sensitive fields.

Uses Fernet (AES-128-CBC with HMAC) from the cryptography library. The
key must be provided via environment variable; we never hardcode keys.
"""

from __future__ import annotations

import os

from recommender.exceptions import ConfigurationError


class Encryption:
    """Fernet-based symmetric encryption wrapper."""

    def __init__(self, key: str | None = None) -> None:
        self.key = key or os.environ.get("ENCRYPTION_KEY")
        if not self.key:
            raise ConfigurationError("ENCRYPTION_KEY environment variable is required")
        from cryptography.fernet import Fernet

        self._fernet = Fernet(self.key.encode() if isinstance(self.key, str) else self.key)

    def encrypt(self, plaintext: str) -> bytes:
        """Encrypt a string and return ciphertext bytes."""
        return self._fernet.encrypt(plaintext.encode())

    def decrypt(self, ciphertext: bytes) -> str:
        """Decrypt ciphertext bytes back to a string."""
        return self._fernet.decrypt(ciphertext).decode()