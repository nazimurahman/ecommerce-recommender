"""
Pydantic data contracts.

These schemas define the shape of raw and processed data. Using them
gives us runtime validation with informative error messages and
automatic coercion of common types (e.g., ISO strings to datetimes).
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class InteractionSchema(BaseModel):
    """One user-item interaction event."""

    user_id: str = Field(..., description="Unique user identifier")
    product_id: str = Field(..., description="Unique product identifier")
    # Literal enforces the allowed values at parse time.
    event_type: Literal["view", "wishlist", "add_to_cart", "purchase"]
    event_time: datetime = Field(..., description="UTC timestamp of the event")
    # ge=0 means price must be greater than or equal to zero.
    price: Optional[float] = Field(default=None, ge=0)
    session_id: Optional[str] = Field(default=None)
    device_type: Optional[str] = Field(default=None)
    category: Optional[str] = Field(default=None)

    @field_validator("event_time")
    @classmethod
    def ensure_timezone_aware(cls, value: datetime) -> datetime:
        """
        Reject naive timestamps because mixing timezones causes subtle
        off-by-hours bugs in temporal splitting and recency features.
        """
        if value.tzinfo is None:
            raise ValueError("event_time must be timezone-aware (UTC)")
        return value


class CatalogSchema(BaseModel):
    """One product in the catalog."""

    product_id: str
    title: str
    description: Optional[str] = None
    category: str
    brand: Optional[str] = None
    price: float = Field(..., ge=0)
    available: bool = True