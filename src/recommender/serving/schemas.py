"""Pydantic schemas for API request and response bodies."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class RecommendationRequest(BaseModel):
    """Request body for the recommendations endpoint."""

    user_id: str = Field(..., min_length=1, description="User identifier")
    k: int = Field(10, ge=1, le=100, description="Number of recommendations")
    category: Optional[str] = Field(None, description="Optional category filter")


class ItemScore(BaseModel):
    """One recommended item with its score and rank."""

    item_id: str
    score: float
    rank: int


class RecommendationResponse(BaseModel):
    """Response body containing recommended items."""

    user_id: str
    model_version: str
    recommendations: List[ItemScore]


class HealthResponse(BaseModel):
    """Health check response."""

    status: str


class ErrorResponse(BaseModel):
    """Standard error response."""

    detail: str