"""
Feature schema: declares the expected columns, types, and semantics of
the engineered feature table.

Having an explicit schema lets us:
- Validate feature tables before training.
- Version features (if schema changes, bump the version).
- Catch silent bugs where a column disappears after a refactor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class FeatureColumn:
    """Metadata for one feature column."""

    name: str
    dtype: str  # "float", "int", "category", "bool"
    description: str
    # Whether the feature is an identifier rather than a learnable signal.
    is_id: bool = False


@dataclass
class FeatureSchema:
    """Collection of FeatureColumn definitions with validation helpers."""

    version: str = "1.0.0"
    columns: List[FeatureColumn] = field(default_factory=list)

    def names(self) -> List[str]:
        return [c.name for c in self.columns]

    def id_columns(self) -> List[str]:
        return [c.name for c in self.columns if c.is_id]

    def numeric_columns(self) -> List[str]:
        return [c.name for c in self.columns if c.dtype in {"float", "int"}]

    def to_dict(self) -> Dict[str, object]:
        return {
            "version": self.version,
            "columns": [
                {
                    "name": c.name,
                    "dtype": c.dtype,
                    "description": c.description,
                    "is_id": c.is_id,
                }
                for c in self.columns
            ],
        }


# Default schema for the interaction feature table.
DEFAULT_FEATURE_SCHEMA = FeatureSchema(
    version="1.0.0",
    columns=[
        FeatureColumn("user_id", "category", "User identifier", is_id=True),
        FeatureColumn("product_id", "category", "Item identifier", is_id=True),
        FeatureColumn("event_type", "category", "Interaction type"),
        FeatureColumn("event_time", "category", "Event timestamp"),
        FeatureColumn("price", "float", "Price at interaction time"),
        FeatureColumn("user_total_interactions", "int", "Total interactions per user"),
        FeatureColumn("user_views", "int", "View count per user"),
        FeatureColumn("user_purchases", "int", "Purchase count per user"),
        FeatureColumn("user_conversion_rate", "float", "Purchases / interactions"),
        FeatureColumn("user_recency_days", "float", "Days since last interaction"),
        FeatureColumn("user_avg_price", "float", "Mean price per user"),
        FeatureColumn("item_total_views", "int", "Views per item"),
        FeatureColumn("item_total_purchases", "int", "Purchases per item"),
        FeatureColumn("item_conversion_rate", "float", "Purchases / views"),
        FeatureColumn("item_unique_users", "int", "Distinct users per item"),
        FeatureColumn("item_recent_popularity", "int", "Interactions in last 7 days"),
        FeatureColumn("price_diff", "float", "Interaction price - user average price"),
        FeatureColumn("event_weight", "float", "Implicit feedback weight"),
    ],
)