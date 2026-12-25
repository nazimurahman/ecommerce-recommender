"""
Feature transforms: reusable, stateless-ish operations that can be
applied identically at training and inference time.

Common transforms:
- log1p for heavy-tailed features (price, counts).
- Standard scaling for numeric features fed to linear models.
- One-hot encoding for low-cardinality categoricals.
- Frequency encoding for high-cardinality categoricals.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class FeatureTransforms:
    """Collection of reusable feature transformers."""

    def __init__(self) -> None:
        # Stateful transformers are stored so they can be reused at
        # inference time with the same fitted parameters.
        self.scaler: StandardScaler | None = None
        self.one_hot: OneHotEncoder | None = None

    @staticmethod
    def log1p_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """Apply log1p to heavy-tailed columns (price, counts)."""
        out = df.copy()
        for col in columns:
            if col in out.columns and pd.api.types.is_numeric_dtype(out[col]):
                # clip lower bound to 0 because log1p is undefined for < -1.
                out[col] = np.log1p(out[col].clip(lower=0))
        return out

    def fit_scaler(self, df: pd.DataFrame, columns: list[str]) -> "FeatureTransforms":
        """Fit a StandardScaler on the given numeric columns."""
        self.scaler = StandardScaler()
        self.scaler.fit(df[columns])
        return self

    def apply_scaler(self, df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """Apply the previously fitted scaler."""
        if self.scaler is None:
            raise RuntimeError("Scaler not fitted. Call fit_scaler first.")
        out = df.copy()
        out[columns] = self.scaler.transform(out[columns])
        return out

    def fit_one_hot(self, df: pd.DataFrame, columns: list[str]) -> "FeatureTransforms":
        """Fit a OneHotEncoder on categorical columns."""
        # handle_unknown="ignore" ensures unseen categories at inference
        # time do not crash the encoder.
        self.one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.one_hot.fit(df[columns].astype(str))
        return self

    def apply_one_hot(self, df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """Apply one-hot encoding and drop the originals."""
        if self.one_hot is None:
            raise RuntimeError("OneHotEncoder not fitted.")
        out = df.copy()
        encoded = self.one_hot.transform(out[columns].astype(str))
        feature_names = self.one_hot.get_feature_names_out(columns)
        encoded_df = pd.DataFrame(encoded, columns=feature_names, index=out.index)
        return pd.concat([out.drop(columns=columns), encoded_df], axis=1)

    @staticmethod
    def frequency_encode(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, Dict[str, dict]]:
        """
        Replace categories with their occurrence frequency.

        Returns the transformed DataFrame and a mapping so the same
        frequency table can be applied at inference time.
        """
        out = df.copy()
        mappings: Dict[str, dict] = {}
        for col in columns:
            if col in out.columns:
                freq = out[col].value_counts(normalize=True)
                mappings[col] = freq.to_dict()
                out[f"{col}_freq"] = out[col].map(freq).fillna(0.0)
        return out, mappings