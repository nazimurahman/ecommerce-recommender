"""
Text embeddings for products.

Content-based recommendations need a dense representation of product
text (title + description). We use sentence-transformers, which produces
384-dimensional vectors for the all-MiniLM-L6-v2 model. Embeddings are
cached to disk so we do not recompute them on every run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from recommender.logging_config import get_logger

logger = get_logger(__name__)


class EmbeddingBuilder:
    """Builds and caches product text embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None  # lazy-load sentence-transformers

    def _load_model(self):
        """Lazy import and load to avoid heavy import at module import time."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def build(self, catalog: pd.DataFrame, text_columns: list[str]) -> np.ndarray:
        """Encode catalog text into dense embeddings."""
        # Concatenate text columns; fill NaN with empty strings.
        text = (
            catalog[text_columns]
            .fillna("")
            .astype(str)
            .agg(" ".join, axis=1)
            .tolist()
        )
        model = self._load_model()
        # show_progress_bar=False keeps logs clean in production.
        embeddings = model.encode(text, show_progress_bar=False)
        logger.info("embeddings_built", count=len(embeddings), dim=embeddings.shape[1])
        return embeddings

    def save(self, embeddings: np.ndarray, path: Path) -> None:
        """Persist embeddings as .npy for fast reload."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, embeddings)

    def load(self, path: Path) -> Optional[np.ndarray]:
        """Load persisted embeddings if present."""
        if path.exists():
            return np.load(path)
        return None


def build_tfidf(catalog: pd.DataFrame, text_columns: list[str], max_features: int = 200):
    """Build a TF-IDF matrix for lightweight content features."""
    text = catalog[text_columns].fillna("").astype(str).agg(" ".join, axis=1).tolist()
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
    matrix = vectorizer.fit_transform(text)
    return matrix, vectorizer