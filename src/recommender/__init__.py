"""
Package initializer for the ecommerce recommender system.

This module exposes the top-level package metadata and a small set of
convenience imports so that downstream code can do:

    from recommender import __version__, get_logger

Keeping imports minimal here avoids circular imports and keeps package
import time fast, which matters for serverless cold starts.
"""

# Import the version string from a dedicated module so that setup.py,
# CI pipelines, and the runtime can all read the same value.
from recommender.__version__ import __version__

# Re-export the configured logger factory. This gives every module a
# single, consistently formatted logger without duplicating setup code.
from recommender.logging_config import get_logger

# Define the public API surface of the package. Tools like linters and
# IDEs use __all__ to know what is intentionally exported.
__all__ = ["__version__", "get_logger"]