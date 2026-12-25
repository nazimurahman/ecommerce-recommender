"""
Custom exception hierarchy.

Using domain-specific exceptions instead of generic ValueError/Exception
lets callers catch precisely the errors they care about and lets the API
map exceptions to HTTP status codes cleanly.
"""


class RecommenderError(Exception):
    """Base class for all recommender-specific exceptions."""


class DataIngestionError(RecommenderError):
    """Raised when raw data cannot be read or is malformed."""


class DataValidationError(RecommenderError):
    """Raised when data fails schema or quality validation."""


class FeatureEngineeringError(RecommenderError):
    """Raised when feature construction fails."""


class ModelTrainingError(RecommenderError):
    """Raised when model fitting fails."""


class ModelNotFoundError(RecommenderError):
    """Raised when a requested model artifact does not exist."""


class PredictionError(RecommenderError):
    """Raised when inference fails for a specific request."""


class ConfigurationError(RecommenderError):
    """Raised when configuration files are missing or invalid."""


class AuthenticationError(RecommenderError):
    """Raised when an API key or token is invalid."""


class RateLimitError(RecommenderError):
    """Raised when a client exceeds its rate limit."""