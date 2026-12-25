"""
Structured logging configuration.

We use structlog so that every log line is a structured event with
key-value pairs. This makes logs machine-parseable in Datadog, Splunk,
or CloudWatch, which is essential for production debugging.
"""

import logging
import sys

import structlog


def configure_logging(level: str = "INFO", json_logs: bool = False) -> None:
    """
    Configure stdlib logging and structlog to emit structured events.

    :param level: minimum log level, e.g. "INFO", "DEBUG".
    :param json_logs: if True, emit JSON lines. Set True in production so
        log aggregators can parse fields without regex.
    """
    # Map the string level to the numeric logging level.
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    # Configure stdlib logging. This affects third-party libraries that
    # use logging directly (uvicorn, boto3, etc.).
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=numeric_level,
    )

    # Shared processors run on every log record in both structlog and
    # stdlib logging so output is uniform across libraries.
    shared_processors = [
        # Add a timestamp in ISO 8601 format with UTC timezone.
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        # Add the log level as a string field.
        structlog.processors.add_log_level,
        # Add the logger name so we know which module emitted the event.
        structlog.stdlib.add_logger_name,
        # Render stack traces for exceptions.
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    # Choose a renderer: JSON for production, colored console for dev.
    if json_logs:
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    # Configure structlog itself.
    structlog.configure(
        processors=shared_processors + [renderer],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None):
    """
    Return a configured structlog logger.

    The name parameter is kept for API parity with stdlib logging.
    """
    return structlog.get_logger(name or "recommender")