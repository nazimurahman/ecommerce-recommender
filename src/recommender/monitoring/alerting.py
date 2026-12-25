"""
Alerting: send notifications when drift or errors exceed thresholds.

We support two channels: email (SMTP) and Slack webhook. Channels are
configured via environment variables so secrets are never in code.
"""

from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage
from typing import List

import httpx

from recommender.logging_config import get_logger

logger = get_logger(__name__)


def send_slack_alert(message: str, webhook_url: str | None = None) -> bool:
    """Post a message to a Slack webhook."""
    url = webhook_url or os.environ.get("SLACK_WEBHOOK_URL")
    if not url:
        logger.warning("slack_webhook_not_configured")
        return False
    try:
        response = httpx.post(url, json={"text": message}, timeout=5.0)
        response.raise_for_status()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.error("slack_alert_failed", error=str(exc))
        return False


def send_email_alert(
    subject: str,
    body: str,
    recipients: List[str],
    smtp_host: str | None = None,
    smtp_port: int | None = None,
) -> bool:
    """Send an email alert via SMTP."""
    host = smtp_host or os.environ.get("SMTP_HOST")
    port = smtp_port or int(os.environ.get("SMTP_PORT", "587"))
    sender = os.environ.get("SMTP_FROM", "noreply@company.com")
    password = os.environ.get("SMTP_PASSWORD")
    if not host or not password:
        logger.warning("smtp_not_configured")
        return False

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg.set_content(body)

    try:
        with smtplib.SMTP(host, port) as server:
            server.starttls()
            server.login(sender, password)
            server.send_message(msg)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.error("email_alert_failed", error=str(exc))
        return False