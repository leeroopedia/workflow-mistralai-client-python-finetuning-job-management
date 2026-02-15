"""
Mistral client initialization and configuration.

Handles creating and configuring the Mistral SDK client
with proper authentication and optional settings.
"""

import logging
import os
from typing import Optional

from mistralai import Mistral

logger = logging.getLogger(__name__)


def create_client(
    api_key: Optional[str] = None,
    server_url: Optional[str] = None,
    timeout_ms: Optional[int] = None,
) -> Mistral:
    """Create and return a configured Mistral client.

    Args:
        api_key: Mistral API key. Falls back to MISTRAL_API_KEY env var.
        server_url: Optional override for the Mistral API base URL.
        timeout_ms: Optional request timeout in milliseconds.

    Returns:
        Configured Mistral client instance.

    Raises:
        ValueError: If no API key is provided or found in environment.
    """
    resolved_key = api_key or os.environ.get("MISTRAL_API_KEY")
    if not resolved_key:
        raise ValueError(
            "Mistral API key is required. Provide it via the api_key parameter "
            "or set the MISTRAL_API_KEY environment variable."
        )

    kwargs: dict = {"api_key": resolved_key}
    if server_url:
        kwargs["server_url"] = server_url
    if timeout_ms is not None:
        kwargs["timeout_ms"] = timeout_ms

    client = Mistral(**kwargs)
    logger.info("Mistral client initialized successfully")
    return client
