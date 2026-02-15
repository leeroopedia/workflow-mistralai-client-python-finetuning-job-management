"""
File upload and management for Mistral fine-tuning.

Handles uploading training/validation datasets to the Mistral
platform and managing uploaded file resources.
"""

import logging
from pathlib import Path
from typing import Optional

from mistralai import Mistral, models

logger = logging.getLogger(__name__)


def upload_file(client: Mistral, file_path: str, purpose: str = "fine-tune") -> str:
    """Upload a file to the Mistral platform.

    Args:
        client: Initialized Mistral client.
        file_path: Local path to the file to upload.
        purpose: File purpose (default: "fine-tune").

    Returns:
        The uploaded file's ID.

    Raises:
        FileNotFoundError: If the local file does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info("Uploading %s ...", path.name)

    with open(path, "rb") as f:
        uploaded = client.files.upload(
            file=models.File(file_name=path.name, content=f),
            purpose=purpose,
        )

    logger.info("Uploaded file: id=%s, name=%s", uploaded.id, uploaded.filename)
    return uploaded.id


async def upload_file_async(
    client: Mistral, file_path: str, purpose: str = "fine-tune"
) -> str:
    """Upload a file to the Mistral platform asynchronously.

    Args:
        client: Initialized Mistral client.
        file_path: Local path to the file to upload.
        purpose: File purpose (default: "fine-tune").

    Returns:
        The uploaded file's ID.

    Raises:
        FileNotFoundError: If the local file does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info("Uploading %s (async) ...", path.name)

    with open(path, "rb") as f:
        uploaded = await client.files.upload_async(
            file=models.File(file_name=path.name, content=f),
            purpose=purpose,
        )

    logger.info("Uploaded file: id=%s, name=%s", uploaded.id, uploaded.filename)
    return uploaded.id


def delete_file(client: Mistral, file_id: str) -> bool:
    """Delete a file from the Mistral platform.

    Args:
        client: Initialized Mistral client.
        file_id: ID of the file to delete.

    Returns:
        True if the file was successfully deleted.
    """
    result = client.files.delete(file_id=file_id)
    deleted = getattr(result, "deleted", True)
    if deleted:
        logger.info("Deleted file: %s", file_id)
    else:
        logger.warning("File deletion may have failed: %s", file_id)
    return deleted


def list_files(client: Mistral) -> list:
    """List all files on the Mistral platform.

    Args:
        client: Initialized Mistral client.

    Returns:
        List of file objects.
    """
    result = client.files.list()
    files = getattr(result, "data", [])
    logger.info("Found %d files", len(files))
    return files
