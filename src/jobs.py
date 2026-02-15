"""
Fine-tuning job creation, monitoring, and lifecycle management.

Provides functions for creating fine-tuning jobs, polling their
status, and managing their lifecycle (start, cancel).
"""

import logging
import time
from typing import Any, Optional

from mistralai import Mistral, models

logger = logging.getLogger(__name__)


def create_job(
    client: Mistral,
    model: str,
    training_file_ids: list[str],
    validation_file_ids: Optional[list[str]] = None,
    training_steps: int = 10,
    learning_rate: float = 0.0001,
    warmup_fraction: Optional[float] = None,
    suffix: Optional[str] = None,
    auto_start: bool = True,
) -> Any:
    """Create a fine-tuning job.

    Args:
        client: Initialized Mistral client.
        model: Base model name (e.g., "open-mistral-7b").
        training_file_ids: List of uploaded training file IDs.
        validation_file_ids: Optional list of validation file IDs.
        training_steps: Number of training steps.
        learning_rate: Learning rate for training.
        warmup_fraction: Fraction of steps for learning rate warmup.
        suffix: Custom suffix for the fine-tuned model name.
        auto_start: Whether to automatically start the job.

    Returns:
        The created job object.
    """
    training_files = [
        {"file_id": fid, "weight": 1} for fid in training_file_ids
    ]

    hp_kwargs: dict = {
        "training_steps": training_steps,
        "learning_rate": learning_rate,
    }
    if warmup_fraction is not None:
        hp_kwargs["warmup_fraction"] = warmup_fraction

    hyperparameters = models.CompletionTrainingParametersIn(**hp_kwargs)

    create_kwargs: dict = {
        "model": model,
        "training_files": training_files,
        "hyperparameters": hyperparameters,
        "auto_start": auto_start,
    }
    if validation_file_ids:
        create_kwargs["validation_files"] = validation_file_ids
    if suffix:
        create_kwargs["suffix"] = suffix

    logger.info(
        "Creating fine-tuning job: model=%s, training_files=%d, steps=%d",
        model,
        len(training_file_ids),
        training_steps,
    )

    job = client.fine_tuning.jobs.create(**create_kwargs)

    job_id = getattr(job, "id", "unknown")
    logger.info("Created job: %s", job_id)
    return job


def get_job(client: Mistral, job_id: str) -> Any:
    """Retrieve details of a fine-tuning job.

    Args:
        client: Initialized Mistral client.
        job_id: The fine-tuning job UUID.

    Returns:
        The job detail object.
    """
    job = client.fine_tuning.jobs.get(job_id=job_id)
    status = getattr(job, "status", "unknown")
    logger.info("Job %s status: %s", job_id, status)
    return job


def list_jobs(
    client: Mistral,
    page: int = 0,
    page_size: int = 100,
    status: Optional[str] = None,
    model: Optional[str] = None,
) -> Any:
    """List fine-tuning jobs with optional filtering.

    Args:
        client: Initialized Mistral client.
        page: Page number (0-indexed).
        page_size: Number of results per page.
        status: Filter by job status.
        model: Filter by model name.

    Returns:
        List of job objects.
    """
    kwargs: dict = {"page": page, "page_size": page_size}
    if status:
        kwargs["status"] = status
    if model:
        kwargs["model"] = model

    result = client.fine_tuning.jobs.list(**kwargs)
    logger.info("Listed jobs (page=%d)", page)
    return result


def monitor_job(
    client: Mistral,
    job_id: str,
    poll_interval: int = 30,
    max_wait: int = 0,
) -> Any:
    """Poll a fine-tuning job until it reaches a terminal state.

    Terminal states: SUCCEEDED, FAILED, CANCELLED.

    Args:
        client: Initialized Mistral client.
        job_id: The fine-tuning job UUID.
        poll_interval: Seconds between status checks.
        max_wait: Maximum seconds to wait (0 = no limit).

    Returns:
        The final job object.
    """
    terminal_states = {"SUCCEEDED", "FAILED", "CANCELLED"}
    elapsed = 0

    logger.info("Monitoring job %s (poll every %ds)...", job_id, poll_interval)

    while True:
        job = client.fine_tuning.jobs.get(job_id=job_id)
        status = getattr(job, "status", "UNKNOWN")

        logger.info("Job %s: status=%s (elapsed=%ds)", job_id, status, elapsed)

        if status.upper() in terminal_states:
            logger.info("Job %s reached terminal state: %s", job_id, status)
            return job

        if max_wait > 0 and elapsed >= max_wait:
            logger.warning(
                "Timed out waiting for job %s after %ds (status=%s)",
                job_id,
                elapsed,
                status,
            )
            return job

        time.sleep(poll_interval)
        elapsed += poll_interval


def cancel_job(client: Mistral, job_id: str) -> Any:
    """Cancel a running or queued fine-tuning job.

    Args:
        client: Initialized Mistral client.
        job_id: The fine-tuning job UUID.

    Returns:
        The updated job object.
    """
    logger.info("Cancelling job %s ...", job_id)
    result = client.fine_tuning.jobs.cancel(job_id=job_id)
    logger.info("Job %s cancellation requested", job_id)
    return result


def start_job(client: Mistral, job_id: str) -> Any:
    """Manually start a queued fine-tuning job.

    Args:
        client: Initialized Mistral client.
        job_id: The fine-tuning job UUID.

    Returns:
        The updated job object.
    """
    logger.info("Starting job %s ...", job_id)
    result = client.fine_tuning.jobs.start(job_id=job_id)
    logger.info("Job %s start requested", job_id)
    return result
