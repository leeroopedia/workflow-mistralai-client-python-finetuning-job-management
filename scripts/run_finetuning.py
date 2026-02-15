#!/usr/bin/env python3
"""
Run the complete Mistral fine-tuning pipeline.

Executes all steps: validate data, upload files, create job,
monitor progress, and optionally clean up.

Usage:
    python scripts/run_finetuning.py --config config/default.yaml
    python scripts/run_finetuning.py --training-file data/train.jsonl --model open-mistral-7b
    python scripts/run_finetuning.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_client
from src.data_prep import validate_jsonl
from src.files import delete_file, upload_file
from src.jobs import create_job, monitor_job

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--training-file",
        type=str,
        default=None,
        help="Path to training JSONL file (overrides config)",
    )
    parser.add_argument(
        "--validation-file",
        type=str,
        default=None,
        help="Path to validation JSONL file (overrides config)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Base model name (overrides config)",
    )
    parser.add_argument(
        "--training-steps",
        type=int,
        default=None,
        help="Number of training steps (overrides config)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Learning rate (overrides config)",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default=None,
        help="Custom suffix for the fine-tuned model name",
    )
    parser.add_argument(
        "--no-monitor",
        action="store_true",
        help="Don't wait for job completion; exit after creation",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete uploaded files after job completes",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Mistral API key (or set MISTRAL_API_KEY env var)",
    )
    args = parser.parse_args()

    # Load config
    config_path = args.config or "config/default.yaml"
    config: dict = {}
    if Path(config_path).exists():
        config = load_config(config_path)
        logger.info("Loaded config from %s", config_path)

    # Resolve parameters (CLI overrides config)
    training_file = args.training_file or config.get("data", {}).get("training_file")
    validation_file = args.validation_file or config.get("data", {}).get("validation_file")
    model = args.model or config.get("model", "open-mistral-7b")
    hp = config.get("hyperparameters", {})
    training_steps = args.training_steps or hp.get("training_steps", 10)
    learning_rate = args.learning_rate or hp.get("learning_rate", 0.0001)
    warmup_fraction = hp.get("warmup_fraction")
    suffix = args.suffix or config.get("suffix")
    job_config = config.get("job", {})
    auto_start = job_config.get("auto_start", True)
    poll_interval = job_config.get("poll_interval", 30)
    max_wait = job_config.get("max_wait", 0)
    cleanup = args.cleanup or config.get("cleanup_files_after", False)

    if not training_file:
        parser.error("Training file is required (--training-file or in config)")

    # Step 1: Validate training data
    logger.info("=" * 60)
    logger.info("Step 1: Validating training data")
    logger.info("=" * 60)

    result = validate_jsonl(training_file)
    if not result["valid"]:
        logger.error("Training data validation failed:")
        for err in result["errors"]:
            logger.error("  %s", err)
        sys.exit(1)
    logger.info("Training data: %d valid examples", result["total_lines"])

    if validation_file and Path(validation_file).exists():
        val_result = validate_jsonl(validation_file)
        if not val_result["valid"]:
            logger.error("Validation data validation failed:")
            for err in val_result["errors"]:
                logger.error("  %s", err)
            sys.exit(1)
        logger.info("Validation data: %d valid examples", val_result["total_lines"])

    # Step 2: Upload files
    logger.info("=" * 60)
    logger.info("Step 2: Uploading dataset files")
    logger.info("=" * 60)

    client = create_client(api_key=args.api_key)
    uploaded_file_ids: list[str] = []

    training_file_id = upload_file(client, training_file)
    uploaded_file_ids.append(training_file_id)
    logger.info("Training file ID: %s", training_file_id)

    validation_file_ids: list[str] = []
    if validation_file and Path(validation_file).exists():
        val_file_id = upload_file(client, validation_file)
        uploaded_file_ids.append(val_file_id)
        validation_file_ids.append(val_file_id)
        logger.info("Validation file ID: %s", val_file_id)

    # Step 3: Create fine-tuning job
    logger.info("=" * 60)
    logger.info("Step 3: Creating fine-tuning job")
    logger.info("=" * 60)

    job = create_job(
        client=client,
        model=model,
        training_file_ids=[training_file_id],
        validation_file_ids=validation_file_ids or None,
        training_steps=training_steps,
        learning_rate=learning_rate,
        warmup_fraction=warmup_fraction,
        suffix=suffix,
        auto_start=auto_start,
    )

    job_id = getattr(job, "id", "unknown")
    logger.info("Job created: %s", job_id)

    # Dry-run info if available
    trained_tokens = getattr(job, "trained_tokens", None)
    metadata = getattr(job, "metadata", None)
    if trained_tokens:
        logger.info("Estimated trained tokens: %s", trained_tokens)
    if metadata:
        cost = getattr(metadata, "cost", None)
        currency = getattr(metadata, "cost_currency", None)
        duration = getattr(metadata, "expected_duration_seconds", None)
        if cost is not None:
            logger.info("Estimated cost: %s %s", cost, currency or "")
        if duration is not None:
            logger.info("Estimated duration: %ss", duration)

    # Step 4: Monitor job (optional)
    if not args.no_monitor:
        logger.info("=" * 60)
        logger.info("Step 4: Monitoring job progress")
        logger.info("=" * 60)

        final_job = monitor_job(
            client=client,
            job_id=job_id,
            poll_interval=poll_interval,
            max_wait=max_wait,
        )

        final_status = getattr(final_job, "status", "UNKNOWN")
        fine_tuned_model = getattr(final_job, "fine_tuned_model", None)

        logger.info("Final status: %s", final_status)
        if fine_tuned_model:
            logger.info("Fine-tuned model: %s", fine_tuned_model)
    else:
        logger.info("Skipping monitoring (--no-monitor). Job ID: %s", job_id)

    # Step 5: Clean up (optional)
    if cleanup:
        logger.info("=" * 60)
        logger.info("Step 5: Cleaning up uploaded files")
        logger.info("=" * 60)
        for fid in uploaded_file_ids:
            delete_file(client, fid)

    logger.info("=" * 60)
    logger.info("Pipeline complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
