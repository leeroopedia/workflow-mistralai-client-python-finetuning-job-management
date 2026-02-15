#!/usr/bin/env python3
"""
Upload training and validation datasets to Mistral.

Validates JSONL format, uploads files, and prints file IDs
for use in fine-tuning job creation.

Usage:
    python scripts/upload_data.py --training-file data/examples/training.jsonl
    python scripts/upload_data.py --training-file train.jsonl --validation-file val.jsonl
    python scripts/upload_data.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_client
from src.data_prep import validate_jsonl
from src.files import upload_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--training-file",
        type=str,
        required=True,
        help="Path to training JSONL file",
    )
    parser.add_argument(
        "--validation-file",
        type=str,
        default=None,
        help="Path to validation JSONL file (optional)",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip JSONL format validation before upload",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Mistral API key (or set MISTRAL_API_KEY env var)",
    )
    args = parser.parse_args()

    files_to_upload: list[str] = [args.training_file]
    if args.validation_file:
        files_to_upload.append(args.validation_file)

    # Validate files
    if not args.skip_validation:
        for fp in files_to_upload:
            logger.info("Validating %s ...", fp)
            result = validate_jsonl(fp)
            if not result["valid"]:
                logger.error("Validation failed for %s:", fp)
                for err in result["errors"]:
                    logger.error("  %s", err)
                sys.exit(1)
            logger.info("Valid: %d examples", result["total_lines"])

    # Upload files
    client = create_client(api_key=args.api_key)

    training_id = upload_file(client, args.training_file)
    print(f"Training file ID: {training_id}")

    if args.validation_file:
        validation_id = upload_file(client, args.validation_file)
        print(f"Validation file ID: {validation_id}")

    logger.info("Upload complete!")


if __name__ == "__main__":
    main()
