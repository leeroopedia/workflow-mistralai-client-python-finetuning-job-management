#!/usr/bin/env python3
"""
Clean up Mistral platform resources.

Delete uploaded files and optionally cancel running jobs.

Usage:
    python scripts/cleanup.py --file-ids FILE_ID1 FILE_ID2
    python scripts/cleanup.py --cancel-job JOB_UUID
    python scripts/cleanup.py --list-files
    python scripts/cleanup.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_client
from src.files import delete_file, list_files
from src.jobs import cancel_job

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
        "--file-ids",
        nargs="+",
        default=None,
        help="File IDs to delete",
    )
    parser.add_argument(
        "--cancel-job",
        type=str,
        default=None,
        help="Job UUID to cancel",
    )
    parser.add_argument(
        "--list-files",
        action="store_true",
        help="List all uploaded files",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Mistral API key (or set MISTRAL_API_KEY env var)",
    )
    args = parser.parse_args()

    if not args.file_ids and not args.cancel_job and not args.list_files:
        parser.error("Specify --file-ids, --cancel-job, or --list-files")

    client = create_client(api_key=args.api_key)

    if args.list_files:
        files = list_files(client)
        if not files:
            print("No files found.")
        else:
            print(f"{'File ID':<40} {'Filename':<30} {'Size (bytes)':<15}")
            print("-" * 85)
            for f in files:
                fid = getattr(f, "id", "?")
                fname = getattr(f, "filename", "?")
                size = getattr(f, "bytes", "?")
                print(f"{fid:<40} {fname:<30} {str(size):<15}")

    if args.file_ids:
        for fid in args.file_ids:
            logger.info("Deleting file %s ...", fid)
            delete_file(client, fid)
        print(f"Deleted {len(args.file_ids)} file(s).")

    if args.cancel_job:
        logger.info("Cancelling job %s ...", args.cancel_job)
        cancel_job(client, args.cancel_job)
        print(f"Cancellation requested for job {args.cancel_job}")


if __name__ == "__main__":
    main()
