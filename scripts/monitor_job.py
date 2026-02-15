#!/usr/bin/env python3
"""
Monitor a Mistral fine-tuning job.

Polls the job status until it reaches a terminal state
(SUCCEEDED, FAILED, or CANCELLED).

Usage:
    python scripts/monitor_job.py --job-id <JOB_UUID>
    python scripts/monitor_job.py --job-id <JOB_UUID> --poll-interval 60
    python scripts/monitor_job.py --list
    python scripts/monitor_job.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_client
from src.jobs import get_job, list_jobs, monitor_job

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
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--job-id",
        type=str,
        help="Fine-tuning job UUID to monitor",
    )
    group.add_argument(
        "--list",
        action="store_true",
        help="List all fine-tuning jobs instead of monitoring one",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=30,
        help="Seconds between status checks (default: 30)",
    )
    parser.add_argument(
        "--max-wait",
        type=int,
        default=0,
        help="Max seconds to wait, 0 = unlimited (default: 0)",
    )
    parser.add_argument(
        "--no-poll",
        action="store_true",
        help="Check status once without polling",
    )
    parser.add_argument(
        "--page",
        type=int,
        default=0,
        help="Page number when listing jobs (default: 0)",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=20,
        help="Results per page when listing jobs (default: 20)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Mistral API key (or set MISTRAL_API_KEY env var)",
    )
    args = parser.parse_args()

    client = create_client(api_key=args.api_key)

    if args.list:
        result = list_jobs(client, page=args.page, page_size=args.page_size)
        jobs = getattr(result, "data", [])
        if not jobs:
            print("No fine-tuning jobs found.")
            return
        print(f"{'Job ID':<40} {'Model':<25} {'Status':<15}")
        print("-" * 80)
        for job in jobs:
            job_id = getattr(job, "id", "?")
            model = getattr(job, "model", "?")
            status = getattr(job, "status", "?")
            print(f"{job_id:<40} {model:<25} {status:<15}")
        return

    if args.no_poll:
        job = get_job(client, args.job_id)
        status = getattr(job, "status", "UNKNOWN")
        fine_tuned_model = getattr(job, "fine_tuned_model", None)
        print(f"Job ID: {args.job_id}")
        print(f"Status: {status}")
        if fine_tuned_model:
            print(f"Fine-tuned model: {fine_tuned_model}")
        return

    final_job = monitor_job(
        client=client,
        job_id=args.job_id,
        poll_interval=args.poll_interval,
        max_wait=args.max_wait,
    )

    status = getattr(final_job, "status", "UNKNOWN")
    fine_tuned_model = getattr(final_job, "fine_tuned_model", None)
    print(f"\nFinal status: {status}")
    if fine_tuned_model:
        print(f"Fine-tuned model: {fine_tuned_model}")


if __name__ == "__main__":
    main()
