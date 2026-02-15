"""
Training data preparation and validation.

Provides utilities for creating, validating, and inspecting
JSONL datasets used for Mistral fine-tuning jobs.
"""

import json
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def validate_jsonl(file_path: str) -> dict[str, Any]:
    """Validate a JSONL file for fine-tuning compatibility.

    Checks that each line is valid JSON with the expected
    message structure for instruction tuning.

    Args:
        file_path: Path to the JSONL file to validate.

    Returns:
        Dictionary with validation results:
            - valid (bool): Whether the file is valid
            - total_lines (int): Number of lines in the file
            - errors (list): List of error descriptions
            - warnings (list): List of warning descriptions

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    errors: list[str] = []
    warnings: list[str] = []
    total_lines = 0
    valid_roles = {"system", "user", "assistant"}

    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            total_lines += 1

            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"Line {line_num}: Invalid JSON - {e}")
                continue

            if "messages" not in record:
                errors.append(f"Line {line_num}: Missing 'messages' key")
                continue

            messages = record["messages"]
            if not isinstance(messages, list) or len(messages) == 0:
                errors.append(f"Line {line_num}: 'messages' must be a non-empty list")
                continue

            for i, msg in enumerate(messages):
                if "role" not in msg:
                    errors.append(
                        f"Line {line_num}, message {i}: Missing 'role' key"
                    )
                elif msg["role"] not in valid_roles:
                    errors.append(
                        f"Line {line_num}, message {i}: Invalid role '{msg['role']}'"
                    )
                if "content" not in msg:
                    errors.append(
                        f"Line {line_num}, message {i}: Missing 'content' key"
                    )

            # Check for assistant response
            has_assistant = any(m.get("role") == "assistant" for m in messages)
            if not has_assistant:
                warnings.append(
                    f"Line {line_num}: No assistant message found"
                )

    is_valid = len(errors) == 0
    result = {
        "valid": is_valid,
        "total_lines": total_lines,
        "errors": errors,
        "warnings": warnings,
    }

    if is_valid:
        logger.info(
            "Validation passed: %d examples in %s", total_lines, file_path
        )
    else:
        logger.warning(
            "Validation failed for %s: %d errors", file_path, len(errors)
        )

    return result


def create_example_dataset(
    output_path: str,
    system_prompt: str = "You are a helpful assistant.",
    examples: Optional[list[dict[str, str]]] = None,
) -> str:
    """Create a sample JSONL dataset for fine-tuning.

    Args:
        output_path: Path where the JSONL file will be written.
        system_prompt: System prompt to include in each example.
        examples: List of dicts with 'user' and 'assistant' keys.
            If None, creates a small default dataset.

    Returns:
        The output file path.
    """
    if examples is None:
        examples = [
            {
                "user": "What is machine learning?",
                "assistant": "Machine learning is a subset of artificial intelligence "
                "that enables systems to learn and improve from experience "
                "without being explicitly programmed.",
            },
            {
                "user": "Explain neural networks briefly.",
                "assistant": "Neural networks are computing systems inspired by "
                "biological neural networks. They consist of layers of "
                "interconnected nodes that process information using "
                "connectionist approaches to computation.",
            },
        ]

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for example in examples:
            record = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": example["user"]},
                    {"role": "assistant", "content": example["assistant"]},
                ]
            }
            f.write(json.dumps(record) + "\n")

    logger.info("Created dataset with %d examples at %s", len(examples), output_path)
    return output_path
