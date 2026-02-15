"""Tests for training data preparation and validation."""

import json
import tempfile
from pathlib import Path

from src.data_prep import create_example_dataset, validate_jsonl


def test_validate_valid_jsonl():
    """Valid JSONL should pass validation."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        record = {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        }
        f.write(json.dumps(record) + "\n")
        f.flush()

        result = validate_jsonl(f.name)
        assert result["valid"] is True
        assert result["total_lines"] == 1
        assert len(result["errors"]) == 0


def test_validate_invalid_json():
    """Invalid JSON should be reported as an error."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write("not valid json\n")
        f.flush()

        result = validate_jsonl(f.name)
        assert result["valid"] is False
        assert len(result["errors"]) == 1


def test_validate_missing_messages_key():
    """Records without 'messages' key should fail."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write(json.dumps({"text": "hello"}) + "\n")
        f.flush()

        result = validate_jsonl(f.name)
        assert result["valid"] is False


def test_validate_missing_assistant():
    """Records without assistant message should generate a warning."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        record = {
            "messages": [
                {"role": "user", "content": "Hello"},
            ]
        }
        f.write(json.dumps(record) + "\n")
        f.flush()

        result = validate_jsonl(f.name)
        assert result["valid"] is True
        assert len(result["warnings"]) == 1


def test_validate_example_data():
    """The included example training data should be valid."""
    training_path = Path(__file__).resolve().parent.parent / "data" / "examples" / "training.jsonl"
    if training_path.exists():
        result = validate_jsonl(str(training_path))
        assert result["valid"] is True
        assert result["total_lines"] > 0


def test_create_example_dataset():
    """create_example_dataset should produce a valid JSONL file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = str(Path(tmpdir) / "test_output.jsonl")
        create_example_dataset(output_path)

        result = validate_jsonl(output_path)
        assert result["valid"] is True
        assert result["total_lines"] == 2
