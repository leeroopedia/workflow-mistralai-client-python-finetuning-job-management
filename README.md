# Mistral Fine-Tuning Job Management

> End-to-end workflow for fine-tuning Mistral AI models: prepare data, upload datasets, create and monitor training jobs, and manage the resulting models.

## Overview

### What is this?

This project provides a structured workflow for fine-tuning Mistral AI language models using the official Python SDK. It handles the complete lifecycle from preparing your training data in JSONL format through uploading datasets, launching training jobs with configurable hyperparameters, monitoring progress, and managing the resulting fine-tuned models.

### Why use this?

Fine-tuning a language model through the Mistral API involves coordinating multiple API calls across different services (Files API, Fine-Tuning Jobs API, Models API) with proper error handling and progress monitoring. This workflow packages all those steps into a single configurable pipeline, so you can go from raw training data to a fine-tuned model with one command.

### When to use this?

Use this workflow when prompt engineering alone isn't achieving the behavior you need from a Mistral model, and you have a curated dataset of instruction-response pairs for supervised fine-tuning.

**Example use cases:**
- Adapting a base Mistral model to a specific domain (legal, medical, technical)
- Training a model to follow a particular response style or format
- Creating a specialized assistant with consistent behavior on domain-specific tasks

---

## Quick Start

### Prerequisites

- Python 3.10+
- A [Mistral AI API key](https://console.mistral.ai/)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mistralai-client-python-finetuning-job-management.git
cd workflow-mistralai-client-python-finetuning-job-management
pip install -r requirements.txt
```

### Set your API key

```bash
export MISTRAL_API_KEY="your-api-key-here"
```

### Basic Usage

Run the full pipeline with the included example data:

```bash
python scripts/run_finetuning.py --config config/default.yaml
```

Or specify files directly:

```bash
python scripts/run_finetuning.py \
    --training-file data/examples/training.jsonl \
    --model open-mistral-7b \
    --training-steps 10
```

---

## Project Structure

```
workflow-mistralai-client-python-finetuning-job-management/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters and settings
├── data/
│   └── examples/
│       ├── training.jsonl         # Example training dataset
│       └── validation.jsonl       # Example validation dataset
├── src/
│   ├── __init__.py
│   ├── client.py                  # Mistral client initialization
│   ├── data_prep.py               # JSONL validation and dataset creation
│   ├── files.py                   # File upload/download/delete operations
│   ├── jobs.py                    # Fine-tuning job lifecycle management
│   └── models.py                  # Fine-tuned model listing and retrieval
├── scripts/
│   ├── run_finetuning.py          # Full pipeline entry point
│   ├── upload_data.py             # Upload datasets independently
│   ├── monitor_job.py             # Monitor or list running jobs
│   └── cleanup.py                 # Delete files and cancel jobs
└── tests/
    └── test_data_prep.py          # Tests for data validation logic
```

**Why this structure?** This is an ML training workflow, so the code is organized by pipeline stage: data preparation, file management, job orchestration, and model management. The `scripts/` directory provides standalone entry points for each stage, while `src/` contains the reusable logic. Configuration is separated into `config/` so hyperparameters can be versioned alongside code.

---

## Configuration

Edit `config/default.yaml` to customize the fine-tuning pipeline:

```yaml
model: "open-mistral-7b"
hyperparameters:
  training_steps: 10
  learning_rate: 0.0001
  warmup_fraction: 0.05
data:
  training_file: "data/examples/training.jsonl"
  validation_file: "data/examples/validation.jsonl"
job:
  auto_start: true
  poll_interval: 30
cleanup_files_after: false
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model` | Base Mistral model to fine-tune | `open-mistral-7b` |
| `hyperparameters.training_steps` | Number of training steps | `10` |
| `hyperparameters.learning_rate` | Learning rate | `0.0001` |
| `hyperparameters.warmup_fraction` | Fraction of steps for LR warmup | `0.05` |
| `job.auto_start` | Start training immediately after creation | `true` |
| `job.poll_interval` | Seconds between status checks | `30` |
| `cleanup_files_after` | Delete uploaded files after completion | `false` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Training Data

Create a JSONL file where each line is a JSON object with a `messages` array:

```json
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "What is Python?"}, {"role": "assistant", "content": "Python is a programming language."}]}
```

Validate your data before uploading:

```bash
python -c "
import sys; sys.path.insert(0, '.')
from src.data_prep import validate_jsonl
result = validate_jsonl('your_data.jsonl')
print('Valid' if result['valid'] else 'Invalid')
for e in result['errors']: print(f'  ERROR: {e}')
"
```

#### 2. Upload Datasets

```bash
python scripts/upload_data.py \
    --training-file data/examples/training.jsonl \
    --validation-file data/examples/validation.jsonl
```

This prints the file IDs needed for job creation.

#### 3. Run the Full Pipeline

```bash
python scripts/run_finetuning.py --config config/default.yaml
```

Or with CLI overrides:

```bash
python scripts/run_finetuning.py \
    --training-file data/examples/training.jsonl \
    --model open-mistral-7b \
    --training-steps 50 \
    --learning-rate 0.00005 \
    --suffix my-custom-model \
    --cleanup
```

#### 4. Monitor an Existing Job

```bash
# Check status once
python scripts/monitor_job.py --job-id <JOB_UUID> --no-poll

# Poll until completion
python scripts/monitor_job.py --job-id <JOB_UUID> --poll-interval 60

# List all jobs
python scripts/monitor_job.py --list
```

#### 5. Clean Up Resources

```bash
# List uploaded files
python scripts/cleanup.py --list-files

# Delete specific files
python scripts/cleanup.py --file-ids FILE_ID_1 FILE_ID_2

# Cancel a running job
python scripts/cleanup.py --cancel-job <JOB_UUID>
```

### Advanced Options

All scripts support `--help` for full option listing:

```bash
python scripts/run_finetuning.py --help
python scripts/upload_data.py --help
python scripts/monitor_job.py --help
python scripts/cleanup.py --help
```

| Flag | Script | Description |
|------|--------|-------------|
| `--no-monitor` | `run_finetuning.py` | Create job without waiting for completion |
| `--cleanup` | `run_finetuning.py` | Delete uploaded files after job finishes |
| `--skip-validation` | `upload_data.py` | Skip JSONL validation before upload |
| `--no-poll` | `monitor_job.py` | Check status once instead of polling |
| `--api-key` | All scripts | Pass API key directly (alternative to env var) |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses type hints throughout. To check types:

```bash
pip install mypy
mypy src/
```

---

## References

- [Mistral AI Python Client](https://github.com/mistralai/client-python) - Official SDK
- [Mistral AI Documentation](https://docs.mistral.ai) - API reference and guides
- [Mistral Fine-Tuning Guide](https://docs.mistral.ai/capabilities/finetuning/) - Fine-tuning documentation

---

## License

MIT
