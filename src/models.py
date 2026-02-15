"""
Fine-tuned model management.

Provides functions for listing, retrieving, and inspecting
fine-tuned models on the Mistral platform.
"""

import logging
from typing import Any, Optional

from mistralai import Mistral

logger = logging.getLogger(__name__)


def list_models(client: Mistral) -> list:
    """List all available models, including fine-tuned ones.

    Args:
        client: Initialized Mistral client.

    Returns:
        List of model objects.
    """
    result = client.models.list()
    models_list = getattr(result, "data", [])
    logger.info("Found %d models", len(models_list))
    return models_list


def get_model(client: Mistral, model_id: str) -> Any:
    """Retrieve details of a specific model.

    Args:
        client: Initialized Mistral client.
        model_id: ID of the model to retrieve.

    Returns:
        The model detail object.
    """
    model = client.models.retrieve(model_id=model_id)
    logger.info("Retrieved model: %s", model_id)
    return model


def find_finetuned_models(client: Mistral, prefix: Optional[str] = None) -> list:
    """Find fine-tuned models, optionally filtering by name prefix.

    Args:
        client: Initialized Mistral client.
        prefix: Optional prefix to filter model IDs by.

    Returns:
        List of model objects that are fine-tuned.
    """
    all_models = list_models(client)
    finetuned = []

    for model in all_models:
        model_id = getattr(model, "id", "")
        # Fine-tuned models typically contain "ft:" or the custom suffix
        is_ft = "ft:" in model_id or (prefix and model_id.startswith(prefix))
        if is_ft:
            finetuned.append(model)

    logger.info("Found %d fine-tuned models", len(finetuned))
    return finetuned
