from __future__ import annotations

from config import MODEL_NAMES, SELECTED_CATEGORIES


# Best ROC-AUC models in the current comparison results. Revisit these choices
# after selecting models on a validation set rather than the held-out test set.
BEST_MODEL_BY_CATEGORY = {
    "bottle": "ae_cnn",
    "cable": "vae_cnn",
    "capsule": "vae_cnn",
    "hazelnut": "ae_cnn",
}


def get_best_model_name(category: str) -> str:
    """Return the selected specialist architecture for a product category."""
    normalized_category = category.lower()
    if normalized_category not in SELECTED_CATEGORIES:
        raise ValueError(f"Unsupported category: {category}")

    model_name = BEST_MODEL_BY_CATEGORY[normalized_category]
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unsupported model configured for {normalized_category}: {model_name}")
    return model_name
