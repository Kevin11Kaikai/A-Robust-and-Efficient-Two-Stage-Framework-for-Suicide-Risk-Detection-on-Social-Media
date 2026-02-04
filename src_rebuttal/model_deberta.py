import torch
from transformers import DebertaV2ForSequenceClassification

from src.model import (
    build_optimizer_scheduler,
    train_model,
    evaluate_model,
    save_model,
    load_model as _load_bert_model,
)


def build_deberta_model(model_name: str = "microsoft/deberta-v3-base", num_labels: int = 2, device: str = "cpu"):
    """
    Build and initialize a DeBERTa-v3 model for sequence classification.

    This mirrors src.model.build_model but swaps in DebertaV2ForSequenceClassification.

    Args:
        model_name: HuggingFace model name, defaults to "microsoft/deberta-v3-base".
        num_labels: Number of labels for classification (binary = 2).
        device: "cpu" or "cuda".

    Returns:
        DebertaV2ForSequenceClassification on the requested device.
    """
    model = DebertaV2ForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        output_attentions=False,
        output_hidden_states=False,
        use_safetensors=True,  # Use safetensors to avoid PyTorch 2.6+ requirement
    )
    return model.to(device)


def load_deberta_model(save_dir: str = "models/", device: str = "cpu"):
    """
    Load a saved DeBERTa model and tokenizer from a directory created by save_model.

    This is a thin wrapper over src.model.load_model; we keep a separate name so
    rebuttal scripts remain explicitly DeBERTa-specific.
    """
    model, tokenizer_name = _load_bert_model(save_dir=save_dir, device=device)
    # The underlying loader is BERT-specific but works for DeBERTa because it
    # relies on the Transformers AutoModel-style from_pretrained API.
    return model, tokenizer_name


__all__ = [
    "build_deberta_model",
    "build_optimizer_scheduler",
    "train_model",
    "evaluate_model",
    "save_model",
    "load_deberta_model",
]

