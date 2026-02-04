import torch
from transformers import RobertaForSequenceClassification

from src.model import (
    build_optimizer_scheduler,
    train_model,
    evaluate_model,
    save_model,
    load_model as _load_bert_model,
)


def build_roberta_model(model_name: str = "roberta-base", num_labels: int = 2, device: str = "cpu"):
    """
    Build and initialize a RoBERTa model for sequence classification.

    This mirrors src.model.build_model but swaps in RobertaForSequenceClassification.

    Args:
        model_name: HuggingFace model name, defaults to "roberta-base".
        num_labels: Number of labels for classification (binary = 2).
        device: "cpu" or "cuda".

    Returns:
        RobertaForSequenceClassification on the requested device.
    """
    model = RobertaForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        output_attentions=False,
        output_hidden_states=False,
    )
    return model.to(device)


def load_roberta_model(save_dir: str = "models/", device: str = "cpu"):
    """
    Load a saved RoBERTa model and tokenizer from a directory created by save_model.

    This is a thin wrapper over src.model.load_model; we keep a separate name so
    rebuttal scripts remain explicitly RoBERTa-specific.
    """
    model, tokenizer_name = _load_bert_model(save_dir=save_dir, device=device)
    # The underlying loader is BERT-specific but works for RoBERTa because it
    # relies on the Transformers AutoModel-style from_pretrained API.
    return model, tokenizer_name


__all__ = [
    "build_roberta_model",
    "build_optimizer_scheduler",
    "train_model",
    "evaluate_model",
    "save_model",
    "load_roberta_model",
]


