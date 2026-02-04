"""
RoBERTa-specific preprocessing helpers for rebuttal experiments.

This module simply reuses the existing text preprocessing and feature
engineering from src.preprocess to ensure perfect consistency with the
original BERT pipeline.
"""

from src.preprocess import (  # noqa: F401
    preprocess_text,
    engineer_features,
    SUICIDE_INDICATORS,
    FIRST_PERSON_PRONOUNS,
)

__all__ = [
    "preprocess_text",
    "engineer_features",
    "SUICIDE_INDICATORS",
    "FIRST_PERSON_PRONOUNS",
]


