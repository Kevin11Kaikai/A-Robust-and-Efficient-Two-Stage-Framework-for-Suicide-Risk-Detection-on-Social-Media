"""
RoBERTa-specific dataset helpers for rebuttal experiments.

These are thin re-exports of the core BERT dataset utilities in src.dataset so
that the rebuttal code can live under src_rebuttal/ while still sharing the
exact same preprocessing and batching logic.
"""

from src.dataset import SuicideDetectionDataset, create_data_loader

__all__ = ["SuicideDetectionDataset", "create_data_loader"]


