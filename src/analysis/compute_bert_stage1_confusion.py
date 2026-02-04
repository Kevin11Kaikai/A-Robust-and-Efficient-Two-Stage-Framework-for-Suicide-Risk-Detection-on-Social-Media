"""Compute BERT confusion matrix restricted to Stage 1 rows.

This utility reads a merged evaluation CSV (e.g.,
`output/merge_evaluation_0922/final_merge_eval.csv`) containing at least
the columns `true_label`, `bert_prediction`, and `processing_stage`.

It filters rows where `processing_stage == 'stage1'` and computes the
binary confusion matrix for BERT predictions against ground truth.

Artifacts are saved under `evaluation_results/run-YYYYmmdd-HHMM/` as
`bert_stage1_confusion.csv` and a minimal `config.yaml` capturing inputs.

Example:
    Run from project root:
        python -m src.analysis.compute_bert_stage1_confusion \
            --csv-path output/merge_evaluation_0922/final_merge_eval.csv

The script prints the confusion matrix and saves artifacts.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
from dataclasses import dataclass
from typing import Dict, Tuple

import pandas as pd


@dataclass(frozen=True)
class ConfusionMatrix:
    """Binary confusion matrix values.

    Attributes:
        true_negatives: Count of true label 0 predicted as 0.
        false_positives: Count of true label 0 predicted as 1.
        false_negatives: Count of true label 1 predicted as 0.
        true_positives: Count of true label 1 predicted as 1.

    Examples:
        >>> ConfusionMatrix(10, 2, 3, 15).to_dict()
        {'TN': 10, 'FP': 2, 'FN': 3, 'TP': 15}
    """

    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "TN": self.true_negatives,
            "FP": self.false_positives,
            "FN": self.false_negatives,
            "TP": self.true_positives,
        }


def compute_bert_stage1_confusion(csv_path: str) -> ConfusionMatrix:
    """Compute confusion matrix for BERT on Stage 1 rows.

    Args:
        csv_path: Path to the merged evaluation CSV with required columns
            `true_label`, `bert_prediction`, `processing_stage`.

    Returns:
        ConfusionMatrix with TN, FP, FN, TP counts.

    Raises:
        FileNotFoundError: If the CSV is missing.
        ValueError: If required columns are missing or empty after filtering.

    Examples:
        >>> # Suppose `df.csv` has the required columns
        >>> # compute_bert_stage1_confusion('df.csv')  # doctest: +SKIP
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required = {"true_label", "bert_prediction", "processing_stage"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns in CSV: {sorted(missing)}"
        )

    stage1 = df[df["processing_stage"].astype(str).str.lower() == "stage1"].copy()
    if stage1.empty:
        raise ValueError("No rows with processing_stage == 'stage1'.")

    # Coerce labels to integers (handles possible floats/strings like '1.0')
    y_true = stage1["true_label"].astype(float).astype(int)
    y_pred = stage1["bert_prediction"].astype(float).astype(int)

    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())

    return ConfusionMatrix(tn, fp, fn, tp)


def _save_artifacts(cm: ConfusionMatrix, csv_path: str, run_dir: str) -> None:
    os.makedirs(run_dir, exist_ok=True)

    # Save confusion matrix as a one-row CSV for easy reading
    out_csv = os.path.join(run_dir, "bert_stage1_confusion.csv")
    pd.DataFrame([cm.to_dict()]).to_csv(out_csv, index=False)

    # Save minimal config to support reproducibility
    config_yaml = os.path.join(run_dir, "config.yaml")
    timestamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(config_yaml, "w", encoding="utf-8") as f:
        f.write("input_csv: \"%s\"\n" % csv_path.replace("\\", "/"))
        f.write("stage_filter: \"stage1\"\n")
        f.write("generated_at: \"%s\"\n" % timestamp)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute confusion matrix for BERT restricted to Stage 1 rows "
            "from a merged evaluation CSV."
        )
    )
    parser.add_argument(
        "--csv-path",
        required=True,
        help="Path to the merged evaluation CSV (e.g., output/.../final_merge_eval.csv)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help=(
            "If set, save artifacts to evaluation_results/run-YYYYmmdd-HHMM/. "
            "Always recommended when reporting results."
        ),
    )

    args = parser.parse_args()
    cm = compute_bert_stage1_confusion(args.csv_path)

    print("BERT Stage 1 Confusion Matrix (TN, FP, FN, TP):")
    print(cm.to_dict())

    if args.save:
        run_stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M")
        run_dir = os.path.join("evaluation_results", f"run-{run_stamp}")
        _save_artifacts(cm, args.csv_path, run_dir)
        print(f"Artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()


