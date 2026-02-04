"""Compute suicide vs non-suicide distribution by stage and source.

Inputs:
- CSV: final merged evaluation file containing columns:
  - `true_label` (1=suicide, 0=non-suicide)
  - `processing_stage` (e.g., 'stage1' or 'stage2')
  - `source` ('Suicide_Detection' or 'implicit_suicide')

Outputs (printed and optional CSV):
- stage1 Suicide_Detection: num_suicide, num_non_suicide
- stage1 implicit_suicide: num_suicide, num_non_suicide
- stage2 Suicide_Detection: num_suicide, num_non_suicide
- stage2 implicit_suicide: num_suicide, num_non_suicide

Usage:
    python -m src.analysis.stage_source_distribution \
        --csv-path output/merge_evaluation_0922/final_merge_eval.csv --save
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
from typing import Dict, Tuple

import pandas as pd


def compute_stage_source_distribution(csv_path: str) -> pd.DataFrame:
    """Compute suicide/non-suicide counts per (stage, source).

    Returns a DataFrame with columns:
        - processing_stage
        - source
        - num_suicide
        - num_non_suicide
        - total
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"true_label", "processing_stage", "source"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Normalize
    df["processing_stage"] = df["processing_stage"].astype(str).str.lower()
    df["source"] = df["source"].astype(str)
    df["true_label"] = df["true_label"].astype(float).astype(int)

    # Group and pivot counts
    grouped = (
        df.groupby(["processing_stage", "source", "true_label"]).size().reset_index(name="count")
    )

    # Pivot to suicide/non-suicide columns
    pivot = grouped.pivot_table(
        index=["processing_stage", "source"],
        columns="true_label",
        values="count",
        fill_value=0,
        aggfunc="sum",
    ).reset_index()

    # Map columns
    # Rename count columns 0->num_non_suicide, 1->num_suicide
    pivot = pivot.rename(columns={0: "num_non_suicide", 1: "num_suicide"})

    # Ensure both columns exist
    if "num_non_suicide" not in pivot.columns:
        pivot["num_non_suicide"] = 0
    if "num_suicide" not in pivot.columns:
        pivot["num_suicide"] = 0

    pivot["total"] = pivot["num_non_suicide"] + pivot["num_suicide"]

    # Order rows for readability
    stage_order = {"stage1": 0, "stage2": 1}
    source_order = {"Suicide_Detection": 0, "implicit_suicide": 1}
    pivot["_sord_stage"] = pivot["processing_stage"].map(stage_order).fillna(99)
    pivot["_sord_source"] = pivot["source"].map(source_order).fillna(99)
    pivot = pivot.sort_values(["_sord_stage", "_sord_source"]).drop(columns=["_sord_stage", "_sord_source"]).reset_index(drop=True)

    return pivot


def _save_artifacts(dist_df: pd.DataFrame, csv_path: str, run_dir: str) -> None:
    os.makedirs(run_dir, exist_ok=True)
    out_csv = os.path.join(run_dir, "stage_source_distribution.csv")
    dist_df.to_csv(out_csv, index=False)
    # Save a minimal config
    with open(os.path.join(run_dir, "config.txt"), "w", encoding="utf-8") as f:
        f.write(f"input_csv: {csv_path}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute suicide vs non-suicide distribution by stage and source")
    parser.add_argument("--csv-path", required=True, help="Path to final_merge_eval.csv")
    parser.add_argument("--save", action="store_true", help="Save results under evaluation_results/run-YYYYmmdd-HHMM/")

    args = parser.parse_args()
    dist_df = compute_stage_source_distribution(args.csv_path)

    # Pretty print
    def print_row(stage: str, source: str, row: pd.Series) -> None:
        print(f"{stage} {source}: suicide={int(row['num_suicide'])} non-suicide={int(row['num_non_suicide'])}")

    print("Distribution by stage and source:")
    for stage in ["stage1", "stage2"]:
        for source in ["Suicide_Detection", "implicit_suicide"]:
            match = dist_df[(dist_df["processing_stage"] == stage) & (dist_df["source"] == source)]
            if len(match) == 1:
                print_row(stage, source, match.iloc[0])
            else:
                print(f"{stage} {source}: suicide=1 non-suicide=0")

    if args.save:
        run_stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M")
        run_dir = os.path.join("evaluation_results", f"run-{run_stamp}")
        _save_artifacts(dist_df, args.csv_path, run_dir)
        print(f"\nSaved to: {run_dir}")


if __name__ == "__main__":
    main()


