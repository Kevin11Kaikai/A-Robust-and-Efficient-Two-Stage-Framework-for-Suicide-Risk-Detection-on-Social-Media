"""Merge confusion matrices from Stage 1 and Stage 2 for Suicide Detection dataset.

This script combines the confusion matrices from both stages to compute overall
performance metrics for the complete Suicide Detection dataset.

Usage:
    python -m src.analysis.merge_sd_confusion_matrices
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
from dataclasses import dataclass
from typing import Dict

import pandas as pd


@dataclass(frozen=True)
class MergedResults:
    """Results from merging Stage 1 and Stage 2 confusion matrices."""
    
    stage1_confusion_matrix: Dict[str, int]
    stage2_confusion_matrix: Dict[str, int]
    merged_confusion_matrix: Dict[str, int]
    merged_metrics: Dict[str, float]
    stage1_sample_count: int
    stage2_sample_count: int
    total_sample_count: int


def compute_metrics_from_confusion(cm: Dict[str, int]) -> Dict[str, float]:
    """Compute classification metrics from confusion matrix."""
    tn, fp, fn, tp = cm["TN"], cm["FP"], cm["FN"], cm["TP"]
    
    if tp + fp == 0:
        precision = 0.0
    else:
        precision = tp / (tp + fp)
    
    if tp + fn == 0:
        recall = 0.0
    else:
        recall = tp / (tp + fn)
    
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def merge_confusion_matrices(cm1: Dict[str, int], cm2: Dict[str, int]) -> Dict[str, int]:
    """Merge two confusion matrices by adding corresponding values."""
    return {
        "TN": cm1["TN"] + cm2["TN"],
        "FP": cm1["FP"] + cm2["FP"],
        "FN": cm1["FN"] + cm2["FN"],
        "TP": cm1["TP"] + cm2["TP"]
    }


def compute_sd_merged_results() -> MergedResults:
    """Compute merged results for Suicide Detection dataset.
    
    Returns:
        MergedResults with combined confusion matrix and metrics
    """
    # Stage 1 confusion matrix (from BERT Stage 1 evaluation)
    stage1_cm = {"TN": 9988, "FP": 74, "FN": 80, "TP": 5539}
    stage1_count = sum(stage1_cm.values())
    
    # Stage 2 confusion matrix (from BERT + LLM Agents voting)
    stage2_cm = {"TN": 1189, "FP": 346, "FN": 70, "TP": 5914}
    stage2_count = sum(stage2_cm.values())
    
    # Merge confusion matrices
    merged_cm = merge_confusion_matrices(stage1_cm, stage2_cm)
    merged_metrics = compute_metrics_from_confusion(merged_cm)
    
    return MergedResults(
        stage1_confusion_matrix=stage1_cm,
        stage2_confusion_matrix=stage2_cm,
        merged_confusion_matrix=merged_cm,
        merged_metrics=merged_metrics,
        stage1_sample_count=stage1_count,
        stage2_sample_count=stage2_count,
        total_sample_count=stage1_count + stage2_count
    )


def _save_artifacts(results: MergedResults, run_dir: str) -> None:
    """Save evaluation artifacts."""
    os.makedirs(run_dir, exist_ok=True)
    
    # Save individual confusion matrices
    stage1_df = pd.DataFrame([results.stage1_confusion_matrix])
    stage1_df.to_csv(os.path.join(run_dir, "sd_stage1_confusion.csv"), index=False)
    
    stage2_df = pd.DataFrame([results.stage2_confusion_matrix])
    stage2_df.to_csv(os.path.join(run_dir, "sd_stage2_confusion.csv"), index=False)
    
    # Save merged confusion matrix
    merged_cm_df = pd.DataFrame([results.merged_confusion_matrix])
    merged_cm_df.to_csv(os.path.join(run_dir, "sd_merged_confusion.csv"), index=False)
    
    # Save metrics comparison
    metrics_data = {
        "stage": ["Stage 1", "Stage 2", "Merged"],
        "sample_count": [
            results.stage1_sample_count,
            results.stage2_sample_count,
            results.total_sample_count
        ],
        "accuracy": [
            compute_metrics_from_confusion(results.stage1_confusion_matrix)["accuracy"],
            compute_metrics_from_confusion(results.stage2_confusion_matrix)["accuracy"],
            results.merged_metrics["accuracy"]
        ],
        "precision": [
            compute_metrics_from_confusion(results.stage1_confusion_matrix)["precision"],
            compute_metrics_from_confusion(results.stage2_confusion_matrix)["precision"],
            results.merged_metrics["precision"]
        ],
        "recall": [
            compute_metrics_from_confusion(results.stage1_confusion_matrix)["recall"],
            compute_metrics_from_confusion(results.stage2_confusion_matrix)["recall"],
            results.merged_metrics["recall"]
        ],
        "f1": [
            compute_metrics_from_confusion(results.stage1_confusion_matrix)["f1"],
            compute_metrics_from_confusion(results.stage2_confusion_matrix)["f1"],
            results.merged_metrics["f1"]
        ]
    }
    metrics_df = pd.DataFrame(metrics_data)
    metrics_df.to_csv(os.path.join(run_dir, "sd_stage_comparison_metrics.csv"), index=False)
    
    # Save detailed results
    detailed_results = {
        "dataset": "Suicide_Detection",
        "stage1": {
            "sample_count": results.stage1_sample_count,
            "confusion_matrix": results.stage1_confusion_matrix,
            "metrics": compute_metrics_from_confusion(results.stage1_confusion_matrix)
        },
        "stage2": {
            "sample_count": results.stage2_sample_count,
            "confusion_matrix": results.stage2_confusion_matrix,
            "metrics": compute_metrics_from_confusion(results.stage2_confusion_matrix)
        },
        "merged": {
            "sample_count": results.total_sample_count,
            "confusion_matrix": results.merged_confusion_matrix,
            "metrics": results.merged_metrics
        },
        "generated_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open(os.path.join(run_dir, "sd_merged_results.json"), "w") as f:
        json.dump(detailed_results, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge confusion matrices from Stage 1 and Stage 2 for Suicide Detection dataset"
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save artifacts to evaluation_results/run-YYYYmmdd-HHMM/",
    )
    
    args = parser.parse_args()
    
    try:
        results = compute_sd_merged_results()
        
        print("="*60)
        print("Suicide Detection - Merged Confusion Matrix Analysis")
        print("="*60)
        
        print(f"\nStage 1 Results:")
        print(f"  Sample Count: {results.stage1_sample_count}")
        print(f"  Confusion Matrix: TN={results.stage1_confusion_matrix['TN']}, "
              f"FP={results.stage1_confusion_matrix['FP']}, "
              f"FN={results.stage1_confusion_matrix['FN']}, "
              f"TP={results.stage1_confusion_matrix['TP']}")
        stage1_metrics = compute_metrics_from_confusion(results.stage1_confusion_matrix)
        print(f"  F1-Score: {stage1_metrics['f1']:.4f}")
        print(f"  Accuracy: {stage1_metrics['accuracy']:.4f}")
        
        print(f"\nStage 2 Results:")
        print(f"  Sample Count: {results.stage2_sample_count}")
        print(f"  Confusion Matrix: TN={results.stage2_confusion_matrix['TN']}, "
              f"FP={results.stage2_confusion_matrix['FP']}, "
              f"FN={results.stage2_confusion_matrix['FN']}, "
              f"TP={results.stage2_confusion_matrix['TP']}")
        stage2_metrics = compute_metrics_from_confusion(results.stage2_confusion_matrix)
        print(f"  F1-Score: {stage2_metrics['f1']:.4f}")
        print(f"  Accuracy: {stage2_metrics['accuracy']:.4f}")
        
        print(f"\n" + "="*40)
        print("MERGED RESULTS")
        print("="*40)
        print(f"Total Sample Count: {results.total_sample_count}")
        print(f"\nMerged Confusion Matrix:")
        print(f"  TN: {results.merged_confusion_matrix['TN']}")
        print(f"  FP: {results.merged_confusion_matrix['FP']}")
        print(f"  FN: {results.merged_confusion_matrix['FN']}")
        print(f"  TP: {results.merged_confusion_matrix['TP']}")
        
        print(f"\nMerged Performance Metrics:")
        print(f"  Accuracy:  {results.merged_metrics['accuracy']:.4f}")
        print(f"  Precision: {results.merged_metrics['precision']:.4f}")
        print(f"  Recall:    {results.merged_metrics['recall']:.4f}")
        print(f"  F1-Score:  {results.merged_metrics['f1']:.4f}")
        
        # Performance comparison
        print(f"\n" + "="*40)
        print("PERFORMANCE COMPARISON")
        print("="*40)
        print(f"F1-Score Changes:")
        print(f"  Stage 1 → Merged: {stage1_metrics['f1']:.4f} → {results.merged_metrics['f1']:.4f} "
              f"({results.merged_metrics['f1'] - stage1_metrics['f1']:+.4f})")
        print(f"  Stage 2 → Merged: {stage2_metrics['f1']:.4f} → {results.merged_metrics['f1']:.4f} "
              f"({results.merged_metrics['f1'] - stage2_metrics['f1']:+.4f})")
        
        print(f"\nAccuracy Changes:")
        print(f"  Stage 1 → Merged: {stage1_metrics['accuracy']:.4f} → {results.merged_metrics['accuracy']:.4f} "
              f"({results.merged_metrics['accuracy'] - stage1_metrics['accuracy']:+.4f})")
        print(f"  Stage 2 → Merged: {stage2_metrics['accuracy']:.4f} → {results.merged_metrics['accuracy']:.4f} "
              f"({results.merged_metrics['accuracy'] - stage2_metrics['accuracy']:+.4f})")
        
        if args.save:
            run_stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M")
            run_dir = os.path.join("evaluation_results", f"run-{run_stamp}")
            _save_artifacts(results, run_dir)
            print(f"\nArtifacts saved to: {run_dir}")
            
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    exit(main())




