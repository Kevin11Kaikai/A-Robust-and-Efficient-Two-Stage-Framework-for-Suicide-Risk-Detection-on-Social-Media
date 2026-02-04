"""Compute performance metrics for BERT + 3 LLM Agents voting strategy.

This script evaluates the "BERT + 3 LLM Agents (等权重投票，BERT作为tie breaker)" approach:
- Only processes Stage 2 data (processing_stage == 'stage2')
- Uses 4 models: BERT + 3 LLM Agents (Expert, Bullish, Bearish)
- Equal weights (25% each)
- Majority voting with BERT as tie-breaker for 2:2 ties
- SUICIDE=1, NON-SUICIDE=0 in wo_layer_predictions column

Usage:
    python -m src.analysis.compute_bert_llm_agents_voting \
        --csv-path output/merge_evaluation_0922/final_merge_eval.csv --save
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
from dataclasses import dataclass
from typing import Dict, Tuple

import pandas as pd
import numpy as np


@dataclass(frozen=True)
class VotingResults:
    """Results from BERT + 3 LLM Agents voting."""
    
    sd_confusion_matrix: Dict[str, int]
    sd_metrics: Dict[str, float]
    sd_sample_count: int
    imp_confusion_matrix: Dict[str, int]
    imp_metrics: Dict[str, float]
    imp_sample_count: int
    bert_weight: float
    voting_strategy: str


def parse_wo_layer_predictions(wo_layer_str: str) -> Tuple[int, int, int]:
    """Parse wo_layer_predictions column to extract agent votes.
    
    Args:
        wo_layer_str: String like "{'bullish': 'SUICIDE', 'expert': 'SUICIDE', 'bearish': 'NON-SUICIDE'}"
        
    Returns:
        Tuple of (expert_vote, bullish_vote, bearish_vote) where 1=SUICIDE, 0=NON-SUICIDE
    """
    if pd.isna(wo_layer_str) or wo_layer_str == "":
        return 0, 0, 0  # Default to NON-SUICIDE if missing
    
    try:
        # Convert string representation to dict
        wo_layer_str = str(wo_layer_str).strip()
        if wo_layer_str.startswith("{'") and wo_layer_str.endswith("'}"):
            # Parse the dictionary-like string
            import ast
            votes_dict = ast.literal_eval(wo_layer_str)
            
            expert_vote = 1 if votes_dict.get('expert', '').upper() == 'SUICIDE' else 0
            bullish_vote = 1 if votes_dict.get('bullish', '').upper() == 'SUICIDE' else 0
            bearish_vote = 1 if votes_dict.get('bearish', '').upper() == 'SUICIDE' else 0
            
            return expert_vote, bullish_vote, bearish_vote
        else:
            return 0, 0, 0
    except Exception:
        return 0, 0, 0


def bert_llm_agents_voting(bert_preds: np.ndarray, 
                          expert_votes: np.ndarray,
                          bullish_votes: np.ndarray, 
                          bearish_votes: np.ndarray) -> np.ndarray:
    """Implement BERT + 3 LLM Agents voting with BERT as tie-breaker.
    
    Args:
        bert_preds: BERT predictions (0 or 1)
        expert_votes: Expert agent votes (0 or 1)
        bullish_votes: Bullish agent votes (0 or 1)
        bearish_votes: Bearish agent votes (0 or 1)
        
    Returns:
        Final voting predictions (0 or 1)
    """
    # Calculate total votes for SUICIDE (1)
    total_votes = bert_preds + expert_votes + bullish_votes + bearish_votes
    
    final_preds = np.zeros_like(total_votes)
    
    # Majority wins (3:1, 4:0, 1:3, 0:4)
    final_preds[total_votes >= 3] = 1
    final_preds[total_votes <= 1] = 0
    
    # 2:2 ties - use BERT as tie-breaker
    tie_mask = (total_votes == 2)
    final_preds[tie_mask] = bert_preds[tie_mask]
    
    return final_preds


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    """Compute binary confusion matrix."""
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp}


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


def compute_bert_llm_agents_voting_metrics(csv_path: str) -> VotingResults:
    """Compute metrics for BERT + 3 LLM Agents voting on Stage 2 data.
    
    Args:
        csv_path: Path to the merged evaluation CSV
        
    Returns:
        VotingResults with separate confusion matrices and metrics for SD and Implicit datasets
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    
    # Load data
    df = pd.read_csv(csv_path)
    
    # Required columns check
    required_cols = ["true_label", "bert_prediction", "processing_stage", "wo_layer_predictions", "source"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Filter Stage 2 data only
    stage2_df = df[df["processing_stage"].astype(str).str.lower() == "stage2"].copy()
    if stage2_df.empty:
        raise ValueError("No Stage 2 data found in the CSV")
    
    print(f"Found {len(stage2_df)} Stage 2 samples")
    
    # Split by source
    sd_stage2_df = stage2_df[stage2_df["source"] == "Suicide_Detection"].copy()
    imp_stage2_df = stage2_df[stage2_df["source"] == "implicit_suicide"].copy()
    
    print(f"  Suicide_Detection: {len(sd_stage2_df)} samples")
    print(f"  implicit_suicide: {len(imp_stage2_df)} samples")
    
    def evaluate_dataset(dataset_df: pd.DataFrame, dataset_name: str) -> Tuple[Dict[str, int], Dict[str, float], int]:
        """Evaluate voting performance on a specific dataset."""
        if dataset_df.empty:
            print(f"  {dataset_name}: No samples found")
            return {"TN": 0, "FP": 0, "FN": 0, "TP": 0}, {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}, 0
        
        # Extract ground truth and BERT predictions
        y_true = dataset_df["true_label"].astype(float).astype(int).values
        bert_preds = dataset_df["bert_prediction"].astype(float).astype(int).values
        
        # Parse LLM agent votes from wo_layer_predictions
        agent_votes = dataset_df["wo_layer_predictions"].apply(parse_wo_layer_predictions)
        expert_votes = np.array([votes[0] for votes in agent_votes])
        bullish_votes = np.array([votes[1] for votes in agent_votes])
        bearish_votes = np.array([votes[2] for votes in agent_votes])
        
        print(f"  {dataset_name} Agent vote distribution:")
        print(f"    Expert: {np.sum(expert_votes)}/{len(expert_votes)} SUICIDE votes")
        print(f"    Bullish: {np.sum(bullish_votes)}/{len(bullish_votes)} SUICIDE votes")
        print(f"    Bearish: {np.sum(bearish_votes)}/{len(bearish_votes)} SUICIDE votes")
        
        # Apply voting strategy
        final_preds = bert_llm_agents_voting(bert_preds, expert_votes, bullish_votes, bearish_votes)
        
        # Calculate voting statistics
        total_votes = bert_preds + expert_votes + bullish_votes + bearish_votes
        tie_count = np.sum(total_votes == 2)
        majority_count = np.sum((total_votes >= 3) | (total_votes <= 1))
        
        print(f"  {dataset_name} Voting statistics:")
        print(f"    Majority decisions: {majority_count}/{len(total_votes)}")
        print(f"    Tie-breaker decisions (2:2): {tie_count}/{len(total_votes)}")
        if tie_count > 0:
            tie_breaker_acc = np.mean(final_preds[total_votes == 2] == y_true[total_votes == 2])
            print(f"    BERT tie-breaker accuracy: {tie_breaker_acc:.3f}")
        
        # Compute confusion matrix and metrics
        cm = compute_confusion_matrix(y_true, final_preds)
        metrics = compute_metrics_from_confusion(cm)
        
        return cm, metrics, len(y_true)
    
    # Evaluate both datasets
    sd_cm, sd_metrics, sd_count = evaluate_dataset(sd_stage2_df, "Suicide_Detection")
    imp_cm, imp_metrics, imp_count = evaluate_dataset(imp_stage2_df, "implicit_suicide")
    
    return VotingResults(
        sd_confusion_matrix=sd_cm,
        sd_metrics=sd_metrics,
        sd_sample_count=sd_count,
        imp_confusion_matrix=imp_cm,
        imp_metrics=imp_metrics,
        imp_sample_count=imp_count,
        bert_weight=0.25,  # Equal weights (25% each)
        voting_strategy="majority_with_bert_tie_breaker"
    )


def _save_artifacts(results: VotingResults, csv_path: str, run_dir: str) -> None:
    """Save evaluation artifacts."""
    os.makedirs(run_dir, exist_ok=True)
    
    # Save Suicide_Detection confusion matrix
    sd_cm_df = pd.DataFrame([results.sd_confusion_matrix])
    sd_cm_df.to_csv(os.path.join(run_dir, "bert_llm_agents_voting_sd_confusion.csv"), index=False)
    
    # Save implicit_suicide confusion matrix
    imp_cm_df = pd.DataFrame([results.imp_confusion_matrix])
    imp_cm_df.to_csv(os.path.join(run_dir, "bert_llm_agents_voting_imp_confusion.csv"), index=False)
    
    # Save combined metrics
    combined_metrics = {
        "dataset": ["Suicide_Detection", "implicit_suicide"],
        "accuracy": [results.sd_metrics["accuracy"], results.imp_metrics["accuracy"]],
        "precision": [results.sd_metrics["precision"], results.imp_metrics["precision"]],
        "recall": [results.sd_metrics["recall"], results.imp_metrics["recall"]],
        "f1": [results.sd_metrics["f1"], results.imp_metrics["f1"]],
        "sample_count": [results.sd_sample_count, results.imp_sample_count]
    }
    metrics_df = pd.DataFrame(combined_metrics)
    metrics_df.to_csv(os.path.join(run_dir, "bert_llm_agents_voting_metrics.csv"), index=False)
    
    # Save detailed results
    detailed_results = {
        "voting_strategy": results.voting_strategy,
        "bert_weight": results.bert_weight,
        "suicide_detection": {
            "sample_count": results.sd_sample_count,
            "confusion_matrix": results.sd_confusion_matrix,
            "metrics": results.sd_metrics
        },
        "implicit_suicide": {
            "sample_count": results.imp_sample_count,
            "confusion_matrix": results.imp_confusion_matrix,
            "metrics": results.imp_metrics
        },
        "input_csv": csv_path,
        "generated_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open(os.path.join(run_dir, "bert_llm_agents_voting_results.json"), "w") as f:
        json.dump(detailed_results, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute BERT + 3 LLM Agents voting performance metrics"
    )
    parser.add_argument(
        "--csv-path",
        required=True,
        help="Path to the merged evaluation CSV (e.g., output/.../final_merge_eval.csv)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save artifacts to evaluation_results/run-YYYYmmdd-HHMM/",
    )
    
    args = parser.parse_args()
    
    try:
        results = compute_bert_llm_agents_voting_metrics(args.csv_path)
        
        print("\n" + "="*60)
        print("BERT + 3 LLM Agents Voting Results")
        print("="*60)
        print(f"Voting Strategy: {results.voting_strategy}")
        print(f"BERT Weight: {results.bert_weight}")
        
        print(f"\n" + "="*40)
        print("Suicide_Detection Dataset")
        print("="*40)
        print(f"Sample Count: {results.sd_sample_count}")
        print(f"\nConfusion Matrix:")
        print(f"  TN: {results.sd_confusion_matrix['TN']}")
        print(f"  FP: {results.sd_confusion_matrix['FP']}")
        print(f"  FN: {results.sd_confusion_matrix['FN']}")
        print(f"  TP: {results.sd_confusion_matrix['TP']}")
        
        print(f"\nPerformance Metrics:")
        print(f"  Accuracy:  {results.sd_metrics['accuracy']:.4f}")
        print(f"  Precision: {results.sd_metrics['precision']:.4f}")
        print(f"  Recall:    {results.sd_metrics['recall']:.4f}")
        print(f"  F1-Score:  {results.sd_metrics['f1']:.4f}")
        
        print(f"\n" + "="*40)
        print("implicit_suicide Dataset")
        print("="*40)
        print(f"Sample Count: {results.imp_sample_count}")
        print(f"\nConfusion Matrix:")
        print(f"  TN: {results.imp_confusion_matrix['TN']}")
        print(f"  FP: {results.imp_confusion_matrix['FP']}")
        print(f"  FN: {results.imp_confusion_matrix['FN']}")
        print(f"  TP: {results.imp_confusion_matrix['TP']}")
        
        print(f"\nPerformance Metrics:")
        print(f"  Accuracy:  {results.imp_metrics['accuracy']:.4f}")
        print(f"  Precision: {results.imp_metrics['precision']:.4f}")
        print(f"  Recall:    {results.imp_metrics['recall']:.4f}")
        print(f"  F1-Score:  {results.imp_metrics['f1']:.4f}")
        
        if args.save:
            run_stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M")
            run_dir = os.path.join("evaluation_results", f"run-{run_stamp}")
            _save_artifacts(results, args.csv_path, run_dir)
            print(f"\nArtifacts saved to: {run_dir}")
            
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
