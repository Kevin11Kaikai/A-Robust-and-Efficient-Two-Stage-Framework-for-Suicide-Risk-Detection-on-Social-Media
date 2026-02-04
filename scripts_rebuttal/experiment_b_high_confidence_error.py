"""
Experiment B: High-Confidence Error Analysis

This script evaluates BERT, RoBERTa, and DeBERTa-v3 models on explicit and implicit
test datasets to quantify and visualize overconfident errors under explicit → implicit
domain shift.

Metrics computed:
- Coverage@τ: Proportion of samples with confidence ≥ τ
- HCE@τ: High-Confidence Error Rate at threshold τ
- HCE_cnt@τ: High-Confidence Error Count at threshold τ

For τ ∈ {0.90, 0.95, 0.99}
"""

import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from transformers import (
    BertTokenizer, 
    RobertaTokenizer, 
    DebertaV2Tokenizer,
    BertForSequenceClassification,
    RobertaForSequenceClassification,
    DebertaV2ForSequenceClassification
)
from src.dataset import create_data_loader as create_bert_data_loader
from src_rebuttal.dataset_roberta import create_data_loader as create_roberta_data_loader
from src_rebuttal.dataset_deberta import create_data_loader as create_deberta_data_loader
from scripts_rebuttal.evaluate import load_implicit_data


def load_and_preprocess_data(file_path, dataset_name):
    """
    Load and preprocess dataset (without emoji to avoid encoding issues).
    """
    try:
        df = pd.read_csv(file_path)
        print(f"Successfully loaded {dataset_name} with {len(df)} samples")

        # Expected columns
        if 'processed_text' not in df.columns and 'post' in df.columns:
            df = df.rename(columns={'post': 'processed_text'})

        # Ensure label is numeric binary
        if df['label'].dtype == object:
            label_mapping = {'suicide': 1, 'non-suicide': 0}
            df['label'] = df['label'].map(label_mapping)

        # Fallback if source missing
        if 'source' not in df.columns:
            df['source'] = 'general'

        required_cols = ['processed_text', 'label']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"Error: Missing required columns in {dataset_name}: {missing_cols}")
            return None

        print(f"{dataset_name} label distribution:")
        try:
            print(df['label'].value_counts())
        except Exception:
            pass

        return df

    except FileNotFoundError:
        print(f"Error: Dataset file not found at {file_path}")
        return None
    except Exception as e:
        print(f"Error loading {dataset_name}: {e}")
        return None


def evaluate_model_with_probs(model, test_loader, device):
    """
    Evaluate model and return probability scores for each sample.
    
    Args:
        model: The trained model
        test_loader: DataLoader for test data
        device: Device to run evaluation on
    
    Returns:
        tuple: (predictions, true_labels, probability_scores)
            - predictions: List of predicted labels (0 or 1)
            - true_labels: List of true labels (0 or 1)
            - probability_scores: List of P(y=1|xi) probabilities
    """
    model.eval()
    predictions, true_labels = [], []
    probability_scores = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating", leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            probs = torch.softmax(outputs.logits, dim=1)
            _, preds = torch.max(outputs.logits, dim=1)
            
            # Get probability for class 1 (suicide)
            suicide_probs = probs[:, 1].cpu().tolist()
            
            predictions.extend(preds.cpu().tolist())
            true_labels.extend(labels.cpu().tolist())
            probability_scores.extend(suicide_probs)

    return predictions, true_labels, probability_scores


def compute_hce_metrics(
    pi: np.ndarray,
    yi: np.ndarray,
    thresholds: List[float] = [0.90, 0.95, 0.99]
) -> Dict:
    """
    Compute High-Confidence Error metrics for given thresholds.
    
    Args:
        pi: Array of P(y=1|xi) probabilities
        yi: Array of true labels (0 or 1)
        thresholds: List of confidence thresholds τ
    
    Returns:
        Dictionary containing:
        - ci: Confidence scores (max(pi, 1-pi))
        - yi_hat: Predicted labels (1[pi >= 0.5])
        - ei: Error indicators (1[yi_hat != yi])
        - metrics: Dict with Coverage@τ, HCE@τ, HCE_cnt@τ for each threshold
    """
    N = len(pi)
    pi = np.array(pi)
    yi = np.array(yi)
    
    # Compute confidence scores: ci = max(pi, 1-pi)
    ci = np.maximum(pi, 1 - pi)
    
    # Predicted labels: yi_hat = 1[pi >= 0.5]
    yi_hat = (pi >= 0.5).astype(int)
    
    # Error indicators: ei = 1[yi_hat != yi]
    ei = (yi_hat != yi).astype(int)
    
    # Compute metrics for each threshold
    metrics = {}
    for tau in thresholds:
        # Coverage@τ: proportion of samples with ci >= τ
        high_conf_mask = ci >= tau
        coverage = high_conf_mask.mean()
        
        # HCE@τ: error rate among high-confidence samples
        if high_conf_mask.sum() > 0:
            hce = ei[high_conf_mask].mean()
            hce_cnt = ei[high_conf_mask].sum()
        else:
            hce = 0.0
            hce_cnt = 0
        
        metrics[f"coverage_{tau:.2f}"] = float(coverage)
        metrics[f"hce_{tau:.2f}"] = float(hce)
        metrics[f"hce_cnt_{tau:.2f}"] = int(hce_cnt)
        metrics[f"high_conf_count_{tau:.2f}"] = int(high_conf_mask.sum())
    
    return {
        "ci": ci.tolist(),
        "yi_hat": yi_hat.tolist(),
        "ei": ei.tolist(),
        "metrics": metrics,
        "total_samples": N,
        "total_errors": int(ei.sum()),
        "overall_error_rate": float(ei.mean())
    }


def compute_interval_statistics(
    pi: np.ndarray,
    ei: np.ndarray,
    num_intervals: int = 10
) -> pd.DataFrame:
    """
    Compute statistics for probability intervals.
    
    Args:
        pi: Array of P(y=1|xi) probabilities
        ei: Array of error indicators
        num_intervals: Number of intervals (default 10)
    
    Returns:
        DataFrame with columns: interval, total_samples, error_samples, error_rate
    """
    pi = np.array(pi)
    ei = np.array(ei)
    
    intervals = []
    for i in range(num_intervals):
        low = i / num_intervals
        high = (i + 1) / num_intervals
        
        # For the last interval, include the upper bound
        if i == num_intervals - 1:
            mask = (pi >= low) & (pi <= high)
        else:
            mask = (pi >= low) & (pi < high)
        
        total = mask.sum()
        errors = ei[mask].sum()
        error_rate = errors / total if total > 0 else 0.0
        
        intervals.append({
            "interval": f"[{low:.1f}-{high:.1f})" if i < num_intervals - 1 else f"[{low:.1f}-{high:.1f}]",
            "total_samples": int(total),
            "error_samples": int(errors),
            "error_rate": float(error_rate)
        })
    
    return pd.DataFrame(intervals)


def evaluate_single_model_dataset(
    model_name: str,
    model_dir: str,
    dataset_path: str,
    dataset_type: str,
    device: str,
    batch_size: int = 32,
    max_length: int = 128
) -> Dict:
    """
    Evaluate a single model on a single dataset.
    
    Args:
        model_name: 'bert', 'roberta', or 'deberta'
        model_dir: Directory containing the saved model
        dataset_path: Path to the test dataset CSV
        dataset_type: 'explicit' or 'implicit'
        device: Device to run evaluation on
        batch_size: Batch size for evaluation
        max_length: Maximum sequence length
    
    Returns:
        Dictionary containing evaluation results
    """
    print(f"\n{'='*60}")
    print(f"Evaluating {model_name.upper()} on {dataset_type.upper()} dataset")
    print(f"{'='*60}")
    
    # Load model and tokenizer
    if model_name == "bert":
        model = BertForSequenceClassification.from_pretrained(model_dir)
        tokenizer_name = model.config._name_or_path
        tokenizer = BertTokenizer.from_pretrained(tokenizer_name)
        create_data_loader = create_bert_data_loader
    elif model_name == "roberta":
        model = RobertaForSequenceClassification.from_pretrained(model_dir)
        tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
        create_data_loader = create_roberta_data_loader
    elif model_name == "deberta":
        model = DebertaV2ForSequenceClassification.from_pretrained(model_dir, use_safetensors=True)
        tokenizer = DebertaV2Tokenizer.from_pretrained("microsoft/deberta-v3-base")
        create_data_loader = create_deberta_data_loader
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    model = model.to(device)
    
    # Load dataset
    if dataset_type == "implicit":
        df = load_implicit_data(dataset_path)
    else:
        df = load_and_preprocess_data(dataset_path, f"{model_name} {dataset_type} test")
    
    if df is None:
        print(f"Failed to load dataset: {dataset_path}")
        return None
    
    # Create data loader
    test_loader = create_data_loader(df, tokenizer, max_length, batch_size, shuffle=False)
    
    # Evaluate model
    predictions, true_labels, probability_scores = evaluate_model_with_probs(
        model, test_loader, device
    )
    
    # Compute HCE metrics
    hce_results = compute_hce_metrics(probability_scores, true_labels)
    
    # Compute interval statistics
    interval_stats = compute_interval_statistics(
        probability_scores, 
        np.array(hce_results["ei"])
    )
    
    # Prepare detailed results DataFrame
    detailed_df = pd.DataFrame({
        "model": model_name,
        "dataset": dataset_type,
        "text": df["processed_text"].values if "processed_text" in df.columns else df["post"].values,
        "true_label": true_labels,
        "predicted_label": predictions,
        "pi": probability_scores,
        "ci": hce_results["ci"],
        "error": hce_results["ei"],
        "high_confidence_0.90": (np.array(hce_results["ci"]) >= 0.90).astype(int).tolist(),
        "high_confidence_0.95": (np.array(hce_results["ci"]) >= 0.95).astype(int).tolist(),
        "high_confidence_0.99": (np.array(hce_results["ci"]) >= 0.99).astype(int).tolist(),
    })
    
    return {
        "model": model_name,
        "dataset": dataset_type,
        "model_dir": model_dir,
        "dataset_path": dataset_path,
        "metrics": hce_results["metrics"],
        "total_samples": hce_results["total_samples"],
        "total_errors": hce_results["total_errors"],
        "overall_error_rate": hce_results["overall_error_rate"],
        "interval_statistics": interval_stats.to_dict("records"),
        "detailed_results": detailed_df,
        "probability_scores": probability_scores,
        "confidence_scores": hce_results["ci"],
        "true_labels": true_labels,
        "predictions": predictions,
        "errors": hce_results["ei"]
    }


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Experiment B: High-Confidence Error Analysis"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results_rebuttal/experiment_b",
        help="Directory to save results"
    )
    parser.add_argument(
        "--bert_model_dir",
        type=str,
        default="models_general/",
        help="Directory containing BERT model"
    )
    parser.add_argument(
        "--roberta_model_dir",
        type=str,
        default="results_rebuttal/roberta_reddit_seed42",
        help="Directory containing RoBERTa model"
    )
    parser.add_argument(
        "--deberta_model_dir",
        type=str,
        default="results_rebuttal/deberta_reddit_seed42",
        help="Directory containing DeBERTa model"
    )
    parser.add_argument(
        "--explicit_test_path",
        type=str,
        default="Suicide_dataset/Suicide_Detection_splits/Suicide_Detection_test.csv",
        help="Path to explicit test dataset"
    )
    parser.add_argument(
        "--implicit_test_path",
        type=str,
        default="Suicide_dataset/implicit_suicide_full.csv",
        help="Path to implicit test dataset"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for evaluation"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run evaluation on"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "metrics"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "detailed_results"), exist_ok=True)
    
    print(f"Experiment B: High-Confidence Error Analysis")
    print(f"Output directory: {args.output_dir}")
    print(f"Device: {args.device}")
    
    # Model configurations
    models = [
        ("bert", args.bert_model_dir),
        ("roberta", args.roberta_model_dir),
        ("deberta", args.deberta_model_dir),
    ]
    
    datasets = [
        ("explicit", args.explicit_test_path),
        ("implicit", args.implicit_test_path),
    ]
    
    # Evaluate all model-dataset combinations
    all_results = {}
    all_detailed_dfs = []
    
    for model_name, model_dir in models:
        if not os.path.exists(model_dir):
            print(f"Warning: Model directory not found: {model_dir}, skipping {model_name}")
            continue
        
        for dataset_type, dataset_path in datasets:
            if not os.path.exists(dataset_path):
                print(f"Warning: Dataset not found: {dataset_path}, skipping")
                continue
            
            key = f"{model_name}_{dataset_type}"
            result = evaluate_single_model_dataset(
                model_name=model_name,
                model_dir=model_dir,
                dataset_path=dataset_path,
                dataset_type=dataset_type,
                device=args.device,
                batch_size=args.batch_size,
                max_length=args.max_length
            )
            
            if result is not None:
                all_results[key] = result
                all_detailed_dfs.append(result["detailed_results"])
                
                # Save individual metrics JSON
                metrics_path = os.path.join(
                    args.output_dir, "metrics", f"{key}_metrics.json"
                )
                metrics_dict = {
                    "model": result["model"],
                    "dataset": result["dataset"],
                    "total_samples": result["total_samples"],
                    "total_errors": result["total_errors"],
                    "overall_error_rate": result["overall_error_rate"],
                    "metrics": result["metrics"],
                    "interval_statistics": result["interval_statistics"]
                }
                with open(metrics_path, "w", encoding="utf-8") as f:
                    json.dump(metrics_dict, f, indent=2, ensure_ascii=False)
                print(f"Saved metrics to {metrics_path}")
                
                # Save detailed results CSV
                csv_path = os.path.join(
                    args.output_dir, "detailed_results", f"{key}_samples.csv"
                )
                result["detailed_results"].to_csv(csv_path, index=False, encoding="utf-8")
                print(f"Saved detailed results to {csv_path}")
    
    # Combine all detailed results
    if all_detailed_dfs:
        combined_df = pd.concat(all_detailed_dfs, ignore_index=True)
        combined_csv_path = os.path.join(
            args.output_dir, "detailed_results", "all_samples.csv"
        )
        combined_df.to_csv(combined_csv_path, index=False, encoding="utf-8")
        print(f"\nSaved combined detailed results to {combined_csv_path}")
    
    # Save summary JSON
    summary_path = os.path.join(args.output_dir, "summary.json")
    summary = {
        "experiment": "High-Confidence Error Analysis",
        "models": [m[0] for m in models],
        "datasets": [d[0] for d in datasets],
        "results": {
            key: {
                "model": r["model"],
                "dataset": r["dataset"],
                "total_samples": r["total_samples"],
                "total_errors": r["total_errors"],
                "overall_error_rate": r["overall_error_rate"],
                "metrics": r["metrics"]
            }
            for key, r in all_results.items()
        }
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved summary to {summary_path}")
    
    print(f"\n{'='*60}")
    print("Experiment B evaluation complete!")
    print(f"Results saved to: {args.output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

