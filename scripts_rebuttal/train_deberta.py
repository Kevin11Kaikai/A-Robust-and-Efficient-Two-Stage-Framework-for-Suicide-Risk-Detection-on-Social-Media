import os
import sys
import argparse
import json
import random

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from transformers import DebertaV2Tokenizer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.train import load_and_preprocess_data  # reuse BERT data loader
from src_rebuttal.dataset_deberta import create_data_loader
from src_rebuttal.model_deberta import (
    build_deberta_model,
    build_optimizer_scheduler,
    train_model,
    evaluate_model,
    save_model,
)


def parse_args():
    """
    Parse command line arguments for DeBERTa-v3 rebuttal training.
    """
    parser = argparse.ArgumentParser(description="Train DeBERTa-v3-base suicide detection baselines for rebuttal")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["reddit_explicit", "deepsuimind_implicit"],
        default="reddit_explicit",
        help="Dataset name (for logging). Always trains on explicit, evaluates on explicit test + implicit full.",
    )
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="Maximum sequence length for DeBERTa (should match BERT config where possible)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run training on (cuda/cpu)",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        required=True,
        help="Directory to save the trained model and metrics.json",
    )
    return parser.parse_args()


def set_seed(seed: int):
    """
    Set random seeds for reproducibility across Python, NumPy, and PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_dataset_paths(dataset_name: str):
    """
    Map logical dataset names to concrete train/valid/test CSV paths.

    This intentionally mirrors the existing BERT setup:
    - reddit_explicit -> Suicide_Detection_splits (same as scripts/train.py)
    - deepsuimind_implicit -> implicit_suicide_splits (train/valid/test)
    """
    if dataset_name == "reddit_explicit":
        base = "Suicide_dataset/Suicide_Detection_splits"
        return (
            os.path.join(base, "Suicide_Detection_train.csv"),
            os.path.join(base, "Suicide_Detection_valid.csv"),
            os.path.join(base, "Suicide_Detection_test.csv"),
        )

    if dataset_name == "deepsuimind_implicit":
        base = "Suicide_dataset/implicit_suicide_splits"
        return (
            os.path.join(base, "implicit_suicide_train.csv"),
            os.path.join(base, "implicit_suicide_valid.csv"),
            os.path.join(base, "implicit_suicide_test.csv"),
        )

    raise ValueError(f"Unknown dataset: {dataset_name}")


def load_implicit_data(file_path):
    """Load implicit suicide full dataset for evaluation."""
    try:
        import pandas as pd
        df = pd.read_csv(file_path)
        
        # Handle text column: prefer 'post', fallback to 'processed_text'
        if 'post' in df.columns:
            df = df.rename(columns={'post': 'processed_text'})
        elif 'processed_text' not in df.columns:
            print(f"Error: Expected 'post' or 'processed_text' column in {file_path}")
            return None
        
        # Ensure label column exists and is numeric
        if 'label' not in df.columns:
            print(f"Error: Missing 'label' column in {file_path}")
            return None
        
        if df['label'].dtype == object:
            label_mapping = {'suicide': 1, 'non-suicide': 0}
            df['label'] = df['label'].map(label_mapping)
        
        # Drop rows with missing labels
        df = df.dropna(subset=['label', 'processed_text'])
        
        print(f"Loaded implicit suicide data: {len(df)} samples")
        return df
    except Exception as e:
        print(f"Error loading implicit data: {e}")
        return None


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"Device: {args.device}")
    print(f"Training on: reddit_explicit only")
    print(f"Evaluating on: explicit test + implicit_suicide_full")
    print(f"Save dir: {args.save_dir}")
    print(f"Hyperparams: batch_size={args.batch_size}, lr={args.lr}, epochs={args.epochs}, seed={args.seed}")

    set_seed(args.seed)

    # Always train on explicit data only
    explicit_train_path = "Suicide_dataset/Suicide_Detection_splits/Suicide_Detection_train.csv"
    explicit_valid_path = "Suicide_dataset/Suicide_Detection_splits/Suicide_Detection_valid.csv"
    explicit_test_path = "Suicide_dataset/Suicide_Detection_splits/Suicide_Detection_test.csv"
    implicit_full_path = "Suicide_dataset/implicit_suicide_full.csv"
    
    train_df = load_and_preprocess_data(explicit_train_path, "reddit_explicit - train")
    valid_df = load_and_preprocess_data(explicit_valid_path, "reddit_explicit - valid")
    test_explicit_df = load_and_preprocess_data(explicit_test_path, "reddit_explicit - test")
    implicit_df = load_implicit_data(implicit_full_path)

    if train_df is None or valid_df is None or test_explicit_df is None:
        print("❌ Failed to load explicit datasets. Exiting.")
        return
    
    if implicit_df is None:
        print("⚠️  Warning: Failed to load implicit data, will skip implicit evaluation")

    # Tokenizer and DataLoaders
    tokenizer = DebertaV2Tokenizer.from_pretrained("microsoft/deberta-v3-base")

    train_loader = create_data_loader(train_df, tokenizer, args.max_length, args.batch_size, shuffle=True)
    valid_loader = create_data_loader(valid_df, tokenizer, args.max_length, args.batch_size, shuffle=False)
    test_explicit_loader = create_data_loader(test_explicit_df, tokenizer, args.max_length, args.batch_size, shuffle=False)

    print("\nDataLoaders created:")
    print(f"   Training (explicit): {len(train_loader.dataset)} samples")
    print(f"   Validation (explicit): {len(valid_loader.dataset)} samples")
    print(f"   Test (explicit): {len(test_explicit_loader.dataset)} samples")
    
    if implicit_df is not None:
        implicit_loader = create_data_loader(implicit_df, tokenizer, args.max_length, args.batch_size, shuffle=False)
        print(f"   Test (implicit full): {len(implicit_loader.dataset)} samples")
    else:
        implicit_loader = None

    # Model + optimizer/scheduler: same optimizer/scheduler as BERT pipeline
    model = build_deberta_model(model_name="microsoft/deberta-v3-base", num_labels=2, device=args.device)
    optimizer, scheduler = build_optimizer_scheduler(model, train_loader, args.epochs, args.lr)

    # Training loop
    print(f"\nStarting DeBERTa-v3 training for {args.epochs} epochs on {args.dataset}...")
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        avg_loss = train_model(model, train_loader, optimizer, scheduler, args.device)
        print(f"Train Loss: {avg_loss:.4f}")

    # Validation (for logging; core rebuttal metric is test F1)
    print("\nValidation Set Evaluation...")
    valid_preds, valid_labels = evaluate_model(model, valid_loader, args.device)
    print("\nValidation Classification Report:")
    unique_valid_labels = set(valid_labels)
    if len(unique_valid_labels) == 2:
        print(classification_report(valid_labels, valid_preds, target_names=["non-suicide", "suicide"]))
    else:
        print(f"Note: Validation set has only one class: {unique_valid_labels}")
        accuracy = (np.array(valid_preds) == np.array(valid_labels)).mean()
        print(f"Validation Accuracy: {accuracy:.4f}")

    # Test evaluation on explicit test set
    print("\n" + "="*60)
    print("Explicit Test Set Evaluation")
    print("="*60)
    test_explicit_preds, test_explicit_labels = evaluate_model(model, test_explicit_loader, args.device)
    print("\nExplicit Test Classification Report:")
    unique_test_labels = set(test_explicit_labels)
    if len(unique_test_labels) == 2:
        print(classification_report(test_explicit_labels, test_explicit_preds, target_names=["non-suicide", "suicide"]))
        print("\nExplicit Test Confusion Matrix:")
        print(confusion_matrix(test_explicit_labels, test_explicit_preds))
    else:
        print(f"Note: Explicit test set has only one class: {unique_test_labels}")
        accuracy = (np.array(test_explicit_preds) == np.array(test_explicit_labels)).mean()
        print(f"Explicit Test Accuracy: {accuracy:.4f}")
        print("\nExplicit Test Confusion Matrix:")
        print(confusion_matrix(test_explicit_labels, test_explicit_preds))

    # Compute precision/recall/F1 for explicit test using classification_report
    report_dict = classification_report(test_explicit_labels, test_explicit_preds, output_dict=True, zero_division=0)
    if "1" in report_dict:
        explicit_precision = report_dict["1"].get("precision", 0.0)
        explicit_recall = report_dict["1"].get("recall", 0.0)
        explicit_f1 = report_dict["1"].get("f1-score", 0.0)
    else:
        # Fallback to macro avg if class "1" not found
        explicit_precision = report_dict.get("macro avg", {}).get("precision", 0.0)
        explicit_recall = report_dict.get("macro avg", {}).get("recall", 0.0)
        explicit_f1 = report_dict.get("macro avg", {}).get("f1-score", 0.0)

    # Test evaluation on implicit full dataset
    implicit_precision = implicit_recall = implicit_f1 = None
    if implicit_loader is not None:
        print("\n" + "="*60)
        print("Implicit Suicide Full Dataset Evaluation")
        print("="*60)
        implicit_preds, implicit_labels = evaluate_model(model, implicit_loader, args.device)
        print("\nImplicit Classification Report:")
        unique_implicit_labels = set(implicit_labels)
        if len(unique_implicit_labels) == 2:
            print(classification_report(implicit_labels, implicit_preds, target_names=["non-suicide", "suicide"]))
            print("\nImplicit Confusion Matrix:")
            print(confusion_matrix(implicit_labels, implicit_preds))
        else:
            print(f"Note: Implicit dataset has only one class: {unique_implicit_labels}")
            # For implicit (usually all suicide), compute detection rate
            detection_rate = (np.array(implicit_preds) == 1).mean()
            accuracy = (np.array(implicit_preds) == np.array(implicit_labels)).mean()
            print(f"Implicit Detection Rate: {detection_rate:.4f}")
            print(f"Implicit Accuracy: {accuracy:.4f}")
            print("\nImplicit Confusion Matrix:")
            print(confusion_matrix(implicit_labels, implicit_preds))
        
        # Compute metrics for implicit using classification_report
        report_dict_implicit = classification_report(implicit_labels, implicit_preds, output_dict=True, zero_division=0)
        if "1" in report_dict_implicit:
            implicit_precision = report_dict_implicit["1"].get("precision", 0.0)
            implicit_recall = report_dict_implicit["1"].get("recall", 0.0)
            implicit_f1 = report_dict_implicit["1"].get("f1-score", 0.0)
        else:
            # For single class, use detection rate as recall
            if len(unique_implicit_labels) == 1 and 1 in unique_implicit_labels:
                detection_rate = (np.array(implicit_preds) == 1).mean()
                implicit_recall = detection_rate
                implicit_precision = 1.0 if detection_rate > 0 else 0.0
                implicit_f1 = 2 * (implicit_precision * implicit_recall) / (implicit_precision + implicit_recall) if (implicit_precision + implicit_recall) > 0 else 0.0
            else:
                implicit_precision = report_dict_implicit.get("macro avg", {}).get("precision", 0.0)
                implicit_recall = report_dict_implicit.get("macro avg", {}).get("recall", 0.0)
                implicit_f1 = report_dict_implicit.get("macro avg", {}).get("f1-score", 0.0)

    metrics = {
        "dataset": "reddit_explicit_train",
        "seed": args.seed,
        "explicit_test": {
            "precision": float(explicit_precision),
            "recall": float(explicit_recall),
            "f1": float(explicit_f1),
        },
    }
    
    if implicit_f1 is not None:
        metrics["implicit_full"] = {
            "precision": float(implicit_precision),
            "recall": float(implicit_recall),
            "f1": float(implicit_f1),
        }

    metrics_path = os.path.join(args.save_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\nSaved metrics to {metrics_path}")

    # Save model and tokenizer
    save_model(model, tokenizer, args.save_dir)
    print(f"DeBERTa-v3 training finished for {args.dataset}.")


if __name__ == "__main__":
    main()

