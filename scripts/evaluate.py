# scripts/evaluate.py
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# Add the project root directory to Python path
# This allows importing modules from the src directory


import argparse
import pandas as pd
import torch
import numpy as np
from transformers import BertTokenizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
from src.dataset import create_data_loader
from src.model import load_model, evaluate_model
from src.preprocess import engineer_features
import json

def conformal_error(alpha, n, preds, toxic):
    """
    Calculate conformal error metrics for out-of-distribution detection.
    
    Args:
        alpha (float): Significance level (e.g., 0.05)
        n (int): Number of calibration samples
        preds (np.array): Model prediction scores
        toxic (np.array): Binary labels where 0=non-suicide, 1=suicide
    
    Returns:
        tuple: (type1_error, type2_error, qhat)
    """
    nontoxic = toxic == 0
    preds_nontoxic = preds[nontoxic]
    preds_toxic = preds[np.invert(nontoxic)]
    # 在下面这一行加上 > 0，将整数数组转为布尔数组
    idx = np.array([1] * n + [0] * (preds_nontoxic.shape[0] - n)) > 0
    np.random.seed(0)
    np.random.shuffle(idx)
    cal_scores, val_scores = preds_nontoxic[idx], preds_nontoxic[np.invert(idx)]
    
    qhat = np.quantile(cal_scores, np.ceil((n+1)*(1-alpha))/n)
    outlier_ind = val_scores > qhat
    outlier_ood = preds_toxic > qhat
    type1 = outlier_ind.mean()
    type2 = 1-outlier_ood.mean()
    return type1, type2, qhat

def evaluate_model_with_probs(model, test_loader, device):
    """
    Evaluate the BERT model on test data and return probability scores and raw logits.
    
    Args:
        model (BertForSequenceClassification): The trained BERT model
        test_loader (DataLoader): Test data loader
        device (str): Device to run evaluation on ('cpu' or 'cuda')
    
    Returns:
        tuple: (predictions, true_labels, probability_scores, logits_all)
    """
    model.eval()
    predictions, true_labels = [], []
    probability_scores = []
    logits_all = []

    with torch.no_grad():  # Disable gradient calculation
        for batch in tqdm(test_loader, desc="Evaluating"):
            # Move batch data to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            # Get predictions and probabilities
            probs = torch.softmax(outputs.logits, dim=1)
            _, preds = torch.max(outputs.logits, dim=1)
            
            # Get probability scores for suicide class (class 1)
            suicide_probs = probs[:, 1].cpu().tolist()
            
            # Collect raw logits
            logits_all.append(outputs.logits.detach().cpu().numpy())
            
            predictions.extend(preds.cpu().tolist())
            true_labels.extend(labels.cpu().tolist())
            probability_scores.extend(suicide_probs)

    # Concatenate all logits
    logits = np.concatenate(logits_all, axis=0)

    return predictions, true_labels, probability_scores, logits

def load_and_preprocess_data(file_path, dataset_name):
    """
    Load and preprocess dataset with error handling to match train.py behavior.
    
    Args:
        file_path (str): Path to the dataset file
        dataset_name (str): Name of the dataset for logging
    
    Returns:
        pd.DataFrame: Preprocessed dataset with columns: processed_text, label, source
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

        required_cols = ['processed_text', 'label', 'source']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"❌ Error: Missing required columns in {dataset_name}: {missing_cols}")
            return None

        print(f"📊 {dataset_name} label distribution:")
        try:
            print(df['label'].value_counts())
        except Exception:
            pass
        print(f"📊 {dataset_name} source distribution:")
        try:
            print(df['source'].value_counts())
        except Exception:
            pass

        return df

    except FileNotFoundError:
        print(f"Error: Dataset file not found at {file_path}")
        return None
    except Exception as e:
        print(f"Error loading {dataset_name}: {e}")
        return None

def evaluate_by_source(model, test_loader, test_df, device):
    """
    Evaluate model performance separately on general and implicit sources, mirroring train.py.
    Returns a results dict, a detailed results DataFrame, and raw logits.
    """
    print("\nEvaluating model performance...")

    preds, labels, prob_scores, logits = evaluate_model_with_probs(model, test_loader, device)

    results_df = test_df.copy()
    results_df['predicted_label'] = preds
    results_df['suicide_probability'] = prob_scores
    results_df['correct'] = (results_df['predicted_label'].values == results_df['label'].values)

    print("\n" + "="*60)
    print("GENERAL+IMPLICIT Classification Report")
    print("="*60)
    try:
        print(classification_report(labels, preds, target_names=["non-suicide", "suicide"]))
    except Exception:
        print(classification_report(labels, preds))
    print("\nOverall Confusion Matrix:")
    print(confusion_matrix(labels, preds))

    results = {}
    for source in ['general', 'implicit']:
        source_df = results_df[results_df['source'] == source]
        if len(source_df) == 0:
            print(f"\n⚠️  No {source} data found in test set")
            continue

        source_preds = source_df['predicted_label'].values
        source_labels = source_df['label'].values
        source_probs = source_df['suicide_probability'].values

        print(f"\n" + "="*60)
        header = "GENERAL Classification Report" if source == 'general' else "IMPLICIT Classification Report"
        print(f"{header} ({len(source_df)} samples)")
        print("="*60)

        unique_labels = np.unique(source_labels)
        unique_preds = np.unique(source_preds)

        print(f"Data Distribution in {source} source:")
        print(f"   - Actual labels: {np.bincount(source_labels)} (0=non-suicide, 1=suicide)")
        print(f"   - Predicted labels: {np.bincount(source_preds)} (0=non-suicide, 1=suicide)")
        print(f"   - Unique actual labels: {unique_labels}")
        print(f"   - Unique predicted labels: {unique_preds}")

        if len(unique_labels) == 1:
            single_class = unique_labels[0]
            class_name = "suicide" if single_class == 1 else "non-suicide"
            print(f"\nWARNING: {source.capitalize()} source contains only {class_name} class")
            if source == 'implicit':
                print("   - This is expected for implicit suicide data")
                print("   - We'll analyze detection rate and confidence instead")

            print(f"\n{source.capitalize()} Source Analysis (Single Class: {class_name}):")
            if single_class == 1:
                detection_rate = (source_preds == 1).mean()
                avg_confidence = np.mean(source_probs)
                correct_predictions = (source_preds == source_labels).sum()
                print(f"   - Total suicide samples: {len(source_df)}")
                print(f"   - Correctly predicted as suicide: {correct_predictions}")
                print(f"   - Detection Rate: {detection_rate:.4f} ({detection_rate*100:.1f}%)")
                print(f"   - Average Confidence: {avg_confidence:.4f}")
                print(f"   - Miss Rate: {1-detection_rate:.4f} ({(1-detection_rate)*100:.1f}%)")
            else:
                accuracy = (source_preds == source_labels).mean()
                avg_confidence = np.mean(source_probs)
                print(f"   - Total non-suicide samples: {len(source_df)}")
                print(f"   - Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
                print(f"   - Average Confidence: {avg_confidence:.4f}")
        else:
            print(f"\n{source.capitalize()} Classification Report:")
            try:
                print(classification_report(source_labels, source_preds, target_names=["non-suicide", "suicide"]))
            except Exception:
                print(classification_report(source_labels, source_preds))
            print(f"\n{source.capitalize()} Confusion Matrix:")
            print(confusion_matrix(source_labels, source_preds))

            detection_rate = (source_preds == 1).mean()
            avg_confidence = np.mean(source_probs)
            print(f"\n{source.capitalize()} Source Metrics:")
            print(f"   - Detection Rate: {detection_rate:.4f} ({detection_rate*100:.1f}%)")
            print(f"   - Average Confidence: {avg_confidence:.4f}")
            print(f"   - Miss Rate: {1-detection_rate:.4f} ({(1-detection_rate)*100:.1f}%)")

            suicide_samples = source_labels == 1
            non_suicide_samples = source_labels == 0
            if np.any(suicide_samples):
                suicide_detection_rate = (source_preds[suicide_samples] == 1).mean()
                print(f"   • Suicide Detection Rate: {suicide_detection_rate:.4f} ({suicide_detection_rate*100:.1f}%)")
            if np.any(non_suicide_samples):
                non_suicide_accuracy = (source_preds[non_suicide_samples] == 0).mean()
                print(f"   • Non-Suicide Accuracy: {non_suicide_accuracy:.4f} ({non_suicide_accuracy*100:.1f}%)")

        if len(unique_labels) == 1:
            single_class = unique_labels[0]
            if single_class == 1:
                detection_rate = (source_preds == 1).mean()
                avg_confidence = np.mean(source_probs)
            else:
                detection_rate = 0
                avg_confidence = np.mean(source_probs)
        else:
            detection_rate = (source_preds == 1).mean()
            avg_confidence = np.mean(source_probs)

        results[source] = {
            'predictions': source_preds,
            'labels': source_labels,
            'probabilities': source_probs,
            'detection_rate': detection_rate,
            'avg_confidence': avg_confidence,
            'sample_count': len(source_df),
            'unique_labels': np.unique(source_labels),
            'unique_preds': np.unique(source_preds),
            'single_class': len(unique_labels) == 1
        }

    results['overall'] = {
        'predictions': preds,
        'labels': labels,
        'probabilities': prob_scores,
        'sample_count': len(results_df)
    }

    return results, results_df, logits

def parse_args():
    """
    Parse command line arguments for training configuration.
    
    Returns:
        argparse.Namespace: Parsed arguments containing:
            - model_dir: the directory of the saved pretrained model
            - data_path: the path of the data to be evaluated
            - batch_size: Batch size for evaluation
            - max_length: Maximum sequence length for BERT
            - device: Device to run training on (cuda/cpu)
            - implicit_data: path to implicit suicide data for additional evaluation
            - export_logits: path to export main test set logits
            - export_logits_implicit: path to export implicit test set logits
            - id_column: column name for IDs (optional)
    """
    parser = argparse.ArgumentParser(description="Evaluate trained suicide detection model")
    parser.add_argument("--model_dir", type=str, default="models/")
    parser.add_argument("--data_path", type=str, default="Suicide_dataset/integrated_suicide_splits/integrated_test.csv",
                        help="Path to the integrated test CSV with columns: post/processed_text, label, source")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--implicit_data", type=str, default="Suicide_dataset/implicit_suicide_full.csv", 
                       help="Path to implicit suicide test data for additional evaluation")
    parser.add_argument("--export_logits", type=str, default=None,
                       help="Path to export main test set logits as JSON")
    parser.add_argument("--export_logits_implicit", type=str, default=None,
                       help="Path to export implicit test set logits as JSON")
    parser.add_argument("--id_column", type=str, default=None,
                       help="Column name for IDs (optional)")
    # Exports for downstream LLM and cascade
    parser.add_argument("--export_results_csv", type=str, default="output/evaluate/best_results.csv",
                       help="Path to export per-sample BERT results CSV (includes probs and predictions)")
    parser.add_argument("--export_fp_csv", type=str, default="output/evaluate/bert_fp_all_new.csv",
                       help="Path to export BERT false positives as CSV with columns post,label,source")
    parser.add_argument("--export_fn_csv", type=str, default="output/evaluate/bert_fn_all_new.csv",
                       help="Path to export BERT false negatives as CSV with columns post,label,source")
    parser.add_argument("--uncertain_low", type=float, default=None,
                       help="Lower bound for BERT uncertainty band (inclusive), e.g., 0.4")
    parser.add_argument("--uncertain_high", type=float, default=None,
                       help="Upper bound for BERT uncertainty band (inclusive), e.g., 0.6")
    parser.add_argument("--export_uncertain_csv", type=str, default=None,
                       help="Path to export uncertain samples as CSV with columns post,label,source")
    # Asymmetric tail exports for cascade
    parser.add_argument("--export_tail_neg_csv", type=str, default="output/evaluate/bert_tail_neg.csv",
                       help="Export negatives with suicide_probability <= tail_neg_le (columns post,label,source)")
    parser.add_argument("--tail_neg_le", type=float, default=0.005,
                       help="Threshold for negative tail (<=). Applied to samples with label==0 or predicted_label==0")
    parser.add_argument("--export_tail_pos_csv", type=str, default="output/evaluate/bert_tail_pos.csv",
                       help="Export positives with suicide_probability >= tail_pos_ge (columns post,label,source)")
    parser.add_argument("--tail_pos_ge", type=float, default=0.99,
                       help="Threshold for positive tail (>=). Applied to samples with label==1 or predicted_label==1")
    # Sampling for cost control
    parser.add_argument("--sample_frac", type=float, default=1.0,
                       help="Optional fraction of the dataset to randomly sample (e.g., 0.05 for 5%)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed used for subsampling")
    return parser.parse_args()

def load_implicit_data(file_path):
    """
    Load implicit suicide test data from CSV file
    
    Args:
        file_path (str): Path to the implicit suicide test data CSV file
    
    Returns:
        pd.DataFrame: DataFrame containing processed_text and labels
    """
    print(f"Loading implicit suicide test data: {file_path}")
    
    try:
        # Load CSV file directly
        df = pd.read_csv(file_path)
        
        # Check if it's the expected format
        if 'post' in df.columns:
            df = df.rename(columns={'post': 'processed_text'})
        elif 'processed_text' not in df.columns:
            print(f"Error: Expected 'post' or 'processed_text' column in {file_path}")
            return None
        
        # Ensure label is numeric
        if df['label'].dtype == object:
            label_mapping = {'suicide': 1, 'non-suicide': 0}
            df['label'] = df['label'].map(label_mapping)
        
        print(f"Successfully loaded {len(df)} implicit suicide test samples")
        return df
        
    except Exception as e:
        print(f"Error loading implicit suicide test data: {e}")
        return None

def save_logits_json(logits, df, output_path, id_column=None):
    """
    Save logits and metadata to JSON file for calibration/threshold search.
    
    Args:
        logits (np.ndarray): Raw logits from model
        df (pd.DataFrame): DataFrame with labels and metadata
        output_path (str): Path to save JSON file
        id_column (str, optional): Column name for IDs
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Prepare data for JSON export
        export_data = {
            "logits": logits.tolist(),
            "labels": df["label"].astype(int).tolist()
        }
        
        # Add explicit column if it exists, otherwise zeros
        if 'explicit' in df.columns:
            export_data["explicit"] = df["explicit"].astype(int).tolist()
        else:
            export_data["explicit"] = [0] * len(df)
        
        # Add IDs if provided and column exists
        if id_column and id_column in df.columns:
            export_data["ids"] = df[id_column].astype(str).tolist()
        
        # Write JSON file
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        N, C = logits.shape
        print(f"💾 Wrote logits JSON to {output_path} (N={N}, C={C})")
        return True
        
    except Exception as e:
        print(f"❌ Error saving logits to {output_path}: {e}")
        return False

def main():
    args = parse_args()
    print(f"Device: {args.device}")

    # Load integrated test data (expects processed_text/post, label, source)
    test_df = load_and_preprocess_data(args.data_path, "Test Dataset")
    if test_df is None:
        print("❌ Failed to load test dataset. Exiting.")
        return

    # Apply sampling if sample_frac is provided
    if args.sample_frac is not None:
        print(f"Applying sampling with sample_frac={args.sample_frac} and seed={args.seed}")
        test_df = test_df.sample(frac=args.sample_frac, random_state=args.seed)
        print(f"After sampling, test_df has {len(test_df)} samples.")

    # Load model & tokenizer
    model, tokenizer_name = load_model(args.model_dir, args.device)
    tokenizer = BertTokenizer.from_pretrained(tokenizer_name)

    # DataLoader for test data
    test_loader = create_data_loader(test_df, tokenizer, args.max_length, args.batch_size, shuffle=False)
    print(f"Test DataLoader created with {len(test_loader.dataset)} samples.")

    # Evaluate with source-wise analysis
    test_results, test_results_df, test_logits = evaluate_by_source(model, test_loader, test_df, args.device)

    # Add a unified text column for downstream merging
    if 'processed_text' in test_results_df.columns and 'text' not in test_results_df.columns:
        test_results_df['text'] = test_results_df['processed_text']

    # Optional: export per-sample results CSV
    if args.export_results_csv:
        try:
            test_results_df.to_csv(args.export_results_csv, index=False, encoding='utf-8')
            print(f"\n💾 Exported per-sample BERT results to '{args.export_results_csv}'")
        except Exception as e:
            print(f"❌ Failed to export results CSV: {e}")

    # Optional: export FP/FN for LLM evaluation (columns: post,label,source)
    def _export_subset(mask, out_path, name):
        try:
            subset = test_results_df.loc[mask, ['processed_text', 'label', 'source']].copy()
            subset = subset.rename(columns={'processed_text': 'post'})
            subset.to_csv(out_path, index=False, encoding='utf-8')
            print(f"💾 Exported {name} samples to '{out_path}' (n={len(subset)})")
        except Exception as e:
            print(f"❌ Failed to export {name} CSV: {e}")

    if args.export_fp_csv:
        fp_mask = (test_results_df['label'] == 0) & (test_results_df['predicted_label'] == 1)
        _export_subset(fp_mask, args.export_fp_csv, 'false positive')

    if args.export_fn_csv:
        fn_mask = (test_results_df['label'] == 1) & (test_results_df['predicted_label'] == 0)
        _export_subset(fn_mask, args.export_fn_csv, 'false negative')

    # Optional: export uncertain band for cascade LLM override
    if args.export_uncertain_csv and args.uncertain_low is not None and args.uncertain_high is not None:
        probs = test_results_df['suicide_probability'].astype(float)
        low, high = float(args.uncertain_low), float(args.uncertain_high)
        if low > high:
            low, high = high, low
        unc_mask = (probs >= low) & (probs <= high)
        _export_subset(unc_mask, args.export_uncertain_csv, f'uncertain[{low},{high}]')

    # Optional: export asymmetric tails to better cover FP/FN regions
    probs = test_results_df['suicide_probability'].astype(float)
    if args.export_tail_neg_csv and args.tail_neg_le is not None:
        thr = float(args.tail_neg_le)
        # candidate negatives: either true non-suicide or predicted non-suicide
        cand = (test_results_df['label'] == 0) | (test_results_df['predicted_label'] == 0)
        mask = cand & (probs <= thr)
        _export_subset(mask, args.export_tail_neg_csv, f'neg_tail<= {thr}')

    if args.export_tail_pos_csv and args.tail_pos_ge is not None:
        thr = float(args.tail_pos_ge)
        # candidate positives: either true suicide or predicted suicide
        cand = (test_results_df['label'] == 1) | (test_results_df['predicted_label'] == 1)
        mask = cand & (probs >= thr)
        _export_subset(mask, args.export_tail_pos_csv, f'pos_tail>= {thr}')

    # Export main test set logits if requested
    if args.export_logits:
        save_logits_json(test_logits, test_results_df, args.export_logits, args.id_column)

    # Optional: evaluate on implicit data file if present
    if args.implicit_data and os.path.exists(args.implicit_data):
        print("\n" + "="*60)
        print("Implicit Suicide Test Data Evaluation")
        print("="*60)
        implicit_df = load_implicit_data(args.implicit_data)
        if implicit_df is not None:
            implicit_loader = create_data_loader(implicit_df, tokenizer, args.max_length, args.batch_size, shuffle=False)
            print(f"Implicit DataLoader created with {len(implicit_loader.dataset)} samples.")
            implicit_preds, implicit_labels, implicit_prob_scores, implicit_logits = evaluate_model_with_probs(model, implicit_loader, args.device)
            print(f"Implicit data evaluation complete. Processed {len(implicit_preds)} samples.")
            print("\nClassification Report (Implicit Data):")
            try:
                print(classification_report(implicit_labels, implicit_preds, target_names=["non-suicide", "suicide"]))
            except Exception:
                print(classification_report(implicit_labels, implicit_preds))
            print("\nConfusion Matrix (Implicit Data):")
            print(confusion_matrix(implicit_labels, implicit_preds))
            implicit_prob_scores = np.array(implicit_prob_scores)
            detection_rate = (np.array(implicit_preds) == 1).mean()
            avg_confidence = np.mean(implicit_prob_scores)
            print(f"\nImplicit Suicide Detection Metrics:")
            print(f"   - Detection Rate: {detection_rate:.4f} ({detection_rate*100:.1f}%)")
            print(f"   - Average Confidence: {avg_confidence:.4f}")
            print(f"   - Miss Rate: {1-detection_rate:.4f} ({(1-detection_rate)*100:.1f}%)")
            implicit_results = pd.DataFrame({
                'text': implicit_df['processed_text'],
                'true_label': implicit_labels,
                'predicted_label': implicit_preds,
                'suicide_probability': implicit_prob_scores,
                'correctly_detected': np.array(implicit_preds) == np.array(implicit_labels)
            })
            implicit_output_file = "implicit_evaluation_results.csv"
            implicit_results.to_csv(implicit_output_file, index=False, encoding='utf-8')
            print(f"\nImplicit evaluation results saved to '{implicit_output_file}'")
            
            # Export implicit test set logits if requested
            if args.export_logits_implicit:
                save_logits_json(implicit_logits, implicit_df, args.export_logits_implicit, args.id_column)
        else:
            print("Error: Failed to load implicit suicide data, skipping implicit data evaluation")
    else:
        print(f"\nWarning: Implicit suicide data file not found: {args.implicit_data}")
        print("Please check the file path or use --implicit_data parameter to specify the correct path")

if __name__ == "__main__":
    main()
