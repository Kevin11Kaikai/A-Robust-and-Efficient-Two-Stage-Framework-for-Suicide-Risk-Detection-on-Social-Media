# scripts/train.py
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# Add the project root directory to Python path
# This allows importing modules from the src directory

import argparse
import random
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from transformers import BertTokenizer
from src.dataset import create_data_loader
from src.model import build_model, build_optimizer_scheduler, train_model, evaluate_model, save_model
from scripts.evaluate import evaluate_model_with_probs
from src.preprocess import engineer_features
import numpy as np

def set_seed(seed: int):
    """
    Set random seeds for reproducibility across Python, NumPy, and PyTorch.
    
    Args:
        seed (int): Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_args():
    """
    Parse command line arguments for training configuration.
    
    Returns:
        argparse.Namespace: Parsed arguments containing:
            - train_data: Path to the training dataset
            - valid_data: Path to the validation dataset  
            - test_data: Path to the test dataset
            - model_name: BERT model variant to use
            - epochs: Number of training epochs
            - batch_size: Batch size for training
            - max_length: Maximum sequence length for BERT
            - lr: Learning rate for optimizer
            - seed: Random seed for reproducibility
            - device: Device to run training on (cuda/cpu)
            - save_dir: Directory to save the model
    """
    parser = argparse.ArgumentParser(description="Train suicide detection classifier")
    parser.add_argument("--train_data", type=str, default="Suicide_dataset/Suicide_Detection_splits/Suicide_Detection_train.csv",
                      help="Path to the training dataset CSV file (updated default: Suicide_Detection_splits)")
    parser.add_argument("--valid_data", type=str, default="Suicide_dataset/Suicide_Detection_splits/Suicide_Detection_valid.csv",
                      help="Path to the validation dataset CSV file (updated default: Suicide_Detection_splits)")
    parser.add_argument("--test_data", type=str, default="Suicide_dataset/Suicide_Detection_splits/Suicide_Detection_test.csv",
                      help="Path to the test dataset CSV file (updated default: Suicide_Detection_splits)")
    parser.add_argument("--model_name", type=str, default="bert-base-uncased",
                      help="Name of the pre-trained BERT model to use")
    parser.add_argument("--epochs", type=int, default=3,
                      help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32,
                      help="Batch size for training")
    parser.add_argument("--max_length", type=int, default=128,
                      help="Maximum sequence length for BERT")
    parser.add_argument("--lr", type=float, default=2e-5,
                      help="Learning rate for optimizer")
    parser.add_argument("--seed", type=int, default=42,
                      help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, 
                      default="cuda" if torch.cuda.is_available() else "cpu",
                      help="Device to run training on (cuda/cpu)")
    parser.add_argument("--save_dir", type=str, default="models_general/",
                      help="Directory to save the trained model (updated default: models_general)")
    return parser.parse_args()

def load_and_preprocess_data(file_path, dataset_name):
    """
    Load and preprocess dataset with error handling
    
    Args:
        file_path (str): Path to the dataset file
        dataset_name (str): Name of the dataset for logging
    
    Returns:
        pd.DataFrame: Preprocessed dataset
    """
    try:
        df = pd.read_csv(file_path)
        print(f"Successfully loaded {dataset_name} with {len(df)} samples")
        
        # Check required columns
        required_cols = ['post', 'label', 'source']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"Error: Missing required columns in {dataset_name}: {missing_cols}")
            return None
            
        # Convert labels to binary (assuming 'suicide'=1, 'non-suicide'=0)
        label_mapping = {'suicide': 1, 'non-suicide': 0}
        df['label'] = df['label'].map(label_mapping)
        
        # Rename 'post' to 'processed_text' for compatibility
        df = df.rename(columns={'post': 'processed_text'})
        
        print(f"{dataset_name} label distribution:")
        print(df['label'].value_counts())
        print(f"{dataset_name} source distribution:")
        print(df['source'].value_counts())
        
        return df
        
    except FileNotFoundError:
        print(f"Error: Dataset file not found at {file_path}")
        return None
    except Exception as e:
        print(f"Error loading {dataset_name}: {e}")
        return None

def evaluate_by_source(model, test_loader, test_df, device):
    """
    Evaluate model performance separately on general and implicit sources
    
    Args:
        model: Trained model
        test_loader: DataLoader for test data
        test_df: Test dataframe with source information
        device: Device to run evaluation on
    
    Returns:
        dict: Evaluation results for overall, general, and implicit
    """
    print("\n🔍 Evaluating model performance...")
    
    # Get predictions and probabilities
    preds, labels, prob_scores, _ = evaluate_model_with_probs(model, test_loader, device)
    
    # Create results dataframe
    results_df = test_df.copy()
    results_df['predicted_label'] = preds
    results_df['suicide_probability'] = prob_scores
    # Element-wise correctness (previously was list == list giving a single bool)
    results_df['correct'] = (np.array(preds) == np.array(labels))
    
    # Overall performance
    print("\n" + "="*60)
    print("📊 OVERALL TEST PERFORMANCE")
    print("="*60)
    print(classification_report(labels, preds, target_names=["non-suicide", "suicide"]))
    print("\n🧾 Overall Confusion Matrix:")
    print(confusion_matrix(labels, preds))
    
    # Performance by source
    results = {}
    
    # Dynamically evaluate for each unique source value found in the dataset
    unique_sources = list(test_df['source'].unique()) if 'source' in test_df.columns else []
    if not unique_sources:
        print("\n⚠️  No 'source' column found; skipping per-source evaluation.")
    for source in unique_sources:
        source_df = results_df[results_df['source'] == source]
        if len(source_df) == 0:
            print(f"\n⚠️  No {source} data found in test set")
            continue
            
        source_preds = source_df['predicted_label'].values
        source_labels = source_df['label'].values
        source_probs = source_df['suicide_probability'].values
        
        print(f"\n" + "="*60)
        print(f"📊 {source.upper()} SOURCE PERFORMANCE ({len(source_df)} samples)")
        print("="*60)
        
        # Check data distribution
        unique_labels = np.unique(source_labels)
        unique_preds = np.unique(source_preds)
        
        print(f"📊 Data Distribution in {source} source:")
        print(f"   • Actual labels: {np.bincount(source_labels)} (0=non-suicide, 1=suicide)")
        print(f"   • Predicted labels: {np.bincount(source_preds)} (0=non-suicide, 1=suicide)")
        print(f"   • Unique actual labels: {unique_labels}")
        print(f"   • Unique predicted labels: {unique_preds}")
        
        # Handle single class scenarios
        if len(unique_labels) == 1:
            single_class = unique_labels[0]
            class_name = "suicide" if single_class == 1 else "non-suicide"
            print(f"\n⚠️  {source.capitalize()} source contains only {class_name} class")
            
            if source == 'implicit':
                print("   • This is expected for implicit suicide data")
                print("   • We'll analyze detection rate and confidence instead")
            
            # For single class, we can't use classification_report
            print(f"\n🎯 {source.capitalize()} Source Analysis (Single Class: {class_name}):")
            
            if single_class == 1:  # All are suicide
                # Calculate detection rate (how many were correctly predicted as suicide)
                detection_rate = (source_preds == 1).mean()
                avg_confidence = np.mean(source_probs)
                correct_predictions = (source_preds == source_labels).sum()
                
                print(f"   • Total suicide samples: {len(source_df)}")
                print(f"   • Correctly predicted as suicide: {correct_predictions}")
                print(f"   • Detection Rate: {detection_rate:.4f} ({detection_rate*100:.1f}%)")
                print(f"   • Average Confidence: {avg_confidence:.4f}")
                print(f"   • Miss Rate: {1-detection_rate:.4f} ({(1-detection_rate)*100:.1f}%)")
                
                # Additional analysis for implicit suicide data
                if source == 'implicit':
                    print(f"\n🔍 Implicit Suicide Detection Analysis:")
                    print(f"   • Model correctly identified {correct_predictions}/{len(source_df)} implicit suicide expressions")
                    print(f"   • This represents the model's ability to detect subtle suicide signals")
                    
            else:  # All are non-suicide
                accuracy = (source_preds == source_labels).mean()
                avg_confidence = np.mean(source_probs)
                print(f"   • Total non-suicide samples: {len(source_df)}")
                print(f"   • Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
                print(f"   • Average Confidence: {avg_confidence:.4f}")
                
        else:
            # Multiple classes - use standard classification metrics
            print(f"\n📊 {source.capitalize()} Classification Report:")
            print(classification_report(source_labels, source_preds, target_names=["non-suicide", "suicide"]))
            
            print(f"\n🧾 {source.capitalize()} Confusion Matrix:")
            print(confusion_matrix(source_labels, source_preds))
            
            # Calculate additional metrics
            detection_rate = (source_preds == 1).mean()
            avg_confidence = np.mean(source_probs)
            
            print(f"\n🎯 {source.capitalize()} Source Metrics:")
            print(f"   • Detection Rate: {detection_rate:.4f} ({detection_rate*100:.1f}%)")
            print(f"   • Average Confidence: {avg_confidence:.4f}")
            print(f"   • Miss Rate: {1-detection_rate:.4f} ({(1-detection_rate)*100:.1f}%)")
            
            # Additional analysis
            suicide_samples = source_labels == 1
            non_suicide_samples = source_labels == 0
            
            if np.any(suicide_samples):
                suicide_detection_rate = (source_preds[suicide_samples] == 1).mean()
                print(f"   • Suicide Detection Rate: {suicide_detection_rate:.4f} ({suicide_detection_rate*100:.1f}%)")
            
            if np.any(non_suicide_samples):
                non_suicide_accuracy = (source_preds[non_suicide_samples] == 0).mean()
                print(f"   • Non-Suicide Accuracy: {non_suicide_accuracy:.4f} ({non_suicide_accuracy*100:.1f}%)")
        
        # Store results
        if len(unique_labels) == 1:
            single_class = unique_labels[0]
            if single_class == 1:  # All suicide
                detection_rate = (source_preds == 1).mean()
                avg_confidence = np.mean(source_probs)
            else:  # All non-suicide
                detection_rate = 0  # No suicide to detect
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
            'unique_labels': unique_labels,
            'unique_preds': unique_preds,
            'single_class': len(unique_labels) == 1
        }
    
    # Overall results
    results['overall'] = {
        'predictions': preds,
        'labels': labels,
        'probabilities': prob_scores,
        'sample_count': len(results_df)
    }
    
    return results, results_df

def main():
    """
    Main training function that:
    1. Loads and preprocesses the integrated datasets
    2. Sets up the model and training components
    3. Trains the model
    4. Evaluates the model on validation set
    5. Evaluates the model on test set with source-wise analysis
    6. Saves the trained model
    """
    # Parse command line arguments
    args = parse_args()
    
    # Set random seed for reproducibility
    set_seed(args.seed)
    
    print(f"📡 Device: {args.device}")
    print(f"🌱 Random Seed: {args.seed}")
    print(f"📊 Training Dataset: {args.train_data}")
    print(f"📊 Validation Dataset: {args.valid_data}")
    print(f"📊 Test Dataset: {args.test_data}")

    # Load and preprocess datasets
    train_df = load_and_preprocess_data(args.train_data, "Training Dataset")
    valid_df = load_and_preprocess_data(args.valid_data, "Validation Dataset")
    test_df = load_and_preprocess_data(args.test_data, "Test Dataset")
    
    if train_df is None or valid_df is None or test_df is None:
        print("❌ Failed to load one or more datasets. Exiting.")
        return

    # Initialize BERT tokenizer
    tokenizer = BertTokenizer.from_pretrained(args.model_name)

    # Create data loaders
    train_loader = create_data_loader(train_df, tokenizer, args.max_length, args.batch_size)
    valid_loader = create_data_loader(valid_df, tokenizer, args.max_length, args.batch_size, shuffle=False)
    test_loader = create_data_loader(test_df, tokenizer, args.max_length, args.batch_size, shuffle=False)

    print(f"\n📦 DataLoaders created:")
    print(f"   • Training: {len(train_loader.dataset)} samples")
    print(f"   • Validation: {len(valid_loader.dataset)} samples")
    print(f"   • Test: {len(test_loader.dataset)} samples")

    # Initialize BERT model for binary classification
    model = build_model(args.model_name, num_labels=2, device=args.device)

    # Set up optimizer and learning rate scheduler
    optimizer, scheduler = build_optimizer_scheduler(model, train_loader, args.epochs, args.lr)

    # Training loop
    print(f"\n🚀 Starting training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        print(f"\n🚀 Epoch {epoch + 1}/{args.epochs}")
        # Train for one epoch and get average loss
        avg_loss = train_model(model, train_loader, optimizer, scheduler, args.device)
        print(f"📉 Train Loss: {avg_loss:.4f}")

    # Evaluate model on validation set
    print("\n🔍 Validation Set Evaluation...")
    valid_preds, valid_labels = evaluate_model(model, valid_loader, args.device)
    print("\n📊 Validation Classification Report:")
    print(classification_report(valid_labels, valid_preds, target_names=["non-suicide", "suicide"]))
    print("\n🧾 Validation Confusion Matrix:")
    print(confusion_matrix(valid_labels, valid_preds))

    # Evaluate model on test set with source-wise analysis
    test_results, test_results_df = evaluate_by_source(model, test_loader, test_df, args.device)

    # Save the trained model and tokenizer
    save_model(model, tokenizer, args.save_dir)
    
    # Save detailed test results
    test_output_file = os.path.join(args.save_dir, "test_evaluation_results.csv")
    test_results_df.to_csv(test_output_file, index=False, encoding='utf-8')
    print(f"\n💾 Detailed test results saved to '{test_output_file}'")
    
    # Print summary
    print(f"\n" + "="*60)
    print("📋 TRAINING SUMMARY")
    print("="*60)
    print(f"✅ Model trained successfully on {len(train_df)} samples")
    print(f"✅ Model saved to '{args.save_dir}'")
    print(f"✅ Test evaluation completed with source-wise analysis")
    print(f"✅ Detailed results saved to '{test_output_file}'")

if __name__ == "__main__":
    main()
