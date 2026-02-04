"""
Extract Hidden States and Attention Weights from Transformer Models
and visualize with t-SNE for error analysis.

This script:
1. Extracts hidden states and attention weights from BERT, RoBERTa, DeBERTa
2. Separates correct and incorrect predictions
3. Visualizes features using t-SNE
4. Analyzes differences between correct and error cases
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
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import seaborn as sns

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from transformers import (
    BertTokenizer, 
    RobertaTokenizer, 
    DebertaV2Tokenizer,
    AutoModelForSequenceClassification
)
from src.dataset import create_data_loader as create_bert_data_loader
from src_rebuttal.dataset_roberta import create_data_loader as create_roberta_data_loader
from src_rebuttal.dataset_deberta import create_data_loader as create_deberta_data_loader
from scripts_rebuttal.evaluate import load_implicit_data


def load_model_and_tokenizer(model_type: str, model_dir: str, device: str):
    """
    Load model and tokenizer with output_hidden_states and output_attentions enabled.
    
    Args:
        model_type: 'bert', 'roberta', or 'deberta'
        model_dir: Directory containing the saved model
        device: Device to load model on
    
    Returns:
        tuple: (model, tokenizer)
    """
    if model_type == 'bert':
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            output_hidden_states=True,
            output_attentions=True
        )
    elif model_type == 'roberta':
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            output_hidden_states=True,
            output_attentions=True
        )
    elif model_type == 'deberta':
        tokenizer = DebertaV2Tokenizer.from_pretrained('microsoft/deberta-v3-base')
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            output_hidden_states=True,
            output_attentions=True,
            use_safetensors=True
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model = model.to(device)
    model.eval()
    return model, tokenizer


def extract_features(model, data_loader, device, model_type: str, df: pd.DataFrame, layer_idx: int = -1):
    """
    Extract hidden states and attention weights from model.
    
    Args:
        model: Transformer model
        data_loader: DataLoader for the dataset
        device: Device to run on
        model_type: 'bert', 'roberta', or 'deberta'
        df: DataFrame containing the original data (for text retrieval)
        layer_idx: Which layer to extract (-1 for last layer, or specific index)
    
    Returns:
        dict: {
            'hidden_states': np.array of shape (N, hidden_size),
            'attention_weights': np.array of shape (N, seq_len, seq_len),
            'attention_masks': np.array of shape (N, seq_len),  # Added for CLS attention extraction
            'predictions': List of predictions,
            'true_labels': List of true labels,
            'probabilities': List of probabilities,
            'texts': List of texts
        }
    """
    hidden_states_list = []
    attention_weights_list = []
    attention_masks_list = []
    predictions_list = []
    true_labels_list = []
    probabilities_list = []
    texts_list = []
    
    model.eval()
    sample_idx = 0
    with torch.no_grad():
        for batch in tqdm(data_loader, desc=f"Extracting {model_type} features"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            # Get texts from DataFrame
            batch_size = len(labels)
            batch_texts = []
            for i in range(batch_size):
                if sample_idx < len(df):
                    text = str(df.iloc[sample_idx]['processed_text'])
                    batch_texts.append(text)
                    sample_idx += 1
                else:
                    batch_texts.append('')
            
            # Forward pass with hidden states and attentions
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                output_attentions=True
            )
            
            # Get predictions
            probs = torch.softmax(outputs.logits, dim=1)
            _, preds = torch.max(outputs.logits, dim=1)
            suicide_probs = probs[:, 1].cpu().tolist()
            
            # Extract hidden states
            # hidden_states is a tuple of (embedding_output, layer1, layer2, ..., layer12)
            all_hidden_states = outputs.hidden_states
            
            # Use specified layer (default: last layer)
            if layer_idx == -1:
                layer_hidden = all_hidden_states[-1]  # Last layer
            else:
                layer_hidden = all_hidden_states[layer_idx]
            
            # Extract CLS token hidden state (first token)
            cls_hidden = layer_hidden[:, 0, :].cpu().numpy()  # Shape: (batch_size, hidden_size)
            hidden_states_list.append(cls_hidden)
            
            # Extract attention weights
            # attentions is a tuple of (layer1_attn, layer2_attn, ..., layer12_attn)
            all_attentions = outputs.attentions
            
            # Use specified layer
            if layer_idx == -1:
                layer_attention = all_attentions[-1]  # Last layer
            else:
                layer_attention = all_attentions[layer_idx]
            
            # Average over all heads: (batch_size, num_heads, seq_len, seq_len) -> (batch_size, seq_len, seq_len)
            avg_attention = layer_attention.mean(dim=1).cpu().numpy()
            attention_weights_list.append(avg_attention)
            
            # Save attention masks for CLS attention pattern extraction
            attention_masks_list.append(attention_mask.cpu().numpy())
            
            predictions_list.extend(preds.cpu().tolist())
            true_labels_list.extend(labels.cpu().tolist())
            probabilities_list.extend(suicide_probs)
            texts_list.extend(batch_texts)
    
    return {
        'hidden_states': np.vstack(hidden_states_list),
        'attention_weights': np.concatenate(attention_weights_list, axis=0),
        'attention_masks': np.concatenate(attention_masks_list, axis=0),
        'predictions': predictions_list,
        'true_labels': true_labels_list,
        'probabilities': probabilities_list,
        'texts': texts_list
    }


def compute_attention_statistics(attention_weights, attention_mask):
    """
    Compute statistics from attention weights.
    
    Args:
        attention_weights: (seq_len, seq_len) attention matrix
        attention_mask: (seq_len,) mask indicating valid tokens
    
    Returns:
        dict: Statistics about attention patterns
    """
    # Mask out padding tokens
    valid_len = attention_mask.sum()
    if valid_len == 0:
        return {
            'mean_attention': 0.0,
            'max_attention': 0.0,
            'attention_entropy': 0.0,
            'attention_concentration': 0.0
        }
    
    valid_attention = attention_weights[:valid_len, :valid_len]
    
    # Mean attention
    mean_attn = valid_attention.mean()
    
    # Max attention
    max_attn = valid_attention.max()
    
    # Attention entropy (measure of concentration)
    # Flatten and normalize
    flat_attn = valid_attention.flatten()
    flat_attn = flat_attn / (flat_attn.sum() + 1e-10)
    entropy = -np.sum(flat_attn * np.log(flat_attn + 1e-10))
    
    # Attention concentration (inverse of entropy)
    concentration = 1.0 / (entropy + 1e-10)
    
    return {
        'mean_attention': float(mean_attn),
        'max_attention': float(max_attn),
        'attention_entropy': float(entropy),
        'attention_concentration': float(concentration)
    }


def visualize_with_tsne(features_dict: Dict, output_dir: str, model_type: str, dataset_name: str):
    """
    Visualize features using t-SNE.
    
    Args:
        features_dict: Dictionary containing features and labels
        output_dir: Directory to save visualizations
        model_type: Model name for labeling
        dataset_name: Dataset name for labeling
    """
    os.makedirs(output_dir, exist_ok=True)
    
    hidden_states = features_dict['hidden_states']
    predictions = np.array(features_dict['predictions'])
    true_labels = np.array(features_dict['true_labels'])
    probabilities = np.array(features_dict['probabilities'])
    
    # Determine correct vs incorrect
    is_correct = (predictions == true_labels)
    is_error = ~is_correct
    
    print(f"\n{model_type} on {dataset_name}:")
    print(f"  Total samples: {len(hidden_states)}")
    print(f"  Correct: {is_correct.sum()} ({is_correct.mean()*100:.2f}%)")
    print(f"  Errors: {is_error.sum()} ({is_error.mean()*100:.2f}%)")
    
    # Apply PCA first to reduce dimensionality (t-SNE works better on lower dim)
    print("  Applying PCA...")
    pca = PCA(n_components=50, random_state=42)
    hidden_states_pca = pca.fit_transform(hidden_states)
    print(f"  PCA explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    
    # Apply t-SNE
    print("  Applying t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000, verbose=1)
    hidden_states_2d = tsne.fit_transform(hidden_states_pca)
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Correct vs Error
    ax1 = axes[0]
    scatter1 = ax1.scatter(
        hidden_states_2d[is_correct, 0], 
        hidden_states_2d[is_correct, 1],
        c='green', alpha=0.5, s=20, label='Correct'
    )
    scatter2 = ax1.scatter(
        hidden_states_2d[is_error, 0], 
        hidden_states_2d[is_error, 1],
        c='red', alpha=0.5, s=20, label='Error'
    )
    ax1.set_xlabel('t-SNE Dimension 1')
    ax1.set_ylabel('t-SNE Dimension 2')
    ax1.set_title(f'{model_type.upper()} - Correct vs Error Predictions\n{dataset_name}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Confidence (probability) coloring
    ax2 = axes[1]
    scatter3 = ax2.scatter(
        hidden_states_2d[:, 0],
        hidden_states_2d[:, 1],
        c=probabilities,
        cmap='viridis',
        alpha=0.6,
        s=20
    )
    ax2.set_xlabel('t-SNE Dimension 1')
    ax2.set_ylabel('t-SNE Dimension 2')
    ax2.set_title(f'{model_type.upper()} - Confidence Scores\n{dataset_name}')
    plt.colorbar(scatter3, ax=ax2, label='P(suicide)')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, f'{model_type}_{dataset_name}_tsne.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  Saved visualization to {output_path}")
    plt.close()
    
    # Additional plot: Separate correct and error distributions
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Correct predictions
    ax1 = axes[0]
    if is_correct.sum() > 0:
        ax1.scatter(
            hidden_states_2d[is_correct, 0],
            hidden_states_2d[is_correct, 1],
            c=probabilities[is_correct],
            cmap='Greens',
            alpha=0.6,
            s=20
        )
    ax1.set_xlabel('t-SNE Dimension 1')
    ax1.set_ylabel('t-SNE Dimension 2')
    ax1.set_title(f'{model_type.upper()} - Correct Predictions Only\n{dataset_name}')
    ax1.grid(True, alpha=0.3)
    
    # Error predictions
    ax2 = axes[1]
    if is_error.sum() > 0:
        scatter = ax2.scatter(
            hidden_states_2d[is_error, 0],
            hidden_states_2d[is_error, 1],
            c=probabilities[is_error],
            cmap='Reds',
            alpha=0.6,
            s=20
        )
        plt.colorbar(scatter, ax=ax2, label='P(suicide)')
    ax2.set_xlabel('t-SNE Dimension 1')
    ax2.set_ylabel('t-SNE Dimension 2')
    ax2.set_title(f'{model_type.upper()} - Error Predictions Only\n{dataset_name}')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, f'{model_type}_{dataset_name}_tsne_separated.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  Saved separated visualization to {output_path}")
    plt.close()
    
    return hidden_states_2d


def extract_cls_attention_pattern(attention_weights: np.ndarray, attention_masks: np.ndarray, max_length: int = 128):
    """
    Extract CLS token attention pattern from attention weights.
    
    CLS token attention pattern: attention weights from CLS token (position 0) to all other tokens.
    This represents what the CLS token "attends to" in the sequence.
    
    Args:
        attention_weights: (N, seq_len, seq_len) attention matrices
        attention_masks: (N, seq_len) masks indicating valid tokens (1=valid, 0=padding)
        max_length: Maximum sequence length
    
    Returns:
        np.ndarray: (N, max_length) CLS token attention pattern
    """
    N = attention_weights.shape[0]
    cls_attention_patterns = []
    
    for i in range(N):
        # Get CLS token attention (first row of attention matrix)
        # This is what CLS token attends to for each position in the sequence
        cls_attention = attention_weights[i, 0, :].copy()  # (seq_len,)
        
        # Get valid length from attention mask
        valid_len = int(attention_masks[i].sum())
        
        # Truncate to valid length (remove padding positions)
        if valid_len > 0 and valid_len < len(cls_attention):
            cls_attention = cls_attention[:valid_len]
        elif valid_len == 0:
            # Fallback: use first max_length tokens
            cls_attention = cls_attention[:max_length]
        
        # Pad or truncate to max_length for consistent dimensions
        if len(cls_attention) < max_length:
            padded = np.zeros(max_length)
            padded[:len(cls_attention)] = cls_attention
            cls_attention = padded
        elif len(cls_attention) > max_length:
            cls_attention = cls_attention[:max_length]
        
        cls_attention_patterns.append(cls_attention)
    
    return np.array(cls_attention_patterns)


def visualize_high_confidence_comparison(features_dict: Dict, output_dir: str, model_type: str, dataset_name: str, 
                                         thresholds: List[float] = [0.90, 0.95, 0.99]):
    """
    Visualize high-confidence error samples vs high-confidence correct samples using t-SNE.
    
    Args:
        features_dict: Dictionary containing features and labels
        output_dir: Directory to save visualizations
        model_type: Model name for labeling
        dataset_name: Dataset name for labeling
        thresholds: List of confidence thresholds to analyze
    """
    os.makedirs(output_dir, exist_ok=True)
    
    hidden_states = features_dict['hidden_states']
    attention_weights = features_dict['attention_weights']
    attention_masks = features_dict.get('attention_masks', None)
    predictions = np.array(features_dict['predictions'])
    true_labels = np.array(features_dict['true_labels'])
    probabilities = np.array(features_dict['probabilities'])
    
    # Determine correct vs incorrect
    is_correct = (predictions == true_labels)
    is_error = ~is_correct
    
    # Calculate confidence scores
    confidence_scores = np.maximum(probabilities, 1 - probabilities)
    
    print(f"\n{model_type.upper()} on {dataset_name}:")
    print(f"  Total samples: {len(hidden_states)}")
    print(f"  Correct: {is_correct.sum()} ({is_correct.mean()*100:.2f}%)")
    print(f"  Errors: {is_error.sum()} ({is_error.mean()*100:.2f}%)")
    
    # Extract CLS attention patterns if available
    if attention_masks is not None:
        cls_attention_patterns = extract_cls_attention_pattern(attention_weights, attention_masks)
        print(f"  CLS attention patterns extracted: {cls_attention_patterns.shape}")
    else:
        cls_attention_patterns = None
        print(f"  Warning: attention_masks not available, skipping attention visualization")
    
    # For each threshold, create visualizations
    for threshold in thresholds:
        print(f"\n  Processing threshold {threshold}...")
        
        # Filter high-confidence samples
        high_conf_mask = confidence_scores >= threshold
        high_conf_correct = high_conf_mask & is_correct
        high_conf_error = high_conf_mask & is_error
        
        print(f"    High-confidence (≥{threshold}): {high_conf_mask.sum()} samples")
        print(f"      - Correct: {high_conf_correct.sum()}")
        print(f"      - Error: {high_conf_error.sum()}")
        
        if high_conf_mask.sum() == 0:
            print(f"    Skipping threshold {threshold}: no high-confidence samples")
            continue
        
        # ========== Hidden States Visualization ==========
        # Prepare data
        hc_hidden_states = hidden_states[high_conf_mask]
        hc_is_correct = is_correct[high_conf_mask]
        hc_is_error = is_error[high_conf_mask]
        hc_probs = probabilities[high_conf_mask]
        
        # Apply PCA
        print(f"    Applying PCA to hidden states...")
        pca = PCA(n_components=50, random_state=42)
        hc_hidden_pca = pca.fit_transform(hc_hidden_states)
        print(f"    PCA explained variance: {pca.explained_variance_ratio_.sum():.4f}")
        
        # Apply t-SNE
        print(f"    Applying t-SNE to hidden states...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, hc_hidden_states.shape[0] - 1), 
                   n_iter=1000, verbose=0)
        hc_hidden_2d = tsne.fit_transform(hc_hidden_pca)
        
        # Create visualization
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        
        # Plot correct samples
        if hc_is_correct.sum() > 0:
            ax.scatter(
                hc_hidden_2d[hc_is_correct, 0],
                hc_hidden_2d[hc_is_correct, 1],
                c='green', alpha=0.6, s=50, label=f'Correct (n={hc_is_correct.sum()})',
                edgecolors='darkgreen', linewidths=0.5
            )
        
        # Plot error samples
        if hc_is_error.sum() > 0:
            ax.scatter(
                hc_hidden_2d[hc_is_error, 0],
                hc_hidden_2d[hc_is_error, 1],
                c='red', alpha=0.6, s=50, label=f'Error (n={hc_is_error.sum()})',
                edgecolors='darkred', linewidths=0.5
            )
        
        ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
        ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
        ax.set_title(f'{model_type.upper()} - High Confidence (≥{threshold}) Samples\n{dataset_name} - Hidden States', 
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(output_dir, f'{model_type}_{dataset_name}_hce_thresh{threshold}_hidden_states.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"    Saved hidden states visualization to {output_path}")
        plt.close()
        
        # ========== Attention Patterns Visualization ==========
        if cls_attention_patterns is not None:
            # Prepare data
            hc_attention_patterns = cls_attention_patterns[high_conf_mask]
            
            # Apply PCA
            print(f"    Applying PCA to attention patterns...")
            pca_attn = PCA(n_components=50, random_state=42)
            hc_attention_pca = pca_attn.fit_transform(hc_attention_patterns)
            print(f"    PCA explained variance: {pca_attn.explained_variance_ratio_.sum():.4f}")
            
            # Apply t-SNE
            print(f"    Applying t-SNE to attention patterns...")
            tsne_attn = TSNE(n_components=2, random_state=42, 
                           perplexity=min(30, hc_attention_patterns.shape[0] - 1),
                           n_iter=1000, verbose=0)
            hc_attention_2d = tsne_attn.fit_transform(hc_attention_pca)
            
            # Create visualization
            fig, ax = plt.subplots(1, 1, figsize=(10, 8))
            
            # Plot correct samples
            if hc_is_correct.sum() > 0:
                ax.scatter(
                    hc_attention_2d[hc_is_correct, 0],
                    hc_attention_2d[hc_is_correct, 1],
                    c='green', alpha=0.6, s=50, label=f'Correct (n={hc_is_correct.sum()})',
                    edgecolors='darkgreen', linewidths=0.5
                )
            
            # Plot error samples
            if hc_is_error.sum() > 0:
                ax.scatter(
                    hc_attention_2d[hc_is_error, 0],
                    hc_attention_2d[hc_is_error, 1],
                    c='red', alpha=0.6, s=50, label=f'Error (n={hc_is_error.sum()})',
                    edgecolors='darkred', linewidths=0.5
                )
            
            ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
            ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
            ax.set_title(f'{model_type.upper()} - High Confidence (≥{threshold}) Samples\n{dataset_name} - Attention Patterns', 
                        fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            output_path = os.path.join(output_dir, f'{model_type}_{dataset_name}_hce_thresh{threshold}_attention.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"    Saved attention patterns visualization to {output_path}")
            plt.close()
        else:
            print(f"    Skipping attention visualization: attention_masks not available")


def analyze_feature_differences(features_dict: Dict, output_dir: str, model_type: str, dataset_name: str):
    """
    Analyze statistical differences between correct and error cases.
    
    Args:
        features_dict: Dictionary containing features and labels
        output_dir: Directory to save analysis
        model_type: Model name
        dataset_name: Dataset name
    """
    hidden_states = features_dict['hidden_states']
    predictions = np.array(features_dict['predictions'])
    true_labels = np.array(features_dict['true_labels'])
    probabilities = np.array(features_dict['probabilities'])
    
    is_correct = (predictions == true_labels)
    is_error = ~is_correct
    
    if is_error.sum() == 0:
        print(f"  No errors found for {model_type} on {dataset_name}, skipping analysis")
        return
    
    # Compute statistics
    correct_features = hidden_states[is_correct]
    error_features = hidden_states[is_error]
    
    correct_mean = correct_features.mean(axis=0)
    error_mean = error_features.mean(axis=0)
    
    correct_std = correct_features.std(axis=0)
    error_std = error_features.std(axis=0)
    
    # Feature difference
    feature_diff = np.abs(correct_mean - error_mean)
    top_diff_indices = np.argsort(feature_diff)[-10:][::-1]  # Top 10 different features
    
    # Probability statistics
    correct_probs = probabilities[is_correct]
    error_probs = probabilities[is_error]
    
    analysis = {
        'model': model_type,
        'dataset': dataset_name,
        'total_samples': len(hidden_states),
        'correct_count': int(is_correct.sum()),
        'error_count': int(is_error.sum()),
        'correct_rate': float(is_correct.mean()),
        'error_rate': float(is_error.mean()),
        'probability_stats': {
            'correct_mean': float(correct_probs.mean()),
            'correct_std': float(correct_probs.std()),
            'error_mean': float(error_probs.mean()),
            'error_std': float(error_probs.std())
        },
        'feature_difference': {
            'mean_diff': float(feature_diff.mean()),
            'max_diff': float(feature_diff.max()),
            'top_10_diff_indices': top_diff_indices.tolist(),
            'top_10_diff_values': feature_diff[top_diff_indices].tolist()
        }
    }
    
    # Save analysis
    output_path = os.path.join(output_dir, f'{model_type}_{dataset_name}_analysis.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    
    print(f"  Saved analysis to {output_path}")
    print(f"  Correct prob mean: {correct_probs.mean():.4f} ± {correct_probs.std():.4f}")
    print(f"  Error prob mean: {error_probs.mean():.4f} ± {error_probs.std():.4f}")
    print(f"  Feature difference mean: {feature_diff.mean():.4f}, max: {feature_diff.max():.4f}")


def main():
    parser = argparse.ArgumentParser(description="Extract features and visualize with t-SNE")
    parser.add_argument("--model_type", type=str, choices=['bert', 'roberta', 'deberta'], required=True)
    parser.add_argument("--model_dir", type=str, required=True, help="Directory containing saved model")
    parser.add_argument("--data_path", type=str, required=True, help="Path to test dataset CSV")
    parser.add_argument("--dataset_name", type=str, default="test", help="Name for labeling")
    parser.add_argument("--output_dir", type=str, default="results_rebuttal/feature_analysis", help="Output directory")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (smaller for memory)")
    parser.add_argument("--max_length", type=int, default=128, help="Max sequence length")
    parser.add_argument("--layer_idx", type=int, default=-1, help="Layer index to extract (-1 for last layer)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max_samples", type=int, default=None, help="Maximum samples to process (for testing)")
    
    args = parser.parse_args()
    
    print(f"Extracting features from {args.model_type.upper()}")
    print(f"Model directory: {args.model_dir}")
    print(f"Data path: {args.data_path}")
    print(f"Output directory: {args.output_dir}")
    print(f"Layer index: {args.layer_idx}")
    
    # Load model and tokenizer
    print("\nLoading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(args.model_type, args.model_dir, args.device)
    
    # Load data
    print("\nLoading data...")
    if 'implicit' in args.data_path.lower():
        df = load_implicit_data(args.data_path)
    else:
        import pandas as pd
        df = pd.read_csv(args.data_path)
        if 'post' in df.columns:
            df = df.rename(columns={'post': 'processed_text'})
        if df['label'].dtype == object:
            label_mapping = {'suicide': 1, 'non-suicide': 0}
            df['label'] = df['label'].map(label_mapping)
    
    if args.max_samples:
        df = df.sample(n=min(args.max_samples, len(df)), random_state=42)
        print(f"Sampled {len(df)} samples for analysis")
    
    # Create data loader
    if args.model_type == 'bert':
        data_loader = create_bert_data_loader(df, tokenizer, args.max_length, args.batch_size, shuffle=False)
    elif args.model_type == 'roberta':
        data_loader = create_roberta_data_loader(df, tokenizer, args.max_length, args.batch_size, shuffle=False)
    else:  # deberta
        data_loader = create_deberta_data_loader(df, tokenizer, args.max_length, args.batch_size, shuffle=False)
    
    # Extract features
    print("\nExtracting features...")
    features_dict = extract_features(model, data_loader, args.device, args.model_type, df, args.layer_idx)
    
    # Save raw features
    os.makedirs(args.output_dir, exist_ok=True)
    features_path = os.path.join(args.output_dir, f'{args.model_type}_{args.dataset_name}_features.npz')
    save_dict = {
        'hidden_states': features_dict['hidden_states'],
        'attention_weights': features_dict['attention_weights'],
        'predictions': np.array(features_dict['predictions']),
        'true_labels': np.array(features_dict['true_labels']),
        'probabilities': np.array(features_dict['probabilities'])
    }
    if 'attention_masks' in features_dict:
        save_dict['attention_masks'] = features_dict['attention_masks']
    np.savez_compressed(features_path, **save_dict)
    print(f"Saved raw features to {features_path}")
    
    # Visualize with t-SNE
    print("\nVisualizing with t-SNE...")
    tsne_coords = visualize_with_tsne(features_dict, args.output_dir, args.model_type, args.dataset_name)
    
    # Visualize high-confidence error vs correct comparison
    print("\nVisualizing high-confidence error vs correct comparison...")
    visualize_high_confidence_comparison(features_dict, args.output_dir, args.model_type, args.dataset_name)
    
    # Analyze differences
    print("\nAnalyzing feature differences...")
    analyze_feature_differences(features_dict, args.output_dir, args.model_type, args.dataset_name)
    
    print(f"\n✅ Feature extraction and visualization complete!")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

