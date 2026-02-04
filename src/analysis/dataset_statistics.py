"""
Dataset Statistics Analysis Module

This module provides functionality to compute comprehensive statistics for text datasets,
including readability metrics, token length analysis, and dataset composition analysis.

Author: Suicide Risk Detection Project
"""

import pandas as pd
import textstat
import numpy as np
from typing import Dict, Any, Optional
import logging
from pathlib import Path
from transformers import AutoTokenizer

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_dataset_stats(
    filepath: str, 
    text_column: str = "post", 
    sep: str = ",",
    tokenizer_name: str = "bert-base-uncased"
) -> Dict[str, Any]:
    """
    Compute comprehensive dataset statistics for text datasets.
    
    Args:
        filepath: Path to the dataset file (CSV or JSON)
        text_column: Name of the column containing text data
        sep: CSV separator character
        tokenizer_name: Name of the tokenizer to use for accurate token counting
        
    Returns:
        Dictionary containing dataset statistics including:
        - Basic metrics (total_size, avg_token_length, avg_word_length, etc.)
        - Readability metrics (FRE scores)
        - Label distribution (if available)
        - Source distribution (if available)
        
    Raises:
        FileNotFoundError: If the specified file doesn't exist
        ValueError: If file format is unsupported or column not found
        
    Example:
        >>> stats = compute_dataset_stats("data/suicide_dataset.csv", text_column="post")
        >>> print(f"Dataset size: {stats['total_size']}")
        >>> print(f"Average token length: {stats['token_length_stats']['avg_token_length']:.2f}")
        >>> print(f"Average word length: {stats['token_length_stats']['avg_word_length']:.2f}")
        >>> print(f"Average FRE score: {stats['readability_stats']['avg_fre']:.2f}")
    """
    try:
        # Validate file exists
        if not Path(filepath).exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        # Initialize tokenizer for accurate token counting
        logger.info(f"Loading tokenizer: {tokenizer_name}")
        try:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        except Exception as e:
            logger.warning(f"Failed to load tokenizer {tokenizer_name}: {str(e)}. Using word-based counting.")
            tokenizer = None
        
        # Load dataset
        logger.info(f"Loading dataset from {filepath}")
        if filepath.endswith(".csv"):
            df = pd.read_csv(filepath, sep=sep)
        elif filepath.endswith(".json"):
            df = pd.read_json(filepath, lines=True)
        else:
            raise ValueError("Unsupported file format. Use CSV or JSON.")
        
        # Validate text column exists
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found in dataset. Available columns: {list(df.columns)}")
        
        # Extract and clean text data
        texts = df[text_column].dropna().astype(str).tolist()
        total_size = len(df)  # Original dataset size
        
        if total_size == 0:
            logger.warning("No text data found in the dataset")
            return {"total_size": 0, "error": "No text data found"}
        
        logger.info(f"Processing {total_size} text samples")
        
        # Filter out empty texts for analysis
        non_empty_texts = [t for t in texts if len(t.strip()) > 0]
        # Get original dataframe indices for non-empty texts
        original_indices = df[text_column].dropna().index.tolist()
        non_empty_indices = [original_indices[i] for i, t in enumerate(texts) if len(t.strip()) > 0]
        
        if len(non_empty_texts) == 0:
            logger.warning("No non-empty text data found in the dataset")
            return {"total_size": total_size, "non_empty_size": 0, "error": "No non-empty text data found"}
        
        # Token length analysis (only on non-empty texts)
        logger.info("Computing token and word length statistics...")
        
        # Word-based counting (simple whitespace split)
        word_lengths = [len(t.split()) for t in non_empty_texts]
        
        # Actual token counting using tokenizer (if available)
        token_lengths = []
        if tokenizer is not None:
            for text in non_empty_texts:
                try:
                    tokens = tokenizer.encode(text, add_special_tokens=False)
                    token_lengths.append(len(tokens))
                except Exception as e:
                    logger.warning(f"Failed to tokenize text: {str(e)}")
                    # Fallback to word count
                    token_lengths.append(len(text.split()))
        else:
            # Fallback to word count if no tokenizer
            token_lengths = word_lengths.copy()
        
        # Readability analysis
        logger.info("Computing readability scores...")
        fre_scores = []
        for i, text in enumerate(non_empty_texts):
            try:
                fre_score = textstat.flesch_reading_ease(text)
                fre_scores.append(fre_score)
            except Exception as e:
                logger.warning(f"Failed to compute FRE for text {i}: {str(e)}")
                continue
        
        # Label distribution analysis (if label column exists) - only for non-empty texts
        label_distribution = {}
        if 'label' in df.columns and non_empty_indices:
            filtered_labels = df.iloc[non_empty_indices]['label']
            label_distribution = filtered_labels.value_counts().to_dict()
        
        # Source distribution analysis (if source column exists) - only for non-empty texts
        source_distribution = {}
        if 'source' in df.columns and non_empty_indices:
            filtered_sources = df.iloc[non_empty_indices]['source']
            source_distribution = filtered_sources.value_counts().to_dict()
        
        # Compile statistics
        stats = {
            "dataset_info": {
                "filepath": filepath,
                "text_column": text_column,
                "total_size": total_size,
                "non_empty_size": len(non_empty_texts)
            },
            "token_length_stats": {
                # Actual token counts (using tokenizer)
                "avg_token_length": float(np.mean(token_lengths)),
                "std_token_length": float(np.std(token_lengths)),
                "min_token_length": int(np.min(token_lengths)),
                "max_token_length": int(np.max(token_lengths)),
                "median_token_length": float(np.median(token_lengths)),
                # Word counts (whitespace-separated)
                "avg_word_length": float(np.mean(word_lengths)),
                "std_word_length": float(np.std(word_lengths)),
                "min_word_length": int(np.min(word_lengths)),
                "max_word_length": int(np.max(word_lengths)),
                "median_word_length": float(np.median(word_lengths)),
                # Tokenization info
                "tokenizer_used": tokenizer_name if tokenizer is not None else "word-based",
                "token_word_ratio": float(np.mean(token_lengths) / np.mean(word_lengths)) if len(word_lengths) > 0 else 0.0
            },
            "readability_stats": {
                "avg_fre": float(np.mean(fre_scores)) if fre_scores else 0.0,
                "std_fre": float(np.std(fre_scores)) if fre_scores else 0.0,
                "min_fre": float(np.min(fre_scores)) if fre_scores else 0.0,
                "max_fre": float(np.max(fre_scores)) if fre_scores else 0.0,
                "median_fre": float(np.median(fre_scores)) if fre_scores else 0.0,
                "samples_with_fre": len(fre_scores)
            },
            "label_distribution": label_distribution,
            "source_distribution": source_distribution
        }
        
        logger.info("Dataset statistics computation completed successfully")
        return stats
        
    except Exception as e:
        logger.error(f"Error computing dataset statistics: {str(e)}")
        raise


def analyze_suicide_dataset(
    filepath: str = "Suicide_dataset/implicit_suicide_full.csv",
    tokenizer_name: str = "bert-base-uncased"
) -> Dict[str, Any]:
    """
    Analyze the implicit suicide dataset with suicide-specific metrics.
    
    Args:
        filepath: Path to the implicit suicide dataset
        tokenizer_name: Name of the tokenizer to use for accurate token counting
        
    Returns:
        Dictionary containing suicide-specific analysis
        
    Example:
        >>> analysis = analyze_suicide_dataset()
        >>> print(f"Suicide risk posts: {analysis['label_distribution'].get('suicide', 0)}")
    """
    logger.info(f"Analyzing suicide dataset: {filepath}")
    
    # Compute basic statistics with proper tokenization
    stats = compute_dataset_stats(filepath, text_column="post", tokenizer_name=tokenizer_name)
    
    # Add suicide-specific analysis
    if 'label_distribution' in stats:
        suicide_count = stats['label_distribution'].get('suicide', 0)
        non_suicide_count = stats['label_distribution'].get('non_suicide', 0)
        total_labeled = suicide_count + non_suicide_count
        
        if total_labeled > 0:
            stats['suicide_analysis'] = {
                "suicide_posts": suicide_count,
                "non_suicide_posts": non_suicide_count,
                "suicide_ratio": suicide_count / total_labeled,
                "class_balance": "balanced" if 0.4 <= suicide_count / total_labeled <= 0.6 else "imbalanced"
            }
    
    return stats


def print_stats_summary(stats: Dict[str, Any]) -> None:
    """
    Print a formatted summary of dataset statistics.
    
    Args:
        stats: Statistics dictionary from compute_dataset_stats()
        
    Example:
        >>> stats = compute_dataset_stats("data.csv")
        >>> print_stats_summary(stats)
    """
    print("=" * 60)
    print("DATASET STATISTICS SUMMARY")
    print("=" * 60)
    
    # Dataset info
    info = stats.get('dataset_info', {})
    print(f"Dataset: {info.get('filepath', 'Unknown')}")
    print(f"Total samples: {info.get('total_size', 0):,}")
    print(f"Text column: {info.get('text_column', 'Unknown')}")
    print()
    
    # Token length stats
    token_stats = stats.get('token_length_stats', {})
    print("LENGTH STATISTICS:")
    
    # Token statistics (using tokenizer)
    tokenizer_used = token_stats.get('tokenizer_used', 'word-based')
    print(f"  TOKENS ({tokenizer_used}):")
    print(f"    Average: {token_stats.get('avg_token_length', 0):.2f} tokens")
    print(f"    Standard deviation: {token_stats.get('std_token_length', 0):.2f}")
    print(f"    Range: {token_stats.get('min_token_length', 0)} - {token_stats.get('max_token_length', 0)} tokens")
    print(f"    Median: {token_stats.get('median_token_length', 0):.2f} tokens")
    
    # Word statistics (whitespace-separated)
    print(f"  WORDS (whitespace-separated):")
    print(f"    Average: {token_stats.get('avg_word_length', 0):.2f} words")
    print(f"    Standard deviation: {token_stats.get('std_word_length', 0):.2f}")
    print(f"    Range: {token_stats.get('min_word_length', 0)} - {token_stats.get('max_word_length', 0)} words")
    print(f"    Median: {token_stats.get('median_word_length', 0):.2f} words")
    
    # Token-to-word ratio
    ratio = token_stats.get('token_word_ratio', 0)
    print(f"  TOKEN/WORD RATIO: {ratio:.3f} (tokens per word)")
    print()
    
    # Readability stats
    readability_stats = stats.get('readability_stats', {})
    print("READABILITY STATISTICS (Flesch Reading Ease):")
    print(f"  Average: {readability_stats.get('avg_fre', 0):.2f}")
    print(f"  Standard deviation: {readability_stats.get('std_fre', 0):.2f}")
    print(f"  Range: {readability_stats.get('min_fre', 0):.2f} - {readability_stats.get('max_fre', 0):.2f}")
    print(f"  Median: {readability_stats.get('median_fre', 0):.2f}")
    print(f"  Samples analyzed: {readability_stats.get('samples_with_fre', 0):,}")
    print()
    
    # Label distribution
    label_dist = stats.get('label_distribution', {})
    if label_dist:
        print("LABEL DISTRIBUTION:")
        for label, count in sorted(label_dist.items()):
            percentage = (count / info.get('total_size', 1)) * 100
            print(f"  {label}: {count:,} ({percentage:.1f}%)")
        print()
    
    # Source distribution
    source_dist = stats.get('source_distribution', {})
    if source_dist:
        print("SOURCE DISTRIBUTION:")
        for source, count in sorted(source_dist.items()):
            percentage = (count / info.get('total_size', 1)) * 100
            print(f"  {source}: {count:,} ({percentage:.1f}%)")
        print()
    
    # Suicide-specific analysis
    suicide_analysis = stats.get('suicide_analysis', {})
    if suicide_analysis:
        print("SUICIDE RISK ANALYSIS:")
        print(f"  Suicide risk posts: {suicide_analysis.get('suicide_posts', 0):,}")
        print(f"  Non-suicide posts: {suicide_analysis.get('non_suicide_posts', 0):,}")
        print(f"  Suicide ratio: {suicide_analysis.get('suicide_ratio', 0):.3f}")
        print(f"  Class balance: {suicide_analysis.get('class_balance', 'Unknown')}")
        print()
    
    print("=" * 60)


if __name__ == "__main__":
    # Example usage for the implicit suicide dataset
    try:
        # Activate conda environment reminder
        print("Note: Make sure to activate conda environment: conda activate suicide-risk-2")
        print()
        
        # Analyze the implicit suicide dataset
        stats = analyze_suicide_dataset()
        print_stats_summary(stats)
        
        # Save results to evaluation_results directory
        import json
        from datetime import datetime
        
        timestamp = datetime.now().strftime("%Y%m%d-%H%M")
        output_dir = Path("evaluation_results")
        output_dir.mkdir(exist_ok=True)
        
        output_file = output_dir / f"implicit_suicide_stats_{timestamp}.json"
        with open(output_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"Results saved to: {output_file}")
        
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}")
        raise
