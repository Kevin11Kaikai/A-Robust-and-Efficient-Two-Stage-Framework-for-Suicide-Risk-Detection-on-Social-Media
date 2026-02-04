#!/usr/bin/env python3
"""
Task A: Psychological Feature Distribution Analysis

Compare distributions of psychological features between explicit vs implicit sources.

This script:
1. Loads and merges three CSV files (train, valid, test)
2. Splits data into explicit (Suicide_Detection) and implicit (implicit_suicide) groups
3. Computes mean values for each psychological feature in both groups
4. Calculates delta (implicit_mean - explicit_mean)
5. Outputs a clean comparison table and saves to CSV
"""

import pandas as pd
import os
from pathlib import Path

# Feature columns to analyze
FEATURE_COLUMNS = [
    'feature_suicide_intent',
    'feature_has_plan',
    'feature_is_metaphor',
    'feature_farewell_hint',
    'feature_emotional_distress_low',
    'feature_emotional_distress_medium',
    'feature_emotional_distress_high',
    'feature_emotional_distress_unknown',
    'feature_reasoning_length'
]

BINARY_FEATURE_COLUMNS = [
    'feature_suicide_intent',
    'feature_has_plan',
    'feature_is_metaphor',
    'feature_farewell_hint',
    'feature_emotional_distress_low',
    'feature_emotional_distress_medium',
    'feature_emotional_distress_high',
    'feature_emotional_distress_unknown',
]

# Paths to CSV files
BASE_DIR = Path(__file__).parent.parent  # Go up to project root
DATA_DIR = BASE_DIR / "evaluation_results" / "fundamental_ml_features"

CSV_FILES = [
    DATA_DIR / "fundamental_train_v3.csv",
    DATA_DIR / "fundamental_ml_features_valid_v1.csv",
    DATA_DIR / "fundamental_ml_features_test_v1.csv"
]


def load_and_merge_dataframes(csv_files):
    """
    Load and merge multiple CSV files into a single DataFrame.
    
    Args:
        csv_files: List of file paths to CSV files
        
    Returns:
        Merged DataFrame
    """
    dataframes = []
    
    for file_path in csv_files:
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        print(f"[*] Loading: {file_path.name}")
        df = pd.read_csv(file_path, encoding='utf-8')
        verify_required_columns(df, dataset_name=file_path.name)
        validate_feature_values(df, dataset_name=file_path.name)
        print(f"    Loaded {len(df)} rows")
        dataframes.append(df)
    
    # Merge all dataframes
    merged_df = pd.concat(dataframes, ignore_index=True)
    print(f"\n[+] Merged total: {len(merged_df)} rows")
    
    return merged_df


def verify_required_columns(df, dataset_name: str = "dataset"):
    """
    Verify that all required columns exist in the DataFrame.
    
    Args:
        df: DataFrame to check
        dataset_name: Name used in logs/errors
        
    Raises:
        ValueError: If required columns are missing
    """
    required_cols = ['source', 'true_label'] + FEATURE_COLUMNS
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        raise ValueError(
            f"Missing required columns in {dataset_name}: {missing_cols}\n"
            f"Available columns: {list(df.columns)}"
        )
    
    print(f"[+] All required columns found in {dataset_name}: {len(required_cols)} columns")


def validate_feature_values(df: pd.DataFrame, dataset_name: str) -> None:
    """
    Perform basic sanity checks on feature values to ensure they are meaningful.
    """
    issues = []
    for feature in FEATURE_COLUMNS:
        series = df[feature]
        if series.isna().all():
            issues.append(f"{feature}: all values are NaN")
            continue

        if feature in BINARY_FEATURE_COLUMNS:
            valid_set = {0, 1}
            unique_vals = set(series.dropna().unique())
            if not unique_vals.issubset(valid_set):
                issues.append(f"{feature}: non-binary values detected {sorted(unique_vals)}")
        elif feature == 'feature_reasoning_length':
            if (series < 0).any():
                issues.append(f"{feature}: negative values detected")

    if issues:
        raise ValueError(
            f"Value validation failed for {dataset_name}:\n" + "\n".join(f"- {msg}" for msg in issues)
        )

    print(f"[+] Feature values look valid in {dataset_name}")


def compute_feature_comparison(df):
    """
    Compute mean values for each feature by category: explicit_suicide, explicit_non_suicide, implicit_suicide.
    
    Args:
        df: DataFrame with source, true_label and feature columns
        
    Returns:
        DataFrame with columns: feature, explicit_suicide_mean, explicit_non_suicide_mean, implicit_mean
    """
    # Split into three categories for fair comparison
    explicit_suicide_df = df[(df['source'] == 'Suicide_Detection') & (df['true_label'] == 1)].copy()
    explicit_non_suicide_df = df[(df['source'] == 'Suicide_Detection') & (df['true_label'] == 0)].copy()
    implicit_suicide_df = df[(df['source'] == 'implicit_suicide') & (df['true_label'] == 1)].copy()
    
    print(f"\n[*] Data split by category:")
    print(f"    Explicit Suicide: {len(explicit_suicide_df)} samples")
    print(f"    Explicit Non-Suicide: {len(explicit_non_suicide_df)} samples")
    print(f"    Implicit Suicide: {len(implicit_suicide_df)} samples")
    
    if len(explicit_suicide_df) == 0:
        raise ValueError("No explicit suicide samples found (source == 'Suicide_Detection' and true_label == 1)")
    if len(explicit_non_suicide_df) == 0:
        raise ValueError("No explicit non-suicide samples found (source == 'Suicide_Detection' and true_label == 0)")
    if len(implicit_suicide_df) == 0:
        raise ValueError("No implicit suicide samples found (source == 'implicit_suicide' and true_label == 1)")
    
    # Compute means for each feature in each category
    results = []
    
    for feature in FEATURE_COLUMNS:
        explicit_suicide_mean = explicit_suicide_df[feature].mean()
        explicit_non_suicide_mean = explicit_non_suicide_df[feature].mean()
        implicit_mean = implicit_suicide_df[feature].mean()
        
        results.append({
            'feature': feature,
            'explicit_suicide_mean': explicit_suicide_mean,
            'explicit_non_suicide_mean': explicit_non_suicide_mean,
            'implicit_mean': implicit_mean
        })
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results)
    
    return comparison_df


def generate_markdown_report(
    comparison_df: pd.DataFrame,
    merged_df: pd.DataFrame,
    output_dir: Path
) -> None:
    """
    Generate a Markdown report from the analysis results.
    
    Args:
        comparison_df: DataFrame with comparison results
        merged_df: Merged DataFrame with all data
        output_dir: Output directory for the report
    """
    from datetime import datetime
    
    # Calculate summary statistics by category
    explicit_suicide_samples = len(merged_df[(merged_df['source'] == 'Suicide_Detection') & (merged_df['true_label'] == 1)])
    explicit_non_suicide_samples = len(merged_df[(merged_df['source'] == 'Suicide_Detection') & (merged_df['true_label'] == 0)])
    implicit_suicide_samples = len(merged_df[(merged_df['source'] == 'implicit_suicide') & (merged_df['true_label'] == 1)])
    
    # Generate Markdown content
    md_content = f"""# Task A: Psychological Feature Distribution Analysis

## Overview

This report compares the distribution of psychological features across three categories:
- **Explicit Suicide**: Explicit samples with suicide labels (source == 'Suicide_Detection', true_label == 1)
- **Explicit Non-Suicide**: Explicit samples with non-suicide labels (source == 'Suicide_Detection', true_label == 0)
- **Implicit Suicide**: Implicit samples with suicide labels (source == 'implicit_suicide', true_label == 1)

This three-way comparison provides a fair analysis, as each category represents a distinct group.

**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Dataset Summary

- **Total samples**: {len(merged_df):,}
  - **Explicit Suicide**: {explicit_suicide_samples:,} samples
  - **Explicit Non-Suicide**: {explicit_non_suicide_samples:,} samples
  - **Implicit Suicide**: {implicit_suicide_samples:,} samples

---

## Feature Distribution Comparison

| Feature | Explicit Suicide Mean | Explicit Non-Suicide Mean | Implicit Mean |
|---------|----------------------|---------------------------|---------------|
"""
    
    for _, row in comparison_df.iterrows():
        feature_name = row['feature'].replace('feature_', '')
        md_content += f"| {feature_name} | {row['explicit_suicide_mean']:.6f} | {row['explicit_non_suicide_mean']:.6f} | {row['implicit_mean']:.6f} |\n"
    
    md_content += f"""
---

## Key Findings

### Feature Patterns by Category

The three-way comparison reveals how features differ across explicit suicide, explicit non-suicide, and implicit suicide samples:

- **Explicit Suicide vs Explicit Non-Suicide**: Shows which features distinguish suicide from non-suicide within explicit data
- **Explicit Suicide vs Implicit Suicide**: Shows how explicit and implicit suicide signals differ
- **Explicit Non-Suicide vs Implicit Suicide**: Highlights the contrast between non-suicide and implicit suicide cases

### Notable Patterns

"""
    
    # Find features with largest differences
    comparison_df['explicit_suicide_vs_non'] = comparison_df['explicit_suicide_mean'] - comparison_df['explicit_non_suicide_mean']
    comparison_df['implicit_vs_explicit_suicide'] = comparison_df['implicit_mean'] - comparison_df['explicit_suicide_mean']
    
    # Top differences
    largest_suicide_vs_non = comparison_df.loc[comparison_df['explicit_suicide_vs_non'].idxmax()]
    largest_implicit_vs_explicit = comparison_df.loc[comparison_df['implicit_vs_explicit_suicide'].idxmax()]
    
    md_content += f"""
1. **Largest Explicit Suicide vs Non-Suicide Difference**: `{largest_suicide_vs_non['feature'].replace('feature_', '')}`
   - Explicit Suicide: {largest_suicide_vs_non['explicit_suicide_mean']:.6f}
   - Explicit Non-Suicide: {largest_suicide_vs_non['explicit_non_suicide_mean']:.6f}
   - Difference: {largest_suicide_vs_non['explicit_suicide_vs_non']:+.6f}

2. **Largest Implicit vs Explicit Suicide Difference**: `{largest_implicit_vs_explicit['feature'].replace('feature_', '')}`
   - Explicit Suicide: {largest_implicit_vs_explicit['explicit_suicide_mean']:.6f}
   - Implicit: {largest_implicit_vs_explicit['implicit_mean']:.6f}
   - Difference: {largest_implicit_vs_explicit['implicit_vs_explicit_suicide']:+.6f}

---

## Features Analyzed

This analysis examines {len(comparison_df)} psychological features derived from LLM-based fundamental analysis:

"""
    
    for feature in FEATURE_COLUMNS:
        feature_name = feature.replace('feature_', '')
        md_content += f"- `{feature_name}`\n"
    
    md_content += f"""
---

## Method

1. Loaded and merged training, validation, and test datasets
2. Split data into three categories:
   - Explicit Suicide (source == 'Suicide_Detection', true_label == 1)
   - Explicit Non-Suicide (source == 'Suicide_Detection', true_label == 0)
   - Implicit Suicide (source == 'implicit_suicide', true_label == 1)
3. Computed mean values for each feature in each category
4. Generated comparison table for fair analysis

---
"""
    
    # Save Markdown file
    md_file = output_dir / "psych_feature_distribution_comparison.md"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write(md_content)
    
    print(f"[+] Markdown report saved to: {md_file}")


def main():
    """Main execution function."""
    print("=" * 80)
    print("Task A: Psychological Feature Distribution Analysis")
    print("=" * 80)
    
    # 1. Load and merge CSV files
    print("\n[Step 1] Loading and merging CSV files...")
    merged_df = load_and_merge_dataframes(CSV_FILES)
    
    # 2. Verify required columns (post-merge)
    print("\n[Step 2] Verifying required columns (merged dataset)...")
    verify_required_columns(merged_df, dataset_name="merged dataset")
    validate_feature_values(merged_df, dataset_name="merged dataset")
    
    # 3. Check category distribution
    print("\n[Step 3] Category distribution:")
    explicit_suicide_count = len(merged_df[(merged_df['source'] == 'Suicide_Detection') & (merged_df['true_label'] == 1)])
    explicit_non_suicide_count = len(merged_df[(merged_df['source'] == 'Suicide_Detection') & (merged_df['true_label'] == 0)])
    implicit_suicide_count = len(merged_df[(merged_df['source'] == 'implicit_suicide') & (merged_df['true_label'] == 1)])
    print(f"    Explicit Suicide: {explicit_suicide_count} samples")
    print(f"    Explicit Non-Suicide: {explicit_non_suicide_count} samples")
    print(f"    Implicit Suicide: {implicit_suicide_count} samples")
    
    # 4. Compute feature comparison by category
    print("\n[Step 4] Computing feature means by category...")
    comparison_df = compute_feature_comparison(merged_df)
    
    # 5. Display results
    print("\n" + "=" * 80)
    print("Feature Distribution Comparison Results")
    print("=" * 80)
    print("\nComparison Table (Three Categories):")
    print(comparison_df.to_string(index=False))
    
    # 6. Save to CSV and Markdown
    output_dir = BASE_DIR / "results_rebuttal"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "psych_feature_distribution_comparison.csv"
    comparison_df.to_csv(output_file, index=False, encoding='utf-8')
    print(f"\n[+] Results saved to: {output_file}")
    
    # Generate Markdown report
    generate_markdown_report(comparison_df, merged_df, output_dir)
    
    # 7. Print summary statistics
    print("\n" + "=" * 80)
    print("Summary Statistics")
    print("=" * 80)
    print(f"\nTotal features analyzed: {len(comparison_df)}")
    print(f"\nCategory sample sizes:")
    print(f"  Explicit Suicide: {explicit_suicide_count:,} samples")
    print(f"  Explicit Non-Suicide: {explicit_non_suicide_count:,} samples")
    print(f"  Implicit Suicide: {implicit_suicide_count:,} samples")
    
    print("\n[+] Analysis complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
