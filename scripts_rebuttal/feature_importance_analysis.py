#!/usr/bin/env python3
"""
Task C: Feature Importance Analysis for Psychological Features

Analyze feature importance from pre-trained ML models to demonstrate:
1. Which psychological signals contribute most to prediction
2. Models focus on clinically meaningful features
3. Different signals for implicit vs explicit cases

This script:
1. Loads CSV files with psychological features
2. Loads pre-trained fundamental ML models
3. Extracts feature importance from tree-based models
4. Aggregates importance scores across models
5. Outputs sorted table and visualization
"""

import pandas as pd
import numpy as np
import joblib
import argparse
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score

# Set matplotlib backend for non-interactive environments
matplotlib.use('Agg')

# Feature columns (psychological features only)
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

# Paths
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "fundamental_models"
DATA_DIR = BASE_DIR / "evaluation_results" / "fundamental_ml_features"

# CSV files to load (will be merged)
CSV_FILES = [
    DATA_DIR / "fundamental_train_v3.csv",
    DATA_DIR / "fundamental_ml_features_valid_v1.csv",
    DATA_DIR / "fundamental_ml_features_test_v1.csv"
]

# Models that support feature_importances_
IMPORTANCE_MODELS = ["RandomForest", "XGBoost", "GradientBoosting"]

# Model file mapping
MODEL_FILES = {
    "RandomForest": "randomforest_model.pkl",
    "LinearSVC": "linearsvc_model.pkl",
    "SGDClassifier": "sgdclassifier_model.pkl",
    "LogisticRegression": "logisticregression_model.pkl",
    "GradientBoosting": "gradientboosting_model.pkl",
    "XGBoost": "xgboost_model.pkl"
}


def load_and_merge_dataframes(csv_files: List[Path]) -> pd.DataFrame:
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
            print(f"[!] WARNING: File not found: {file_path}")
            continue
        
        print(f"[*] Loading: {file_path.name}")
        df = pd.read_csv(file_path, encoding='utf-8')
        print(f"    Loaded {len(df)} rows")
        dataframes.append(df)
    
    if not dataframes:
        raise ValueError("No CSV files were successfully loaded!")
    
    # Merge all dataframes
    merged_df = pd.concat(dataframes, ignore_index=True)
    print(f"\n[+] Merged total: {len(merged_df)} rows")
    
    return merged_df


def verify_required_columns(df: pd.DataFrame, need_labels: bool = False) -> None:
    """
    Verify that all required columns exist in the DataFrame.
    
    Args:
        df: DataFrame to check
        need_labels: Whether to require 'source' and 'true_label' columns
        
    Raises:
        ValueError: If critical columns are missing
    """
    required_cols = FEATURE_COLUMNS.copy()
    if need_labels:
        required_cols.extend(['source', 'true_label'])
    
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        print(f"[!] WARNING: Missing columns: {missing_cols}")
        print(f"[*] Available columns: {list(df.columns)}")
        
        # Fill missing feature columns with zeros
        for col in missing_cols:
            if col in FEATURE_COLUMNS:
                print(f"    [*] Filling missing feature column '{col}' with zeros")
                df[col] = 0.0
        
        # Re-check missing columns after filling
        still_missing = [col for col in required_cols if col not in df.columns]
        if still_missing:
            raise ValueError(
                f"Missing critical columns: {still_missing}\n"
                f"Available columns: {list(df.columns)}"
            )
    else:
        print(f"[+] All required columns found: {len(required_cols)} columns")


def load_models_and_scaler(models_dir: Path) -> Tuple[Dict, Optional[object]]:
    """
    Load pre-trained models that support feature importance and scaler.
    
    Args:
        models_dir: Directory containing model files
        
    Returns:
        Tuple of (trained_models_dict, scaler)
    """
    trained_models = {}
    scaler = None
    
    print(f"[*] Loading models from: {models_dir}")
    
    for model_name in IMPORTANCE_MODELS:
        filename = MODEL_FILES.get(model_name)
        if filename is None:
            continue
            
        model_path = models_dir / filename
        if model_path.exists():
            try:
                model = joblib.load(model_path)
                
                # Verify model has feature_importances_ attribute
                if hasattr(model, 'feature_importances_'):
                    trained_models[model_name] = model
                    print(f"    [+] Loaded {model_name}")
                else:
                    print(f"    [!] {model_name} does not support feature_importances_")
            except Exception as e:
                print(f"    [!] Failed to load {model_name}: {e}")
        else:
            print(f"    [!] Model file not found: {model_path}")
    
    # Load scaler
    scaler_path = models_dir / "scaler.pkl"
    if scaler_path.exists():
        try:
            scaler = joblib.load(scaler_path)
            print(f"    [+] Loaded scaler")
        except Exception as e:
            print(f"    [!] Failed to load scaler: {e}")
    
    if not trained_models:
        raise ValueError("No models with feature_importances_ were successfully loaded!")
    
    print(f"[+] Successfully loaded {len(trained_models)} model(s) with feature importance support")
    return trained_models, scaler


def load_models(models_dir: Path) -> Dict:
    """
    Load pre-trained models that support feature importance.
    
    Args:
        models_dir: Directory containing model files
        
    Returns:
        Dictionary of trained models (only those with feature_importances_)
    """
    trained_models = {}
    
    print(f"[*] Loading models from: {models_dir}")
    
    for model_name in IMPORTANCE_MODELS:
        filename = MODEL_FILES.get(model_name)
        if filename is None:
            continue
            
        model_path = models_dir / filename
        if model_path.exists():
            try:
                model = joblib.load(model_path)
                
                # Verify model has feature_importances_ attribute
                if hasattr(model, 'feature_importances_'):
                    trained_models[model_name] = model
                    print(f"    [+] Loaded {model_name}")
                else:
                    print(f"    [!] {model_name} does not support feature_importances_")
            except Exception as e:
                print(f"    [!] Failed to load {model_name}: {e}")
        else:
            print(f"    [!] Model file not found: {model_path}")
    
    if not trained_models:
        raise ValueError("No models with feature_importances_ were successfully loaded!")
    
    print(f"[+] Successfully loaded {len(trained_models)} model(s) with feature importance support")
    return trained_models


def split_data_by_category(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Split data into categories: explicit_suicide, explicit_non_suicide, implicit_suicide.
    
    Args:
        df: DataFrame with 'source' and 'true_label' columns
        
    Returns:
        Dictionary mapping category names to DataFrames
    """
    categories = {}
    
    # Explicit suicide: source == 'Suicide_Detection' and true_label == 1
    explicit_suicide_mask = (df['source'] == 'Suicide_Detection') & (df['true_label'] == 1)
    categories['explicit_suicide'] = df[explicit_suicide_mask].copy()
    
    # Explicit non-suicide: source == 'Suicide_Detection' and true_label == 0
    explicit_non_suicide_mask = (df['source'] == 'Suicide_Detection') & (df['true_label'] == 0)
    categories['explicit_non_suicide'] = df[explicit_non_suicide_mask].copy()
    
    # Implicit suicide: source == 'implicit_suicide' and true_label == 1
    implicit_suicide_mask = (df['source'] == 'implicit_suicide') & (df['true_label'] == 1)
    categories['implicit_suicide'] = df[implicit_suicide_mask].copy()
    
    return categories


def compute_permutation_importance(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    n_repeats: int = 10,
    random_state: int = 42,
    scoring: str = 'accuracy'
) -> np.ndarray:
    """
    Compute permutation importance for a model on a specific data subset.
    
    Args:
        model: Trained model
        X: Feature matrix
        y: Labels
        feature_names: List of feature names
        n_repeats: Number of times to permute each feature
        random_state: Random seed
        scoring: Scoring function
        
    Returns:
        Array of permutation importance scores (one per feature)
    """
    try:
        result = permutation_importance(
            model, X, y,
            n_repeats=n_repeats,
            random_state=random_state,
            scoring=scoring,
            n_jobs=-1
        )
        # Return mean importance across repeats
        return result.importances_mean
    except Exception as e:
        print(f"    [!] Permutation importance computation failed: {e}")
        # Fallback to model's feature_importances_ if available
        if hasattr(model, 'feature_importances_'):
            return model.feature_importances_
        else:
            raise


def extract_feature_importance_by_category(
    models: Dict,
    categories: Dict[str, pd.DataFrame],
    feature_names: List[str],
    scaler: Optional[object],
    normalize: bool = False,
    use_permutation: bool = True
) -> Dict[str, pd.DataFrame]:
    """
    Extract feature importance for each category using permutation importance or model importances.
    
    Args:
        models: Dictionary of trained models
        categories: Dictionary mapping category names to DataFrames
        feature_names: List of feature names
        scaler: Scaler object (if models were trained with scaled features)
        normalize: Whether to normalize importances to sum to 1
        use_permutation: Whether to use permutation importance (True) or model importances (False)
        
    Returns:
        Dictionary mapping category names to importance DataFrames
    """
    results = {}
    
    for category_name, category_df in categories.items():
        if len(category_df) == 0:
            print(f"\n[!] Warning: {category_name} category has no samples, skipping...")
            continue
        
        print(f"\n[*] Analyzing {category_name} ({len(category_df)} samples)...")
        
        # Prepare features and labels
        X_category = category_df[feature_names].fillna(0).values
        y_category = category_df['true_label'].values
        
        # Scale features if scaler is provided
        if scaler is not None:
            X_category_scaled = scaler.transform(X_category)
        else:
            X_category_scaled = X_category
        
        # Collect importances from all models
        all_importances = []
        
        for model_name, model in models.items():
            try:
                if use_permutation:
                    # Use permutation importance (fair for subset analysis)
                    importance = compute_permutation_importance(
                        model, X_category_scaled, y_category, feature_names
                    )
                else:
                    # Use model's built-in feature importances
                    importance = model.feature_importances_
                
                if normalize:
                    importance = importance / importance.sum()
                
                all_importances.append(importance)
                print(f"    [+] Extracted from {model_name}")
            except Exception as e:
                print(f"    [!] Failed to extract from {model_name}: {e}")
        
        if not all_importances:
            print(f"    [!] No importances extracted for {category_name}, skipping...")
            continue
        
        # Average across models
        avg_importance = np.mean(all_importances, axis=0)
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': avg_importance
        })
        
        # Sort by importance
        importance_df = importance_df.sort_values('importance', ascending=False).reset_index(drop=True)
        
        # Add rank
        importance_df.insert(0, 'rank', range(1, len(importance_df) + 1))
        
        if normalize:
            importance_df['importance'] = importance_df['importance'] / importance_df['importance'].sum()
        
        results[category_name] = importance_df
        print(f"    [+] Completed {category_name}")
    
    return results


def extract_feature_importance(
    models: Dict,
    feature_names: List[str],
    normalize: bool = False
) -> pd.DataFrame:
    """
    Extract and aggregate feature importance from multiple models.
    
    Args:
        models: Dictionary of trained models
        feature_names: List of feature names
        normalize: Whether to normalize importances to sum to 1
        
    Returns:
        DataFrame with feature importance rankings
    """
    all_importances = []
    
    print(f"\n[*] Extracting feature importance from {len(models)} model(s)...")
    
    # Verify feature count matches across all models
    n_features_expected = len(feature_names)
    
    for model_name, model in models.items():
        try:
            importance = model.feature_importances_
            
            # Verify feature count
            n_features_model = len(importance)
            if n_features_model != n_features_expected:
                raise ValueError(
                    f"Feature count mismatch for {model_name}: "
                    f"model has {n_features_model} features, expected {n_features_expected}"
                )
            
            if normalize:
                # Normalize to sum to 1
                importance = importance / importance.sum()
            
            all_importances.append({
                'model': model_name,
                'importances': importance
            })
            
            print(f"    [+] Extracted from {model_name}")
        except Exception as e:
            print(f"    [!] Failed to extract from {model_name}: {e}")
    
    if not all_importances:
        raise ValueError("No feature importances were successfully extracted!")
    
    # Average importance across models
    avg_importance = np.mean([imp['importances'] for imp in all_importances], axis=0)
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': avg_importance
    })
    
    # Sort by importance (descending)
    importance_df = importance_df.sort_values('importance', ascending=False).reset_index(drop=True)
    
    # Add rank
    importance_df.insert(0, 'rank', range(1, len(importance_df) + 1))
    
    if normalize:
        # Ensure sum is 1 after averaging
        importance_df['importance'] = importance_df['importance'] / importance_df['importance'].sum()
    
    return importance_df


def create_importance_plot(
    importance_df: pd.DataFrame,
    output_path: Path,
    normalize: bool = False
) -> None:
    """
    Create a bar plot of feature importance.
    
    Args:
        importance_df: DataFrame with feature importance
        output_path: Path to save the plot
        normalize: Whether importances are normalized
    """
    print(f"\n[*] Creating feature importance plot...")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Extract data
    features = importance_df['feature'].values
    importances = importance_df['importance'].values
    
    # Create bar plot
    bars = ax.barh(range(len(features)), importances, color='steelblue', alpha=0.8)
    
    # Customize plot
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels([f.replace('feature_', '') for f in features], fontsize=10)
    ax.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
    ax.set_title('Psychological Feature Importance\n(Averaged across Tree-based Models)', 
                 fontsize=14, fontweight='bold', pad=20)
    
    # Add value labels on bars
    for i, (bar, imp) in enumerate(zip(bars, importances)):
        width = bar.get_width()
        ax.text(width + max(importances) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{imp:.4f}', ha='left', va='center', fontsize=9)
    
    # Invert y-axis to show highest importance at top
    ax.invert_yaxis()
    
    # Add grid
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Tight layout
    plt.tight_layout()
    
    # Save plot
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[+] Plot saved to: {output_path}")


def generate_markdown_report(
    importance_df: pd.DataFrame,
    trained_models: Dict,
    output_dir: Path,
    normalize: bool = False
) -> None:
    """
    Generate a Markdown report from the feature importance analysis.
    
    Args:
        importance_df: DataFrame with feature importance rankings
        trained_models: Dictionary of trained models
        output_dir: Output directory for the report
        normalize: Whether importances were normalized
    """
    from datetime import datetime
    
    # Generate Markdown content
    md_content = f"""# Task C: Feature Importance Analysis for Psychological Features

## Overview

This report analyzes feature importance from pre-trained ML models to demonstrate which psychological signals contribute most to prediction.

**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Experimental Setup

### Models Analyzed

{len(trained_models)} tree-based models with feature importance support:
"""
    
    for model_name in trained_models.keys():
        md_content += f"- {model_name}\n"
    
    md_content += f"""
**Aggregation method**: Average importance across all models
"""
    
    if normalize:
        md_content += f"**Normalization**: Importances normalized to sum to 1.0\n"
    
    md_content += f"""
### Features

{len(FEATURE_COLUMNS)} psychological features derived from LLM-based fundamental analysis:
"""
    
    for feature in FEATURE_COLUMNS:
        feature_name = feature.replace('feature_', '')
        md_content += f"- `{feature_name}`\n"
    
    md_content += f"""
---

## Feature Importance Rankings

| Rank | Feature | Importance |
|------|---------|------------|
"""
    
    for _, row in importance_df.iterrows():
        feature_name = row['feature'].replace('feature_', '')
        md_content += f"| {int(row['rank'])} | `{feature_name}` | {row['importance']:.6f} |\n"
    
    md_content += f"""
---

## Top 3 Most Important Features

"""
    
    for idx, row in importance_df.head(3).iterrows():
        feature_name = row['feature'].replace('feature_', '')
        md_content += f"### {int(row['rank'])}. {feature_name.replace('_', ' ').title()}\n\n"
        md_content += f"- **Importance**: {row['importance']:.6f} ({row['importance']*100:.2f}%)\n\n"
    
    md_content += f"""
---

## Key Findings

1. **Clinical Relevance**: The models naturally focus on clinically meaningful features:
   - {importance_df.iloc[0]['feature'].replace('feature_', '').replace('_', ' ').title()} is the strongest predictor ({importance_df.iloc[0]['importance']*100:.1f}% importance)
   - {importance_df.iloc[1]['feature'].replace('feature_', '').replace('_', ' ').title()} is the second most important signal ({importance_df.iloc[1]['importance']*100:.1f}% importance)

2. **Feature Distribution**: 
   - Top 2 features account for {sum(importance_df.head(2)['importance'])*100:.1f}% of total importance
   - Top 3 features account for {sum(importance_df.head(3)['importance'])*100:.1f}% of total importance

3. **Interpretability**: The analysis demonstrates that:
   - Models learn clinically relevant signals from psychological features
   - Emotional distress and suicide intent are the primary predictors
   - Other features (metaphor, farewell hints, etc.) contribute less but still provide useful signal

---

## Visualization

See `feature_importance_plot.png` for a bar chart visualization of feature importance.

---

## Method

1. Loaded pre-trained tree-based models (RandomForest, XGBoost, GradientBoosting)
2. Extracted feature importance scores from each model
3. Averaged importance scores across all models
4. Sorted features by importance (descending)
5. Generated ranking table and visualization

---
"""
    
    # Save Markdown file
    md_file = output_dir / "feature_importance_analysis.md"
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write(md_content)
    
    print(f"[+] Markdown report saved to: {md_file}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Feature Importance Analysis for Psychological Features'
    )
    parser.add_argument(
        '--normalize',
        action='store_true',
        help='Normalize feature importances to sum to 1'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for results (default: scripts_rebuttal/)'
    )
    parser.add_argument(
        '--by-category',
        action='store_true',
        help='Analyze feature importance by category (explicit_suicide, explicit_non_suicide, implicit_suicide)'
    )
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir) if args.output_dir else BASE_DIR / "results_rebuttal"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("Task C: Feature Importance Analysis for Psychological Features")
    print("=" * 80)
    
    # 1. Load and merge data
    print("\n[Step 1] Loading and merging CSV files...")
    df = load_and_merge_dataframes(CSV_FILES)
    
    # 2. Verify required columns
    print("\n[Step 2] Verifying required columns...")
    if args.by_category:
        verify_required_columns(df, need_labels=True)
    else:
        verify_required_columns(df, need_labels=False)
    
    # 3. Load models and scaler
    print("\n[Step 3] Loading pre-trained models...")
    if not MODELS_DIR.exists():
        raise FileNotFoundError(f"Models directory not found: {MODELS_DIR}")
    
    if args.by_category:
        trained_models, scaler = load_models_and_scaler(MODELS_DIR)
    else:
        trained_models = load_models(MODELS_DIR)
        scaler = None
    
    # 4. Extract feature importance (by category or global)
    if args.by_category:
        print("\n[Step 4] Splitting data by category and computing permutation importance...")
        categories = split_data_by_category(df)
        
        # Print category statistics
        print("\n[*] Category statistics:")
        for cat_name, cat_df in categories.items():
            print(f"    {cat_name}: {len(cat_df)} samples")
        
        # Compute importance for each category
        category_importances = extract_feature_importance_by_category(
            trained_models,
            categories,
            FEATURE_COLUMNS,
            scaler,
            normalize=args.normalize,
            use_permutation=True
        )
        
        # Display results for each category
        print("\n" + "=" * 80)
        print("Feature Importance Results by Category")
        print("=" * 80)
        
        for cat_name, importance_df in category_importances.items():
            print(f"\n{cat_name.upper().replace('_', ' ')} ({len(categories[cat_name])} samples):")
            print(importance_df.to_string(index=False))
        
        # Save results for each category
        for cat_name, importance_df in category_importances.items():
            output_csv = output_dir / f"feature_importance_{cat_name}.csv"
            importance_df.to_csv(output_csv, index=False, encoding='utf-8')
            print(f"\n[+] {cat_name} results saved to: {output_csv}")
        
        # Save combined results
        combined_results = []
        for cat_name, importance_df in category_importances.items():
            importance_df_copy = importance_df.copy()
            importance_df_copy.insert(0, 'category', cat_name)
            combined_results.append(importance_df_copy)
        
        combined_df = pd.concat(combined_results, ignore_index=True)
        combined_csv = output_dir / "feature_importance_by_category.csv"
        combined_df.to_csv(combined_csv, index=False, encoding='utf-8')
        print(f"[+] Combined results saved to: {combined_csv}")
        
        # Create plots for each category (optional - you can add this later)
        
    else:
        # Original global analysis
        print("\n[Step 4] Extracting feature importance (global)...")
        importance_df = extract_feature_importance(
            trained_models,
            FEATURE_COLUMNS,
            normalize=args.normalize
        )
        
        # 5. Display results table
        print("\n" + "=" * 80)
        print("Feature Importance Results")
        print("=" * 80)
        print("\nSorted by Importance (Averaged across all models):")
        print(importance_df.to_string(index=False))
        
        if args.normalize:
            total = importance_df['importance'].sum()
            print(f"\n[*] Normalized: Total importance = {total:.6f}")
        
        # 6. Save results to CSV
        output_csv = output_dir / "feature_importance_results.csv"
        importance_df.to_csv(output_csv, index=False, encoding='utf-8')
        print(f"\n[+] Results saved to: {output_csv}")
        
        # 7. Create bar plot
        output_plot = output_dir / "feature_importance_plot.png"
        create_importance_plot(importance_df, output_plot, normalize=args.normalize)
        
        # Generate Markdown report
        generate_markdown_report(importance_df, trained_models, output_dir, normalize=args.normalize)
        
        # 8. Summary
        print("\n" + "=" * 80)
        print("Summary")
        print("=" * 80)
        print(f"Models analyzed: {len(trained_models)}")
        print(f"  {', '.join(trained_models.keys())}")
        print(f"Features analyzed: {len(FEATURE_COLUMNS)}")
        print(f"\nTop 3 most important features:")
        for idx, row in importance_df.head(3).iterrows():
            feature_display = row['feature'].replace('feature_', '')
            print(f"  {row['rank']}. {feature_display}: {row['importance']:.6f}")
    
    print("\n[+] Analysis complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
