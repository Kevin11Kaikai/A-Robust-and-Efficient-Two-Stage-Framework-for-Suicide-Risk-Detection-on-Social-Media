"""
Visualization script for Experiment B: High-Confidence Error Analysis

Generates:
1. Confidence distribution plots (histogram/density) for all models
2. HCE curves (HCE@τ vs τ) for all models
3. Bar charts showing total samples and error samples by probability interval
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def load_results(results_dir: str) -> Dict:
    """Load all results from JSON files."""
    metrics_dir = os.path.join(results_dir, "metrics")
    results = {}
    
    for filename in os.listdir(metrics_dir):
        if filename.endswith("_metrics.json"):
            key = filename.replace("_metrics.json", "")
            filepath = os.path.join(metrics_dir, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                results[key] = json.load(f)
    
    return results


def plot_confidence_distribution(results_dir: str, output_dir: str):
    """
    Plot confidence distribution for all models on both datasets.
    """
    detailed_dir = os.path.join(results_dir, "detailed_results")
    
    # Load all detailed results
    all_dfs = []
    for filename in os.listdir(detailed_dir):
        if filename.endswith("_samples.csv") and filename != "all_samples.csv":
            filepath = os.path.join(detailed_dir, filename)
            df = pd.read_csv(filepath)
            all_dfs.append(df)
    
    if not all_dfs:
        print("No detailed results found for confidence distribution plot")
        return
    
    combined_df = pd.concat(all_dfs, ignore_index=True)
    
    # Create subplots: 2 rows (explicit, implicit) x 1 column
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    for idx, dataset_type in enumerate(["explicit", "implicit"]):
        ax = axes[idx]
        dataset_df = combined_df[combined_df["dataset"] == dataset_type]
        
        for model in ["bert", "roberta", "deberta"]:
            model_df = dataset_df[dataset_df["model"] == model]
            if len(model_df) > 0:
                ax.hist(
                    model_df["ci"],
                    bins=50,
                    alpha=0.6,
                    label=model.upper(),
                    density=True
                )
        
        ax.set_xlabel("Confidence Score (ci = max(pi, 1-pi))", fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title(f"Confidence Distribution - {dataset_type.capitalize()} Dataset", fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "confidence_distribution.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved confidence distribution plot to {output_path}")
    plt.close()


def plot_hce_curves(results_dir: str, output_dir: str):
    """
    Plot HCE curves (HCE@τ vs τ) for all models.
    """
    results = load_results(results_dir)
    
    if not results:
        print("No results found for HCE curves plot")
        return
    
    # Extract thresholds and HCE values
    thresholds = [0.90, 0.95, 0.99]
    
    # Create subplots: 2 rows (explicit, implicit) x 1 column
    fig, axes = plt.subplots(2, 1, figsize=(10, 10))
    
    for idx, dataset_type in enumerate(["explicit", "implicit"]):
        ax = axes[idx]
        
        for model in ["bert", "roberta", "deberta"]:
            key = f"{model}_{dataset_type}"
            if key in results:
                hce_values = []
                for tau in thresholds:
                    hce_key = f"hce_{tau:.2f}"
                    if hce_key in results[key]["metrics"]:
                        hce_values.append(results[key]["metrics"][hce_key])
                    else:
                        hce_values.append(0.0)
                
                ax.plot(
                    thresholds,
                    hce_values,
                    marker="o",
                    linewidth=2,
                    markersize=8,
                    label=model.upper()
                )
        
        ax.set_xlabel("Confidence Threshold (τ)", fontsize=12)
        ax.set_ylabel("High-Confidence Error Rate (HCE@τ)", fontsize=12)
        ax.set_title(f"HCE Curves - {dataset_type.capitalize()} Dataset", fontsize=14, fontweight="bold")
        ax.set_xticks(thresholds)
        ax.set_ylim(bottom=0)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "hce_curves.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved HCE curves plot to {output_path}")
    plt.close()


def plot_interval_bar_charts(results_dir: str, output_dir: str):
    """
    Plot bar charts showing total samples and error samples by probability interval.
    """
    results = load_results(results_dir)
    
    if not results:
        print("No results found for interval bar charts")
        return
    
    # Create subplots: 2 rows (explicit, implicit) x 3 columns (bert, roberta, deberta)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    for dataset_idx, dataset_type in enumerate(["explicit", "implicit"]):
        for model_idx, model in enumerate(["bert", "roberta", "deberta"]):
            ax = axes[dataset_idx, model_idx]
            
            key = f"{model}_{dataset_type}"
            if key in results and "interval_statistics" in results[key]:
                intervals_df = pd.DataFrame(results[key]["interval_statistics"])
                
                if len(intervals_df) > 0:
                    x = np.arange(len(intervals_df))
                    width = 0.35
                    
                    # Plot total samples and error samples
                    ax.bar(
                        x - width/2,
                        intervals_df["total_samples"],
                        width,
                        label="Total Samples",
                        alpha=0.7,
                        color="steelblue"
                    )
                    ax.bar(
                        x + width/2,
                        intervals_df["error_samples"],
                        width,
                        label="Error Samples",
                        alpha=0.7,
                        color="crimson"
                    )
                    
                    ax.set_xlabel("Probability Interval", fontsize=10)
                    ax.set_ylabel("Number of Samples", fontsize=10)
                    ax.set_title(
                        f"{model.upper()} - {dataset_type.capitalize()}",
                        fontsize=12,
                        fontweight="bold"
                    )
                    ax.set_xticks(x)
                    ax.set_xticklabels(intervals_df["interval"], rotation=45, ha="right")
                    ax.legend()
                    ax.grid(True, alpha=0.3, axis="y")
                else:
                    ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                    ax.set_title(f"{model.upper()} - {dataset_type.capitalize()}", fontsize=12)
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(f"{model.upper()} - {dataset_type.capitalize()}", fontsize=12)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "error_by_interval.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved interval bar charts to {output_path}")
    plt.close()


def plot_coverage_comparison(results_dir: str, output_dir: str):
    """
    Plot coverage comparison across models and datasets.
    """
    results = load_results(results_dir)
    
    if not results:
        print("No results found for coverage comparison")
        return
    
    thresholds = [0.90, 0.95, 0.99]
    
    # Create subplots: 2 rows (explicit, implicit) x 1 column
    fig, axes = plt.subplots(2, 1, figsize=(10, 10))
    
    for idx, dataset_type in enumerate(["explicit", "implicit"]):
        ax = axes[idx]
        
        models_data = {model: [] for model in ["bert", "roberta", "deberta"]}
        
        for model in ["bert", "roberta", "deberta"]:
            key = f"{model}_{dataset_type}"
            if key in results:
                for tau in thresholds:
                    cov_key = f"coverage_{tau:.2f}"
                    if cov_key in results[key]["metrics"]:
                        models_data[model].append(results[key]["metrics"][cov_key])
                    else:
                        models_data[model].append(0.0)
        
        x = np.arange(len(thresholds))
        width = 0.25
        
        for i, (model, coverages) in enumerate(models_data.items()):
            if coverages:
                ax.bar(
                    x + i * width,
                    coverages,
                    width,
                    label=model.upper(),
                    alpha=0.7
                )
        
        ax.set_xlabel("Confidence Threshold (τ)", fontsize=12)
        ax.set_ylabel("Coverage@τ", fontsize=12)
        ax.set_title(f"Coverage Comparison - {dataset_type.capitalize()} Dataset", fontsize=14, fontweight="bold")
        ax.set_xticks(x + width)
        ax.set_xticklabels([f"{tau:.2f}" for tau in thresholds])
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "coverage_comparison.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved coverage comparison plot to {output_path}")
    plt.close()


def plot_hce_count_comparison(results_dir: str, output_dir: str):
    """
    Plot comparison of HCE counts at different thresholds vs total errors.
    
    This visualization shows:
    - Total errors (baseline)
    - HCE count at 0.90 threshold
    - HCE count at 0.95 threshold
    - HCE count at 0.99 threshold
    
    This helps understand what proportion of errors are high-confidence errors.
    """
    # Load summary.json directly
    summary_path = os.path.join(results_dir, "summary.json")
    if not os.path.exists(summary_path):
        print(f"Summary file not found: {summary_path}")
        return
    
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    
    results = summary.get("results", {})
    if not results:
        print("No results found in summary.json")
        return
    
    thresholds = [0.90, 0.95, 0.99]
    threshold_labels = ["0.90", "0.95", "0.99"]
    
    # Create subplots: 2 rows (explicit, implicit) x 1 column
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    for idx, dataset_type in enumerate(["explicit", "implicit"]):
        ax = axes[idx]
        
        # Prepare data for each model
        models = ["bert", "roberta", "deberta"]
        x = np.arange(len(models))
        width = 0.2
        
        # Colors for different bars
        colors = {
            "total_errors": "#2c3e50",      # Dark gray for total errors
            "hce_0.90": "#e74c3c",         # Red for 0.90
            "hce_0.95": "#f39c12",         # Orange for 0.95
            "hce_0.99": "#27ae60"          # Green for 0.99
        }
        
        # Calculate positions for grouped bars
        positions = {
            "total_errors": x - 1.5 * width,
            "hce_0.90": x - 0.5 * width,
            "hce_0.95": x + 0.5 * width,
            "hce_0.99": x + 1.5 * width
        }
        
        # Extract data for each model
        total_errors_list = []
        hce_90_list = []
        hce_95_list = []
        hce_99_list = []
        
        for model in models:
            key = f"{model}_{dataset_type}"
            if key in results:
                total_errors = results[key].get("total_errors", 0)
                total_errors_list.append(total_errors)
                
                metrics = results[key].get("metrics", {})
                hce_90_list.append(metrics.get("hce_cnt_0.90", 0))
                hce_95_list.append(metrics.get("hce_cnt_0.95", 0))
                hce_99_list.append(metrics.get("hce_cnt_0.99", 0))
            else:
                total_errors_list.append(0)
                hce_90_list.append(0)
                hce_95_list.append(0)
                hce_99_list.append(0)
        
        # Plot bars
        ax.bar(
            positions["total_errors"],
            total_errors_list,
            width,
            label="Total Errors",
            color=colors["total_errors"],
            alpha=0.8,
            edgecolor="black",
            linewidth=1.5
        )
        
        ax.bar(
            positions["hce_0.90"],
            hce_90_list,
            width,
            label="HCE Count @0.90",
            color=colors["hce_0.90"],
            alpha=0.8,
            edgecolor="black",
            linewidth=1.5
        )
        
        ax.bar(
            positions["hce_0.95"],
            hce_95_list,
            width,
            label="HCE Count @0.95",
            color=colors["hce_0.95"],
            alpha=0.8,
            edgecolor="black",
            linewidth=1.5
        )
        
        ax.bar(
            positions["hce_0.99"],
            hce_99_list,
            width,
            label="HCE Count @0.99",
            color=colors["hce_0.99"],
            alpha=0.8,
            edgecolor="black",
            linewidth=1.5
        )
        
        # Add value labels on bars
        for i, model in enumerate(models):
            # Total errors label
            if total_errors_list[i] > 0:
                ax.text(
                    positions["total_errors"][i],
                    total_errors_list[i],
                    f"{total_errors_list[i]}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold"
                )
            
            # HCE labels
            for tau_idx, tau_label in enumerate(threshold_labels):
                hce_key = f"hce_{tau_label}"
                hce_values = [hce_90_list, hce_95_list, hce_99_list][tau_idx]
                if hce_values[i] > 0:
                    ax.text(
                        positions[hce_key][i],
                        hce_values[i],
                        f"{hce_values[i]}",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        fontweight="bold"
                    )
        
        # Customize axes
        # Remove xlabel to avoid overlap with percentage annotations
        ax.set_ylabel("Number of Errors", fontsize=12, fontweight="bold")
        ax.set_title(
            f"High-Confidence Error Count Comparison - {dataset_type.capitalize()} Dataset",
            fontsize=14,
            fontweight="bold",
            pad=15
        )
        ax.set_xticks(x)
        ax.set_xticklabels([m.upper() for m in models], fontsize=11, fontweight="bold")
        # Only show legend for the bottom panel (implicit dataset) to avoid overlap
        if idx == 1:  # Bottom panel (implicit dataset)
            ax.legend(loc="upper left", fontsize=10, framealpha=0.9)
        ax.grid(True, alpha=0.3, axis="y", linestyle="--")
        ax.set_ylim(bottom=0)
        
        # Add percentage annotations below x-axis
        for i, model in enumerate(models):
            key = f"{model}_{dataset_type}"
            if key in results:
                total_errors = total_errors_list[i]
                if total_errors > 0:
                    # Calculate percentages
                    pct_90 = (hce_90_list[i] / total_errors * 100) if total_errors > 0 else 0
                    pct_95 = (hce_95_list[i] / total_errors * 100) if total_errors > 0 else 0
                    pct_99 = (hce_99_list[i] / total_errors * 100) if total_errors > 0 else 0
                    
                    # Add text annotation below x-axis with more space
                    annotation_text = f"@0.90: {pct_90:.1f}%\n@0.95: {pct_95:.1f}%\n@0.99: {pct_99:.1f}%"
                    ax.text(
                        x[i],
                        -ax.get_ylim()[1] * 0.12,  # Increased spacing to avoid overlap
                        annotation_text,
                        ha="center",
                        va="top",
                        fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.7)
                    )
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "hce_count_comparison.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved HCE count comparison plot to {output_path}")
    plt.close()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate visualizations for Experiment B"
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results_rebuttal/experiment_b",
        help="Directory containing experiment results"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save visualizations (default: results_dir/visualizations)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    if args.output_dir is None:
        args.output_dir = os.path.join(args.results_dir, "visualizations")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("Generating visualizations for Experiment B...")
    print(f"Results directory: {args.results_dir}")
    print(f"Output directory: {args.output_dir}")
    
    # Generate all plots
    plot_confidence_distribution(args.results_dir, args.output_dir)
    plot_hce_curves(args.results_dir, args.output_dir)
    plot_interval_bar_charts(args.results_dir, args.output_dir)
    plot_coverage_comparison(args.results_dir, args.output_dir)
    plot_hce_count_comparison(args.results_dir, args.output_dir)
    
    print(f"\n{'='*60}")
    print("Visualization generation complete!")
    print(f"Visualizations saved to: {args.output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

