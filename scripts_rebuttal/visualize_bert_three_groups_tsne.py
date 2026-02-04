"""
Visualize BERT hidden states for three groups in one t-SNE plot:
- Explicit Suicide
- Explicit Non-Suicide
- Implicit Suicide

The script reuses the hidden states already saved by
`scripts_rebuttal/extract_features_and_visualize.py`:
- results_rebuttal/feature_analysis/bert_explicit_features.npz
- results_rebuttal/feature_analysis/bert_implicit_features.npz
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def load_features(explicit_path: str, implicit_path: str):
    """Load hidden states and labels from npz feature files."""
    explicit_data = np.load(explicit_path)
    implicit_data = np.load(implicit_path)

    explicit_hidden = explicit_data["hidden_states"]
    explicit_labels = explicit_data["true_labels"]

    implicit_hidden = implicit_data["hidden_states"]
    implicit_labels = implicit_data["true_labels"]

    return explicit_hidden, explicit_labels, implicit_hidden, implicit_labels


def build_groups(explicit_hidden, explicit_labels, implicit_hidden, implicit_labels):
    """
    Build combined hidden states and group labels:
    - explicit_suicide: label==1 from explicit test set
    - explicit_non_suicide: label==0 from explicit test set
    - implicit_suicide: label==1 from implicit dataset
    """
    hidden_list = []
    group_list = []

    # Explicit dataset
    for h, y in zip(explicit_hidden, explicit_labels):
        if y == 1:
            group_list.append("explicit_suicide")
        else:
            group_list.append("explicit_non_suicide")
        hidden_list.append(h)

    # Implicit dataset (typically all suicide=1)
    for h, y in zip(implicit_hidden, implicit_labels):
        if y == 1:
            group_list.append("implicit_suicide")
        else:
            # In case there are any 0s, still tag as implicit_non_suicide for clarity
            group_list.append("implicit_non_suicide")
        hidden_list.append(h)

    hidden = np.vstack(hidden_list)
    groups = np.array(group_list)
    return hidden, groups


def subsample_by_group(hidden, groups, max_per_group: int, rng: np.random.RandomState):
    """Optionally subsample each group to at most max_per_group points."""
    if max_per_group is None or max_per_group <= 0:
        return hidden, groups

    unique_groups = np.unique(groups)
    indices_to_keep = []

    for g in unique_groups:
        mask = groups == g
        idx = np.where(mask)[0]
        if len(idx) > max_per_group:
            rng.shuffle(idx)
            idx = idx[:max_per_group]
        indices_to_keep.append(idx)

    indices_to_keep = np.concatenate(indices_to_keep)
    indices_to_keep.sort()
    return hidden[indices_to_keep], groups[indices_to_keep]


def plot_tsne(hidden, groups, output_path: str):
    """Run PCA + t-SNE on hidden states and plot three groups with different colors."""
    print(f"Total samples for t-SNE: {hidden.shape[0]}")

    # PCA to 50D
    print("Applying PCA...")
    pca = PCA(n_components=min(50, hidden.shape[1]), random_state=42)
    hidden_pca = pca.fit_transform(hidden)
    print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.4f}")

    # t-SNE to 2D
    print("Applying t-SNE...")
    # perplexity must be < number of samples, use a safe lower bound
    perplexity = min(30, max(5, hidden.shape[0] - 1))
    tsne = TSNE(
        n_components=2,
        random_state=42,
        perplexity=perplexity,
        n_iter=1000,
        verbose=1,
    )
    coords = tsne.fit_transform(hidden_pca)

    # Plot
    group_colors = {
        "explicit_suicide": "#e74c3c",  # red
        "explicit_non_suicide": "#2ecc71",  # green
        "implicit_suicide": "#3498db",  # blue
        "implicit_non_suicide": "#9b59b6",  # fallback color if exists
    }

    plt.figure(figsize=(10, 8))
    for g in np.unique(groups):
        mask = groups == g
        plt.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=20,
            alpha=0.6,
            label=f"{g.replace('_', ' ').title()} (n={mask.sum()})",
            c=group_colors.get(g, "#7f8c8d"),
            edgecolors="black",
            linewidths=0.3,
        )

    plt.xlabel("t-SNE Dimension 1", fontsize=12)
    plt.ylabel("t-SNE Dimension 2", fontsize=12)
    plt.title(
        "BERT Hidden States t-SNE\nExplicit Suicide vs Explicit Non-Suicide vs Implicit Suicide",
        fontsize=14,
        fontweight="bold",
    )
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved 3-group BERT t-SNE plot to {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Visualize BERT hidden states for Explicit Suicide, Explicit Non-Suicide, "
            "and Implicit Suicide with t-SNE."
        )
    )
    parser.add_argument(
        "--explicit_features",
        type=str,
        default="results_rebuttal/feature_analysis/bert_explicit_features.npz",
        help="Path to BERT explicit features npz file",
    )
    parser.add_argument(
        "--implicit_features",
        type=str,
        default="results_rebuttal/feature_analysis/bert_implicit_features.npz",
        help="Path to BERT implicit features npz file",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="results_rebuttal/feature_analysis/bert_explicit_implicit_3groups_tsne.png",
        help="Path to save the t-SNE plot",
    )
    parser.add_argument(
        "--max_per_group",
        type=int,
        default=0,
        help="Maximum samples per group for t-SNE (<=0 means use all samples)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("Loading BERT features...")
    explicit_hidden, explicit_labels, implicit_hidden, implicit_labels = load_features(
        args.explicit_features, args.implicit_features
    )

    print("Building groups: explicit_suicide, explicit_non_suicide, implicit_suicide...")
    hidden, groups = build_groups(
        explicit_hidden, explicit_labels, implicit_hidden, implicit_labels
    )

    rng = np.random.RandomState(42)
    hidden_sub, groups_sub = subsample_by_group(
        hidden, groups, args.max_per_group, rng
    )

    print("Running PCA + t-SNE and plotting...")
    plot_tsne(hidden_sub, groups_sub, args.output_path)


if __name__ == "__main__":
    main()


