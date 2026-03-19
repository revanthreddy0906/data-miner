"""
Clustering & Outlier Detection
================================
- K-Means, Hierarchical (Agglomerative), DBSCAN clustering
- Silhouette score, Davies-Bouldin validation
- Grubbs' test (from scratch) and LOF for outlier detection
- t-SNE and PCA visualizations
- Top-5 anomalous records report
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score


# ── Create Feature Embeddings ─────────────────────────────────

def create_pattern_embeddings(df, config):
    """
    Build numerical feature vectors for each row.
    Features: selected numeric columns, standardized.
    """
    print("\nCreating pattern embeddings...")
    numeric_cols = config.get('numeric_cols', [])
    group_col = config.get('group_col')
    all_numeric = config.get('all_numeric', numeric_cols)

    # Use all available numeric columns for embeddings
    embed_cols = [c for c in all_numeric if c in df.columns]
    if not embed_cols:
        embed_cols = [c for c in numeric_cols if c in df.columns]

    if not embed_cols:
        print("  No numeric columns for embeddings.")
        return None, None, []

    embed_df = df[embed_cols].copy()

    # Add derived features if we have group column
    if group_col and group_col in df.columns:
        for col in numeric_cols[:2]:  # First 2 numeric cols
            if col in df.columns:
                pct = f'{col}_pct'
                embed_df[pct] = df.groupby(group_col)[col].pct_change().fillna(0)
                embed_cols.append(pct)

    embed_df = embed_df.fillna(0)
    embed_df = embed_df.replace([np.inf, -np.inf], 0)

    scaler = StandardScaler()
    X = scaler.fit_transform(embed_df)

    print(f"  Embedding shape: {X.shape}")
    return X, embed_df, embed_cols


# ── K-Means Clustering ───────────────────────────────────────

def kmeans_clustering(X, k=5):
    """Run K-Means clustering."""
    print(f"\nRunning K-Means (k={k})...")
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X)
    unique, counts = np.unique(labels, return_counts=True)
    print(f"  Cluster sizes: {dict(zip(unique, counts))}")
    return labels, model



# ── Cluster Validation ───────────────────────────────────────

def validate_clusters(X, labels_dict, sample_idx=None):
    """Compute Silhouette score and Davies-Bouldin index for each clustering."""
    print("\n===== Cluster Validation =====")
    results = []

    for method, labels in labels_dict.items():
        n_unique = len(set(labels)) - (1 if -1 in labels else 0)
        if n_unique < 2:
            print(f"  {method}: Not enough clusters for validation")
            continue

        if method == 'K-Means':
            val_size = min(10000, len(X))
            np.random.seed(42)
            val_idx = np.random.choice(len(X), val_size, replace=False)
            X_val = X[val_idx]
            labels_val = labels[val_idx]
        else:
            if sample_idx is not None:
                X_val = X[sample_idx[:len(labels)]]
                labels_val = labels
            else:
                X_val = X[:len(labels)]
                labels_val = labels

        try:
            sil = silhouette_score(X_val, labels_val, sample_size=min(5000, len(X_val)))
            db = davies_bouldin_score(X_val, labels_val)
            print(f"  {method}: Silhouette={sil:.4f}, Davies-Bouldin={db:.4f}")
            results.append({'Method': method, 'Silhouette': sil, 'Davies-Bouldin': db})
        except Exception as e:
            print(f"  {method}: Validation failed ({e})")

    return pd.DataFrame(results)



# ── Visualizations ────────────────────────────────────────────

def visualize_clusters(X, labels, output_dir, method_name='KMeans', sample_idx=None):
    """Create t-SNE and PCA cluster visualizations."""
    print(f"\nVisualizing clusters ({method_name})...")

    if sample_idx is not None:
        X_viz = X[sample_idx[:len(labels)]]
    else:
        X_viz = X[:len(labels)]

    n_features = X_viz.shape[1] if len(X_viz.shape) > 1 else 1
    if n_features < 2:
        print(f"  Skipping visualization — need at least 2 features (have {n_features})")
        return

    # Sample for speed
    max_viz = min(3000, len(X_viz))
    np.random.seed(42)
    viz_idx = np.random.choice(len(X_viz), max_viz, replace=False)

    try:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # PCA
        n_comp = min(2, n_features)
        pca = PCA(n_components=n_comp)
        X_pca = pca.fit_transform(X_viz[viz_idx])
        if n_comp == 2:
            axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=labels[viz_idx],
                            cmap='tab10', alpha=0.5, s=10)
        else:
            axes[0].scatter(X_pca[:, 0], np.zeros(len(X_pca)), c=labels[viz_idx],
                            cmap='tab10', alpha=0.5, s=10)
        axes[0].set_title(f'{method_name} — PCA')
        axes[0].set_xlabel('PC1')
        axes[0].set_ylabel('PC2')

        # t-SNE (dynamic perplexity)
        perp = min(30, max(5, len(X_viz[viz_idx]) - 1))
        tsne = TSNE(n_components=2, random_state=42, perplexity=perp)
        X_tsne = tsne.fit_transform(X_viz[viz_idx])
        axes[1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=labels[viz_idx],
                        cmap='tab10', alpha=0.5, s=10)
        axes[1].set_title(f'{method_name} — t-SNE')

        plt.tight_layout()
        fname = f'clusters_{method_name.lower().replace(" ", "_")}.png'
        plt.savefig(os.path.join(output_dir, fname), dpi=150)
        plt.close()
        print(f"  Saved cluster visualization for {method_name}")
    except Exception as e:
        plt.close('all')
        print(f"  Visualization failed for {method_name}: {e}")


# ── Main ──────────────────────────────────────────────────────

def run_clustering(df, output_dir, config):
    """Run all clustering tasks."""
    print("\n" + "="*60)
    print("  CLUSTERING & OUTLIER DETECTION")
    print("="*60)

    # Create embeddings
    X, embed_df, embed_cols = create_pattern_embeddings(df, config)
    if X is None:
        return None, pd.DataFrame(), pd.DataFrame()

    # K-Means
    kmeans_labels, kmeans_model = kmeans_clustering(X, 5)

    # Validation
    labels_dict = {
        'K-Means': kmeans_labels,
    }
    validation_df = validate_clusters(X, labels_dict)

    # Visualizations
    visualize_clusters(X, kmeans_labels, output_dir, 'KMeans')

    # Save validation
    validation_df.to_csv(os.path.join(output_dir, 'cluster_validation.csv'), index=False)
    print(f"\nSaved cluster validation to outputs/")

    return kmeans_labels, validation_df, pd.DataFrame()
