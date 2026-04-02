"""
choose_k.py - figures out the best number of clusters

I'm using two methods together:
1. Elbow method - plot inertia vs K and look for the "bend"
2. Silhouette score - measures how well-separated the clusters are

Using both helps avoid false elbows. For this kind of music dataset
the sweet spot is usually somewhere in the 6-10 range.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")       # save to file instead of showing a window
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def evaluate_k_range(scaled_data, min_k=2, max_k=15, save_dir="outputs"):
    """
    Try different values of K and measure how good each one is.
    
    For each K we fit kmeans and record:
    - inertia (within-cluster sum of squares) -> lower = tighter clusters
    - silhouette score -> higher = better separated clusters
    
    Saves a plot showing both metrics and returns the best K.
    """
    
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "=" * 55)
    print(f"  PHASE 4: Finding Best K (testing {min_k} through {max_k})")
    print("=" * 55)
    
    k_values = list(range(min_k, max_k + 1))
    inertia_scores = []
    silhouette_scores = []
    
    # header for the results table
    print(f"  {'K':>4}  {'Inertia':>14}  {'Silhouette':>12}")
    print(f"  {'---':>4}  {'-'*14}  {'-'*12}")
    
    for k in k_values:
        # fit kmeans with this K
        model = KMeans(
            n_clusters=k,
            init="k-means++",      # smart initialization
            n_init=10,              # try 10 random starts
            random_state=42         # reproducible results
        )
        cluster_labels = model.fit_predict(scaled_data)
        
        # record the metrics
        inertia_val = model.inertia_
        
        # use a subsample for silhouette on large datasets (way faster)
        n_samples = min(20000, len(scaled_data))
        sil_val = silhouette_score(
            scaled_data, cluster_labels,
            sample_size=n_samples, random_state=42
        )
        
        inertia_scores.append(inertia_val)
        silhouette_scores.append(sil_val)
        
        print(f"  {k:>4}  {inertia_val:>14,.1f}  {sil_val:>12.4f}")
    
    # which K had the best silhouette?
    best_idx = int(np.argmax(silhouette_scores))
    best_k = k_values[best_idx]
    best_score = silhouette_scores[best_idx]
    print(f"\n  >> Recommended K = {best_k}  (silhouette = {best_score:.4f})")
    
    # ---- make the plot ----
    _make_elbow_plot(k_values, inertia_scores, silhouette_scores, best_k, save_dir)
    
    print("=" * 55 + "\n")
    return best_k


def _make_elbow_plot(k_vals, inertias, silhouettes, best_k, save_dir):
    """
    Creates a dual-axis plot with inertia on the left y-axis
    and silhouette on the right y-axis. Dark theme because it
    looks better in presentations.
    """
    
    fig, left_ax = plt.subplots(figsize=(10, 5))
    
    # dark background
    fig.patch.set_facecolor("#1a1a2e")
    left_ax.set_facecolor("#16213e")
    
    # plot inertia (left axis)
    red = "#e94560"
    left_ax.plot(k_vals, inertias, color=red, linewidth=1.8,
                 marker="o", markersize=6, label="Inertia (elbow)")
    left_ax.set_xlabel("Number of Clusters (K)", color="white", fontsize=12)
    left_ax.set_ylabel("Inertia", color=red, fontsize=12)
    left_ax.tick_params(axis="y", labelcolor=red)
    left_ax.tick_params(axis="x", colors="white")
    
    # clean up the spines
    left_ax.spines["bottom"].set_color("#444")
    left_ax.spines["left"].set_color(red)
    left_ax.spines["right"].set_visible(False)
    left_ax.spines["top"].set_visible(False)
    
    # plot silhouette (right axis)
    cyan = "#53d8fb"
    right_ax = left_ax.twinx()
    right_ax.plot(k_vals, silhouettes, color=cyan, linewidth=1.8,
                  marker="s", markersize=6, linestyle="--",
                  label="Silhouette Score")
    
    # mark the best K with a vertical line
    right_ax.axvline(x=best_k, color="#f5a623", linestyle=":",
                     linewidth=1.5, label=f"Best K = {best_k}")
    
    right_ax.set_ylabel("Silhouette Score", color=cyan, fontsize=12)
    right_ax.tick_params(axis="y", labelcolor=cyan)
    right_ax.spines["right"].set_color(cyan)
    right_ax.spines["top"].set_visible(False)
    right_ax.set_facecolor("#16213e")
    
    # combine legends from both axes
    lines_l, labels_l = left_ax.get_legend_handles_labels()
    lines_r, labels_r = right_ax.get_legend_handles_labels()
    left_ax.legend(lines_l + lines_r, labels_l + labels_r,
                   facecolor="#1a1a2e", labelcolor="white",
                   framealpha=0.8, loc="upper center",
                   bbox_to_anchor=(0.5, -0.15), ncol=3)
    
    plt.title("Elbow Method & Silhouette Score",
              color="white", fontsize=15, pad=14, fontweight="bold")
    plt.tight_layout()
    
    output_path = os.path.join(save_dir, "elbow_silhouette.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Plot saved to {output_path}")
