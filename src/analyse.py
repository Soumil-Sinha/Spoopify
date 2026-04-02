"""
analyse.py - visualization and interpretation of the clustering results

This is the fun part - we take the cluster assignments from KMeans
and try to understand what each cluster actually represents musically.

Three main outputs:
1. A 2D scatter plot using PCA to project 9D data onto a plane
2. A radar chart showing the "acoustic fingerprint" of each cluster
3. Human-readable names for each cluster based on its centroid values

The naming is rule-based - I look at which features are high/low in
each centroid and assign a descriptive label like "High-Energy Dance"
or "Sparse Acoustic".
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.features import AUDIO_FEATURES


# colors that look good on a dark background
# picked these manually to be easily distinguishable
PALETTE = [
    "#e94560", "#53d8fb", "#f5a623", "#7ed321",
    "#9b59b6", "#1abc9c", "#e67e22", "#3498db",
    "#e74c3c", "#2ecc71", "#f39c12", "#8e44ad",
    "#16a085", "#d35400", "#27ae60",
]


# ===== CLUSTER NAMING LOGIC =====

def _figure_out_name(centroid_row):
    """
    Look at the centroid values and pick a descriptive name.
    
    I'm checking these in a specific priority order - for example
    something with high speechiness is probably rap/spoken word
    regardless of its other features, so that gets checked first.
    """
    
    energy_val      = centroid_row["energy"]
    dance_val       = centroid_row["danceability"]
    valence_val     = centroid_row["valence"]
    acoustic_val    = centroid_row["acousticness"]
    tempo_val       = centroid_row["tempo"]
    loudness_val    = centroid_row["loudness"]
    speech_val      = centroid_row["speechiness"]
    instrumental_val = centroid_row["instrumentalness"]
    liveness_val    = centroid_row["liveness"]
    
    # check in priority order
    if speech_val > 0.25:
        return "Spoken-Word / Rap"
    
    if instrumental_val > 0.60:
        return "Instrumental / Ambient"
    
    if acoustic_val > 0.70 and energy_val < 0.35:
        return "Sparse Acoustic"
    
    if energy_val > 0.75 and dance_val > 0.70:
        return "High-Energy Dance"
    
    if valence_val < 0.30 and tempo_val < 100:
        return "Dark & Low-Tempo"
    
    if valence_val > 0.65 and dance_val > 0.60:
        return "Upbeat & Cheerful"
    
    if liveness_val > 0.60:
        return "Live Performance"
    
    if energy_val > 0.65 and loudness_val > -6:
        return "Hard-Hitting / Loud"
    
    if acoustic_val > 0.50 and instrumental_val > 0.30:
        return "Mellow Instrumental"
    
    # nothing matched strongly enough
    return "Mixed / Balanced"


def assign_cluster_names(centroid_table):
    """
    Go through each cluster centroid and assign a descriptive name.
    If two clusters get the same name, append a number to tell them apart.
    
    Returns a dict like {0: "High-Energy Dance", 1: "Sparse Acoustic", ...}
    """
    
    names = {}
    for idx, row in centroid_table.iterrows():
        names[idx] = _figure_out_name(row)
    
    # handle duplicate names by adding numbers
    name_counter = {}
    final_names = {}
    for cluster_id, name in names.items():
        if name in name_counter:
            name_counter[name] += 1
            final_names[cluster_id] = f"{name} {name_counter[name]}"
        else:
            name_counter[name] = 1
            final_names[cluster_id] = name
    
    return final_names


# ===== PCA SCATTER PLOT =====

def _draw_scatter(pca_points, labels, cluster_names, k, save_dir):
    """
    Makes a 2D scatter plot where each dot is a track, colored by
    its cluster assignment. Uses PCA-reduced coordinates.
    
    For large datasets I subsample to 80k points max so the plot
    doesn't take forever to render and the file isn't huge.
    """
    
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor("#0d0d1a")
    ax.set_facecolor("#13132a")
    
    num_points = len(labels)
    
    # subsample if dataset is too large for plotting
    if num_points > 80000:
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(num_points, size=80000, replace=False)
        plot_x = pca_points[sample_idx]
        plot_labels = labels[sample_idx]
    else:
        plot_x = pca_points
        plot_labels = labels
    
    # scatter each cluster in its own color
    for cid in range(k):
        mask = plot_labels == cid
        color = PALETTE[cid % len(PALETTE)]
        ax.scatter(
            plot_x[mask, 0], plot_x[mask, 1],
            s=4, alpha=0.35, color=color,
            label=f"C{cid}: {cluster_names[cid]}",
            rasterized=True,      # makes the pdf/png smaller
        )
    
    # overlay a star marker at each cluster's center
    for cid in range(k):
        in_cluster = labels == cid
        center_x = pca_points[in_cluster, 0].mean()
        center_y = pca_points[in_cluster, 1].mean()
        color = PALETTE[cid % len(PALETTE)]
        ax.scatter(center_x, center_y, s=220, marker="*",
                   color=color, edgecolors="white",
                   linewidths=0.8, zorder=5)
        ax.annotate(f"C{cid}", (center_x, center_y),
                    color="white", fontsize=8,
                    ha="center", va="bottom",
                    xytext=(0, 8), textcoords="offset points")
    
    # style the axes
    ax.set_xlabel("PC 1", color="#aaa", fontsize=11)
    ax.set_ylabel("PC 2", color="#aaa", fontsize=11)
    ax.tick_params(colors="#666")
    for spine in ax.spines.values():
        spine.set_color("#333")
    
    ax.legend(loc="upper right", fontsize=8,
              facecolor="#1a1a2e", labelcolor="white",
              framealpha=0.85, markerscale=3)
    
    plt.title("Acoustic Cluster Map (PCA 2D Projection)",
              color="white", fontsize=15, fontweight="bold", pad=16)
    plt.tight_layout()
    
    filepath = os.path.join(save_dir, "pca_scatter.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  PCA scatter plot -> {filepath}")


# ===== RADAR CHART =====

def _draw_radar(centroid_table, cluster_names, k, save_dir):
    """
    Draws a radar/spider chart for each cluster showing its
    acoustic profile. Each axis is one of the 9 audio features.
    
    The centroid values are normalized to [0, 1] per feature so
    that the radar shapes are comparable across features with
    different natural ranges.
    """
    
    # normalize each feature column to 0-1 range across clusters
    col_mins = centroid_table.min()
    col_maxs = centroid_table.max()
    col_range = (col_maxs - col_mins).replace(0, 1)  # avoid divide by zero
    normalized = (centroid_table - col_mins) / col_range
    
    num_features = len(AUDIO_FEATURES)
    
    # angles for the radar spokes (plus one to close the polygon)
    angles = np.linspace(0, 2 * np.pi, num_features, endpoint=False)
    angles_closed = np.concatenate([angles, [angles[0]]])
    
    # stack them in pairs of 2 for maximum readability
    num_cols = min(k, 2)
    num_rows = int(np.ceil(k / num_cols))
    
    # using bigger subplots so feature labels actually have room to breathe
    subplot_size = 5.5
    fig, axes_grid = plt.subplots(
        num_rows, num_cols,
        figsize=(num_cols * subplot_size, num_rows * subplot_size),
        subplot_kw={"polar": True},
        constrained_layout=True
    )
    fig.patch.set_facecolor("#0d0d1a")
    
    # make sure axes_grid is always 2D for consistent indexing
    if k == 1:
        axes_grid = np.array([[axes_grid]])
    elif num_rows == 1:
        axes_grid = axes_grid[np.newaxis, :]
    elif num_cols == 1:
        axes_grid = axes_grid[:, np.newaxis]
    
    for slot in range(num_rows * num_cols):
        row_num, col_num = divmod(slot, num_cols)
        ax = axes_grid[row_num, col_num]
        ax.set_facecolor("#13132a")
        
        # hide empty subplot slots
        if slot >= k:
            ax.set_visible(False)
            continue
        
        # get this cluster's normalized values and close the polygon
        feature_vals = normalized.iloc[slot].values.tolist()
        feature_vals.append(feature_vals[0])
        
        color = PALETTE[slot % len(PALETTE)]
        ax.plot(angles_closed, feature_vals, color=color, linewidth=2.5)
        ax.fill(angles_closed, feature_vals, alpha=0.25, color=color)
        
        # label the spokes - bigger font + extra padding so they don't crowd in
        ax.set_thetagrids(np.degrees(angles), AUDIO_FEATURES,
                          color="#ccc", fontsize=9)
        ax.tick_params(pad=14)   # push labels further from the chart edge
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["25%", "50%", "75%", "100%"],
                           color="#666", fontsize=7)
        ax.spines["polar"].set_color("#444")
        ax.grid(color="#333", linewidth=0.7)
        ax.tick_params(colors="#555")
        
        ax.set_title(f"C{slot}: {cluster_names[slot]}",
                     color="white", fontsize=10, fontweight="bold", pad=12)
    
    fig.suptitle("Cluster Acoustic Fingerprints",
                 color="white", fontsize=18, fontweight="bold")
    
    filepath = os.path.join(save_dir, "radar_chart.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Radar chart      -> {filepath}")


# ===== MAIN ANALYSIS ENTRY POINT =====

def generate_analysis(tracks_df, scaled_data, scaler_obj, num_clusters,
                      save_dir="outputs"):
    """
    Run the complete analysis phase:
    - Name each cluster based on its centroid profile
    - Generate the PCA scatter plot
    - Generate the radar chart
    - Print a summary table
    """
    
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "=" * 55)
    print("  PHASE 6: Analysis & Visualization")
    print("=" * 55)
    
    # get the centroid data from the training phase
    centroid_table = tracks_df.attrs.get("centroid_table")
    if centroid_table is None:
        raise RuntimeError("No centroid data found - did you run the training step?")
    
    # figure out names for each cluster
    cluster_names = assign_cluster_names(centroid_table)
    print("\n  Cluster names:")
    for cid, name in cluster_names.items():
        print(f"    Cluster {cid} -> {name}")
    
    # make the PCA projection for the scatter plot
    print("\n  Running PCA for 2D projection...")
    pca_coords = scaler_obj.reduce_to_2d()
    
    # generate both plots
    cluster_labels = tracks_df["cluster"].values
    _draw_scatter(pca_coords, cluster_labels, cluster_names, num_clusters, save_dir)
    _draw_radar(centroid_table, cluster_names, num_clusters, save_dir)
    
    # print a nice summary table
    print(f"\n  Final cluster breakdown:")
    print(f"  {'ID':>4}  {'Name':<26}  {'Tracks':>8}  {'Pct':>6}")
    print(f"  {'--':>4}  {'-'*26}  {'------':>8}  {'----':>6}")
    
    total_tracks = len(tracks_df)
    for cid in range(num_clusters):
        count = (tracks_df["cluster"] == cid).sum()
        pct = count / total_tracks * 100
        print(f"  {cid:>4}  {cluster_names[cid]:<26}  {count:>8,}  {pct:>5.1f}%")
    
    print(f"\n  All plots saved to '{save_dir}/'")
    print("=" * 55 + "\n")
