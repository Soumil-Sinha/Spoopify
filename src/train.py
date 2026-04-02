"""
train.py - fits the actual KMeans model with the chosen K

After finding the optimal K in the previous step, this module
runs KMeans on the full dataset, assigns each track to a cluster,
and then converts the centroids back to original units so we can
actually interpret what each cluster "sounds like".
"""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.features import AUDIO_FEATURES


def run_kmeans(tracks_df, scaled_data, scaler_obj, num_clusters, save_dir="outputs"):
    """
    Fit KMeans clustering on the scaled audio features.
    
    What this does:
    1. Runs kmeans with the specified number of clusters
    2. Adds a 'cluster' column to the dataframe
    3. Converts centroids back to interpretable units
    4. Saves everything to a csv
    
    Parameters
    ----------
    tracks_df    : the original cleaned dataframe
    scaled_data  : numpy array of scaled features (from DataScaler)
    scaler_obj   : the DataScaler instance (needed to unscale centroids)
    num_clusters : how many clusters to use
    
    Returns the dataframe with the new cluster column added.
    """
    
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "=" * 55)
    print(f"  PHASE 5: Training KMeans (K={num_clusters})")
    print("=" * 55)
    
    # configure and fit the model
    kmeans_model = KMeans(
        n_clusters=num_clusters,
        init="k-means++",
        n_init=10,
        random_state=42,
    )
    kmeans_model.fit(scaled_data)
    
    # add cluster assignments to our dataframe
    result_df = tracks_df.copy()
    result_df["cluster"] = kmeans_model.labels_
    
    print(f"  KMeans converged after {kmeans_model.n_iter_} iterations")
    
    # show how many tracks are in each cluster
    print("\n  Cluster sizes:")
    cluster_counts = result_df["cluster"].value_counts().sort_index()
    for cluster_id, count in cluster_counts.items():
        percentage = count / len(result_df) * 100
        print(f"    Cluster {cluster_id}: {count:>7,} tracks ({percentage:.1f}%)")
    
    # convert the centroids back to original feature units
    # so we can actually understand what each cluster represents
    raw_centroids = kmeans_model.cluster_centers_
    readable_centroids = scaler_obj.unscale(raw_centroids)
    
    centroid_table = pd.DataFrame(readable_centroids, columns=AUDIO_FEATURES)
    centroid_table.index.name = "cluster"
    
    print("\n  Centroid profiles (in original units):")
    print(centroid_table.round(3).to_string())
    
    # save the annotated dataset
    csv_path = os.path.join(save_dir, "clustered_tracks.csv")
    result_df.to_csv(csv_path, index=False)
    print(f"\n  Saved clustered tracks to {csv_path}")
    print("=" * 55 + "\n")
    
    # stash some extra info on the dataframe for the analysis phase
    result_df.attrs["model"] = kmeans_model
    result_df.attrs["centroid_table"] = centroid_table
    result_df.attrs["num_clusters"] = num_clusters
    
    return result_df
