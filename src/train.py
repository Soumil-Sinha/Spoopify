import pandas as pd
from sklearn.mixture import GaussianMixture

def run_gmm(tracks_df, scaled_data, scaler_obj, k):
    """
    Fits the final GMM model with the chosen number of clusters, 
    tags every song with its cluster ID, and inverse-transforms 
    the centroids back into readable formats (bpm, decibels, etc).
    """
    
    print("\n" + "=" * 55)
    print(f"  PHASE 5: Training Gaussian Mixture Model (K={k})")
    print("=" * 55)
    
    gmm = GaussianMixture(n_components=k, covariance_type='diag', n_init=3, random_state=42)
    cluster_labels = gmm.fit_predict(scaled_data)
    
    # make a copy to avoid SettingWithCopyWarnings
    tracks_df = tracks_df.copy()
    tracks_df["cluster"] = cluster_labels
    
    # in GMM, the cluster centers are stored in .means_
    raw_centroids = gmm.means_
    
    # back to human-readable numbers (BPM instead of Z-scores)
    original_scale_centroids = scaler_obj.unscale(raw_centroids)
    
    # store it as a dataframe inside the dataframe's metadata
    centroid_df = pd.DataFrame(original_scale_centroids, columns=scaler_obj.get_feature_names())
    tracks_df.attrs["centroid_table"] = centroid_df
    
    # save the cluster coordinates inside the scaler object so analyse.py can use them
    scaler_obj.cluster_centers = original_scale_centroids
    
    import os
    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", "clustered_tracks.csv")
    tracks_df.to_csv(out_path, index=False)
    
    print(f"  Assigned {len(tracks_df):,} tracks to {k} clusters")
    print(f"  Saved clustered tracks to {out_path}")
    print("=" * 55 + "\n")
    
    return tracks_df
