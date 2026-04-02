"""
preprocess.py - standardizes the features and does PCA

Without scaling, features like tempo (60-200 BPM) would completely
dominate the distance calculations in kmeans compared to features
that sit between 0 and 1. StandardScaler brings them all to the
same scale (mean=0, std=1).

PCA is only used for making the 2D scatter plot - we train kmeans
on the full 9-dimensional scaled data.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


class DataScaler:
    """
    Handles scaling and optional PCA reduction.
    
    Keeps references to the fitted scaler and PCA objects so we can
    reverse the scaling later (to interpret centroids in original units).
    
    Basic usage:
        scaler_obj = DataScaler()
        scaled = scaler_obj.scale_data(feature_df)
        reduced = scaler_obj.reduce_to_2d()
        original_values = scaler_obj.unscale(some_scaled_array)
    """
    
    def __init__(self, num_pca_dims=2):
        self._scaler = StandardScaler()
        self._pca = PCA(n_components=num_pca_dims, random_state=42)
        self._scaled_cache = None   # store scaled data for PCA later
    
    def scale_data(self, feature_df):
        """
        Apply standard scaling to the feature dataframe.
        
        This transforms each column to have mean=0 and variance=1.
        Returns a numpy array of the scaled values.
        """
        print("\n" + "=" * 55)
        print("  PHASE 3: Preprocessing (Scaling)")
        print("=" * 55)
        
        scaled_values = self._scaler.fit_transform(feature_df)
        self._scaled_cache = scaled_values
        
        # verify scaling worked correctly
        avg = scaled_values.mean()
        deviation = scaled_values.std()
        print(f"  Applied StandardScaler to {feature_df.shape[1]} features")
        print(f"  After scaling -> mean: {avg:.4f}, std: {deviation:.4f}")
        print(f"  (PCA reduction available via .reduce_to_2d())")
        print("=" * 55 + "\n")
        
        return scaled_values
    
    def reduce_to_2d(self):
        """
        Project the scaled data down to 2 dimensions using PCA.
        This is just for visualization - not for training.
        
        Has to be called after scale_data().
        """
        if self._scaled_cache is None:
            raise RuntimeError("You need to call scale_data() first before reducing dimensions!")
        
        projected = self._pca.fit_transform(self._scaled_cache)
        
        # how much variance do these 2 components capture?
        variance = self._pca.explained_variance_ratio_
        pc1_var = variance[0] * 100
        pc2_var = variance[1] * 100
        total_var = sum(variance) * 100
        print(f"  PCA results: PC1 explains {pc1_var:.1f}%, PC2 explains {pc2_var:.1f}%")
        print(f"  Total variance captured: {total_var:.1f}%")
        
        return projected
    
    def unscale(self, scaled_array):
        """
        Convert scaled values back to original units.
        Useful for interpreting cluster centroids in human-readable form.
        """
        return self._scaler.inverse_transform(scaled_array)
    
    def get_feature_names(self):
        """Returns the feature names that were used during fitting."""
        if hasattr(self._scaler, "feature_names_in_"):
            return list(self._scaler.feature_names_in_)
        return []
