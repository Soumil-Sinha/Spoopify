"""
features.py - picks out the 9 audio features we need for clustering
and separates the 'identity' stuff (track name, artist, genre) into
a separate dataframe so we can use it later for labeling

the whole idea is that we DON'T want genre to influence the clustering -
we want to see if kmeans can find natural groupings just from the sound
"""

import pandas as pd


# the 9 continuous audio signals from spotify's API
# these are what we'll actually feed into kmeans
AUDIO_FEATURES = [
    "danceability", "energy", "valence",
    "acousticness", "tempo", "loudness",
    "speechiness", "instrumentalness", "liveness",
]

# columns we want to keep for labeling/analysis but NOT for clustering
IDENTITY_COLS = ["track_id", "track_name", "artists", "track_genre"]


def pick_features(dataframe):
    """
    Takes the cleaned dataframe and splits it into:
    - feature_matrix: just the 9 audio columns (this goes into the model)
    - track_info: identity stuff we'll use later for labeling clusters
    
    Also does a sanity check to make sure no identity columns
    accidentally ended up in the feature matrix.
    """
    
    print("\n" + "=" * 55)
    print("  PHASE 2: Selecting Features")
    print("=" * 55)
    
    # make sure all the columns we need actually exist
    missing_cols = [c for c in AUDIO_FEATURES if c not in dataframe.columns]
    if missing_cols:
        raise ValueError(f"These audio columns are missing from the data: {missing_cols}")
    
    # pull out just the audio features
    feature_matrix = dataframe[AUDIO_FEATURES].copy()
    
    # grab whatever identity columns are available
    available_ids = [c for c in IDENTITY_COLS if c in dataframe.columns]
    track_info = dataframe[available_ids].copy()
    
    # double check: none of the identity columns should be in our feature matrix
    # this would completely defeat the purpose of genre-blind clustering
    for col_name in IDENTITY_COLS:
        if col_name in feature_matrix.columns:
            raise RuntimeError(f"BUG: '{col_name}' leaked into the feature matrix!")
    
    # print out what we picked
    print(f"  Feature matrix shape: {feature_matrix.shape[0]:,} x {feature_matrix.shape[1]}")
    print(f"  Audio features used: {AUDIO_FEATURES}")
    print(f"  Identity columns saved: {available_ids}")
    print(f"  (identity data is kept separate - never fed to kmeans)")
    
    # show the range of each feature so we can see why scaling matters
    # eg tempo goes up to ~200 while danceability is 0-1
    print("\n  Feature ranges:")
    for feat in AUDIO_FEATURES:
        lo = feature_matrix[feat].min()
        hi = feature_matrix[feat].max()
        avg = feature_matrix[feat].mean()
        print(f"    {feat:<20s} range: [{lo:.3f}, {hi:.3f}]  avg: {avg:.3f}")
    
    print("=" * 55 + "\n")
    return feature_matrix, track_info
