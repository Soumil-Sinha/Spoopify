"""
acquire.py - handles loading the Spotify dataset from csv
and doing basic cleanup (removing nulls, dropping duplicates, etc.)

I'm reading the kaggle dataset here and making sure there are no
missing values in the audio columns we actually need for clustering.
"""

import sys
import pandas as pd


# these are the audio features that we'll eventually use for kmeans
# keeping this list here so acquire and features modules stay consistent
AUDIO_COLUMNS = [
    "danceability", "energy", "valence",
    "acousticness", "tempo", "loudness",
    "speechiness", "instrumentalness", "liveness",
]


def load_and_clean(filepath="data/dataset.csv"):
    """
    Reads the csv file, prints out some basic info about it,
    then removes rows with missing audio features and any
    duplicate track ids.
    
    Returns the cleaned up dataframe.
    """
    
    # try reading the file, give a helpful error if its not there
    try:
        raw_data = pd.read_csv(filepath, low_memory=False)
    except FileNotFoundError:
        print(f"\nCouldn't find the dataset at '{filepath}'.")
        print("You need to download it from kaggle and put it there:")
        print("  https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset")
        sys.exit(1)
    
    total_before = len(raw_data)
    
    # print some useful info about what we loaded
    print("\n" + "=" * 55)
    print("  PHASE 1: Loading and Cleaning Data")
    print("=" * 55)
    print(f"  Rows loaded: {total_before:,}")
    print(f"  Number of columns: {raw_data.shape[1]}")
    print(f"  Column names: {list(raw_data.columns)}")
    
    # show quick stats for the audio columns
    print("\n  Quick look at audio feature ranges:")
    summary = raw_data[AUDIO_COLUMNS].describe()
    print(summary.to_string())

    # get rid of rows where any of the audio features are missing
    # we cant cluster incomplete data points
    raw_data = raw_data.dropna(subset=AUDIO_COLUMNS)
    after_dropping_nulls = len(raw_data)
    removed_nulls = total_before - after_dropping_nulls
    print(f"\n  Removed {removed_nulls:,} rows that had missing audio values")

    # also remove duplicate track ids if that column exists
    # some tracks appear multiple times in different playlists
    if "track_id" in raw_data.columns:
        raw_data = raw_data.drop_duplicates(subset="track_id", keep="first")
        after_dedup = len(raw_data)
        removed_dupes = after_dropping_nulls - after_dedup
        print(f"  Removed {removed_dupes:,} duplicate track entries")
    else:
        after_dedup = after_dropping_nulls
        print("  Warning: no 'track_id' column found, skipping dedup")
    
    print(f"\n  Clean dataset size: {after_dedup:,} rows")
    print("=" * 55 + "\n")
    
    # reset the index since we dropped rows
    raw_data = raw_data.reset_index(drop=True)
    return raw_data
