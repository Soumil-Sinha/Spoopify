"""
main.py - runs the entire clustering pipeline end to end

This script ties all the phases together:
  1. Load and clean the spotify dataset
  2. Pick out the audio features we want
  3. Scale everything so distance calculations are fair
  4. Figure out the best number of clusters (or use --k to skip this)
  5. Actually run KMeans
  6. Analyze and visualize the results

Usage examples:
    python main.py                     # auto-selects K
    python main.py --k 8               # use K=8, skip the search
    python main.py --data my_file.csv  # different csv path
    python main.py --sample 100000     # subsample for faster K search
"""

import argparse
import time

from src.acquire    import load_and_clean
from src.features   import pick_features
from src.preprocess import DataScaler
from src.choose_k   import evaluate_k_range
from src.train      import run_kmeans
from src.analyse    import generate_analysis


def setup_arguments():
    """Define the command line arguments."""
    
    parser = argparse.ArgumentParser(
        description="Spoopify: genre-blind Spotify acoustic clustering"
    )
    parser.add_argument(
        "--data", default="data/dataset.csv",
        help="Path to the spotify CSV file (default: data/dataset.csv)"
    )
    parser.add_argument(
        "--k", type=int, default=None,
        help="Set K manually instead of searching for it"
    )
    parser.add_argument(
        "--sample", type=int, default=None,
        help="Use N random rows for K selection (full data for final training)"
    )
    return parser.parse_args()


def main():
    args = setup_arguments()
    start_time = time.perf_counter()
    
    print("\n" + "=" * 55)
    print("  SPOOPIFY - Spotify Acoustic Clustering Pipeline")
    print("=" * 55)
    
    # phase 1: load the data
    tracks = load_and_clean(args.data)
    
    # phase 2: pull out just the audio features
    features, track_info = pick_features(tracks)
    
    # phase 3: scale everything
    scaler = DataScaler(num_pca_dims=2)
    scaled = scaler.scale_data(features)
    
    # phase 4: find the best K (or use the one provided)
    if args.k is not None:
        chosen_k = args.k
        print(f"\n  Using K={chosen_k} (provided via --k flag, skipping search)\n")
    else:
        # optionally subsample for faster K search on huge datasets
        if args.sample and args.sample < len(scaled):
            import numpy as np
            rng = np.random.default_rng(42)
            subsample_idx = rng.choice(len(scaled), size=args.sample, replace=False)
            data_for_k_search = scaled[subsample_idx]
            print(f"\n  Using {args.sample:,} row subsample for K selection\n")
        else:
            data_for_k_search = scaled
        
        # enforce a minimum of 6 clusters so we get useful sub-genres
        chosen_k = evaluate_k_range(data_for_k_search, min_k=6)
    
    # phase 5: train the actual model
    tracks = run_kmeans(tracks, scaled, scaler, chosen_k)
    
    # phase 6: visualize and interpret
    generate_analysis(tracks, scaled, scaler, chosen_k)
    
    # done!
    elapsed = time.perf_counter() - start_time
    print("\n" + "=" * 55)
    print(f"  Pipeline finished in {elapsed:.1f} seconds")
    print(f"  Check the outputs/ folder for results")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
