# Spoopify - Spotify Acoustic Clustering

A standard machine learning pipeline that takes ~600k Spotify tracks and groups them into clusters based *only* on how they sound. We explicitly hide stuff like genre, artist name, and track name from the model to see what natural acoustic groupings emerge.

## How to use this (Step-by-step workflow)

If you just cloned this and want to see it work, follow these exact steps:

### Step 1: Install what you need
Open your terminal in this folder and install the python packages:
```bash
pip install -r requirements.txt
```

### Step 2: Get the dataset
The dataset is too big to put on GitHub. 
1. Go to kaggle: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
2. Download `dataset.csv`
3. Put it in the `data/` folder. So the path should look exactly like: `Spoopify/data/dataset.csv`.

### Step 3: Run the pipeline
To run everything from start to finish, just run:
```bash
python main.py
```
*Note: Because the dataset has over a hundred thousand tracks, it might take a couple minutes to calculate the "elbow bend" to find the perfect number of clusters.*

**Want it to run faster?**
If you already know how many clusters you want (let's say 7), tell the script to skip the search and just use 7. This takes less than 10 seconds:
```bash
python main.py --k 7
```

### Step 4: Check your results
Once the script finishes, look in the `outputs/` folder. You will find:
1. `clustered_tracks.csv` - Your exact original data, but with a brand new `cluster` column added at the end.
2. `pca_scatter.png` - A 2D scatter plot showing all the songs grouped together.
3. `radar_chart.png` - A spider chart showing exactly *why* a cluster was formed (e.g. Cluster 2 has really high energy and tempo).
4. `elbow_silhouette.png` - Only generated if you let the script search for K. Shows the math behind why it picked the number of clusters it did.

---

## What's happening inside

The pipeline runs in 6 distinct phases (all separated out in the `src/` folder):

| File | What it does |
|---|---|
| `acquire.py` | Loads the CSV, drops missing values, gets rid of duplicate track IDs |
| `features.py` | Extracts the 9 audio features we actually care about |
| `preprocess.py` | Normalizes the features so things like BPM don't overpower 0-to-1 features |
| `choose_k.py` | Tries different cluster sizes (K=2 through 15) to find the sweet spot |
| `train.py` | Fits KMeans, assigns the labels, and translates the centroids back to human units |
| `analyse.py` | Makes the charts and tries to automatically give each cluster a name |

## The Features We Used
- `danceability`
- `energy`
- `valence`
- `acousticness`
- `tempo`
- `loudness`
- `speechiness`
- `instrumentalness`
- `liveness`