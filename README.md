# Spoopify - Spotify Acoustic Clustering

A standard machine learning pipeline that takes over 114k Spotify tracks and groups them into clusters based *only* on how they sound. We explicitly hide stuff like genre, artist name, and track name from the model to let the natural acoustic groupings emerge. Then, we visualize and explore those groupings using a custom Flask frontend!

## How to use this (Step-by-step workflow)

If you just cloned this and want to see it work, follow these exact steps:

### Step 1: Install what you need
Open your terminal in this folder and install the python packages:
```bash
pip install -r requirements.txt
```

### Step 2: Get the dataset
The dataset is too big to put on GitHub. 
1. Go to Kaggle: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
2. Download `dataset.csv`
3. Put it in the `data/` folder. So the path should look exactly like: `Spoopify/data/dataset.csv`.

### Step 3: Run the pipeline
To run everything from start to finish (cleaning data, Gaussian Mixture Modeling (GMM) clustering, generating charts), just run:
```bash
python main.py
```
*Note: Because the dataset is massive, the algorithm automatically tests values between K=6 and K=15 to find the perfect mathematically optimal "sweet spot". It enforces a minimum of 6 so we get highly granular, useful sub-genres rather than just splitting the music loosely into "Quiet" vs "Loud".*

**Want it to run faster?**
If you already know how many clusters you want (let's say 7), tell the script to skip the search and just use 7. This takes just a few seconds!
```bash
python main.py --k 7
```

### Step 4: Launch the Frontend Web App!
Once the clustering is done running, you can explore the results interactively:
```bash
python frontend/app.py
```
Open a browser and go to `http://127.0.0.1:5000`. Here, you can:
- **Search Globally & Contextually:** Search the entire dataset for a specific song/artist, OR drill down into a specific cluster and search only within that single acoustic profile.
- **Discover Similar:** Click a song to find 3 completely random tracks from the *exact same* acoustic cluster.
- **Browse by Cluster:** Use the inline dropdown menu to instantly select any of the 15 distinct acoustic clusters, then endless-scroll randomly sampled music from that specific profile.

---

## What's happening inside

The pipeline runs in 6 distinct phases (all separated out in the `src/` folder), plus a frontend app:

| File / Folder | What it does |
|---|---|
| `src/acquire.py` | Loads the CSV, drops missing values, and aggressively deduplicates by checking track names against artist names (purging 32,000+ hidden duplicates) |
| `src/features.py` | Extracts the 9 audio features we actually care about |
| `src/preprocess.py` | Normalizes the features so things like BPM don't overpower 0-to-1 features using `StandardScaler` |
| `src/choose_k.py` | Tries different cluster sizes (min K=6) and uses BIC & AIC scores to mathematically nail the sweet spot |
| `src/train.py` | Fits a Gaussian Mixture Model (GMM), assigns the labels, and translates the centroids back to human units |
| `src/analyse.py` | Makes the radar and scatter charts and automatically gives each cluster a descriptor name |
| `frontend/` | A lightweight vanilla Javascript & Flask web app to play with the clustered data |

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