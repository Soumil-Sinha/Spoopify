# Project Pitch: "Spoopify" - Genre-Blind Acoustic Clustering & Discovery

## The Problem
When we search for music or listen to algorithmic playlists, we are heavily boxed in by human-constructed labels: **Genres**. 

If a track is labeled "Country," it gets grouped with other "Country" tracks. If it's labeled "Hip-Hop," it stays in the hip-hop sphere. But musically and acoustically, a modern pop-country song might actually share more DNA with an upbeat EDM track (in terms of tempo, energy, and electronic instruments) than it does with a 1970s acoustic country ballad. 

By relying on subjective genre labels and artist names, we miss out on discovering songs that naturally *sound* similar but exist in completely different commercial categories.

## The Solution: Spoopify
**Spoopify** is an unsupervised machine learning pipeline and interactive web app that completely ignores human labels. It takes a massive dataset of over 100,000 Spotify tracks and groups them together using **only cold, hard acoustic data**. 

Before it even looks at the data, the system deliberately throws away the Track Name, the Artist Name, and the Genre. It forces the algorithm to listen "blindly" to 9 continuous acoustic signals:
1.  **Danceability**
2.  **Energy**
3.  **Valence** (Musical Positivity)
4.  **Tempo** (BPM)
5.  **Acousticness**
6.  **Loudness**
7.  **Speechiness**
8.  **Instrumentalness**
9.  **Liveness**

## How it Works
1.  **Data Ingestion & Cleaning:** The backend grabs the raw data, strips out missing entries, isolates the 9 specific acoustic columns, and runs an aggressive deep-deduplication check against `track_name` and `artist` pairs (removing over 32,000 hidden duplicate submissions).
2.  **Standardization:** Because tempo can be measured at 180 BPM and acousticness is a metric from 0 to 1, the program standardizes the scales using an optimal `StandardScaler` so no single feature overpowers the others in Euclidean space.
3.  **Automated K-Selection:** The program tests a range of cluster sizes (enforcing a minimum of K=6 to ensure high granularity) and uses **BIC (Bayesian Information Criterion)** and **AIC (Akaike Information Criterion)** to mathematically calculate the most natural, distinct number of groups.
4.  **Gaussian Mixture Modeling (GMM):** Instead of assuming perfectly spherical clusters like K-Means, the algorithm uses advanced Gaussian probability models to seamlessly separate tracks into distinct sonic acoustic profiles.
5.  **Acoustic Profiling:** The program reverse-engineers the mathematical centers of these groups to understand what they "sound" like, and exports radar charts showing the distinct "fingerprint" of each cluster.
6.  **Interactive Frontend Discovery Engine:** A custom-built, lightweight web app (created in Flask and Vanilla JS) sits on top of the results. Users can contextually search the database globally or across 15 specific acoustic clusters via an inline dropdown UI, see the assigned cluster for any given song, and click "Discover Similar" to actively discover cross-genre tracks that share the exact same acoustic profiling. 

## Why it Matters
By performing genre-blind clustering, Spoopify proves that music can (and should) be categorized by its raw sonic anatomy rather than its marketing label. It's a foundational tool for building better transition-based DJ playlists, discovering cross-genre artists, and proving that the lines between different types of music are a lot blurrier than the industry suggests.
