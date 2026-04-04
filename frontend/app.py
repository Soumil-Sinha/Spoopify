# app.py
# small flask server that sits between the browser and our big clustered CSV file
# the main reason i'm doing it this way is that the CSV is like 16MB and searching
# through it on every keystroke in pure JS would completely freeze the browser tab

import os
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_from_directory

base_dir = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, 
            template_folder=os.path.join(base_dir, 'templates'),
            static_folder=os.path.join(base_dir, 'static'))

csv_file  = os.path.join(base_dir, "..", "outputs", "clustered_tracks.csv")

# load the data once at startup rather than every request
# this way searching feels instant instead of taking 2-3 seconds each time
print("reading in the track data, hang on...")
try:
    needed_cols = ["track_name", "artists", "track_genre", "cluster"]
    song_data = pd.read_csv(csv_file, usecols=needed_cols).dropna()
    song_data["cluster"] = song_data["cluster"].astype(int)
    print(f"ok we got {len(song_data):,} tracks loaded up")
except FileNotFoundError:
    print("couldn't find the CSV - have you run main.py yet?")
    song_data = pd.DataFrame()
except Exception as oops:
    print(f"something went wrong loading the data: {oops}")
    song_data = pd.DataFrame()


@app.route("/")
def homepage():
    # just renders the one html page we have
    return render_template("index.html")


@app.route("/api/search")
def do_search():
    # grab whatever the user typed in the search box
    search_term = request.args.get("q", "").strip().lower()
    cluster_filter = request.args.get("cluster", "")

    # return nothing if the query is blank or data didn't load
    if not search_term or song_data.empty:
        return jsonify([])

    # check both the song name and artist name columns
    by_name   = song_data["track_name"].str.lower().str.contains(search_term, na=False)
    by_artist = song_data["artists"].str.lower().str.contains(search_term, na=False)

    matches = song_data[by_name | by_artist]
    
    if cluster_filter != "":
        matches = matches[matches["cluster"] == int(cluster_filter)]

    # limit to 50 results so we don't send a huge JSON blob back
    matches = matches.head(50)
    return jsonify(matches.to_dict(orient="records"))


@app.route("/api/cluster/<int:cid>")
def get_cluster_songs(cid):
    # how many songs to return (default 10, can be overridden with ?limit=N)
    how_many = int(request.args.get("limit", 10))

    # if the user just clicked "discover similar" we want to skip the song
    # they're already looking at, otherwise it's a bit pointless to show it
    skip_track = request.args.get("exclude", "").strip().lower()

    if song_data.empty:
        return jsonify([])

    # filter down to just this cluster
    this_cluster = song_data[song_data["cluster"] == cid].copy()

    if skip_track:
        # remove the song we're supposed to exclude
        not_this_one = ~this_cluster["track_name"].str.lower().str.contains(skip_track, na=False)
        this_cluster = this_cluster[not_this_one]

    if this_cluster.empty:
        return jsonify([])

    # pick random songs up to the limit
    n = min(how_many, len(this_cluster))
    picked = this_cluster.sample(n)
    return jsonify(picked.to_dict(orient="records"))


@app.route("/api/clusters")
def list_all_clusters():
    # returns a simple list of cluster IDs + how many tracks are in each
    # the frontend uses this to build the "browse by cluster" buttons
    if song_data.empty:
        return jsonify([])

    counts = song_data["cluster"].value_counts().sort_index().reset_index()
    counts.columns = ["cluster_id", "track_count"]
    return jsonify(counts.to_dict(orient="records"))


@app.route("/outputs/<path:fname>")
def get_output_file(fname):
    # this lets the browser load the PNG charts directly from the outputs folder
    out_folder = os.path.join(base_dir, "..", "outputs")
    return send_from_directory(out_folder, fname)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
