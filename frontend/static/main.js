// main.js
// handles all the interactivity on the spoopify frontend
// written as plain vanilla JS, no frameworks, keeping it simple

// wait for the page to finish loading before doing anything
document.addEventListener("DOMContentLoaded", function() {

    // grab all the elements i'll be using throughout
    var navCharts   = document.getElementById("nav-charts");
    var navSearch   = document.getElementById("nav-search");
    var pageCharts  = document.getElementById("view-charts");
    var pageSearch  = document.getElementById("view-search");

    var tabSearchBtn    = document.getElementById("tab-search-btn");
    var tabClusterBtn   = document.getElementById("tab-cluster-btn");
    var panelSearch     = document.getElementById("panel-search");
    var panelCluster    = document.getElementById("panel-cluster");

    var searchInput     = document.getElementById("search-box");
    var searchResults   = document.getElementById("results-area");

    var clusterPillBox  = document.getElementById("cluster-buttons");
    var clusterResults  = document.getElementById("cluster-results-area");

    // small delay timer so we don't spam the server on every single keystroke
    var searchDelay;

    // ---- sidebar tab switching ----

    navCharts.addEventListener("click", function() {
        navCharts.classList.add("active");
        navSearch.classList.remove("active");
        pageCharts.classList.add("active");
        pageSearch.classList.remove("active");
    });

    navSearch.addEventListener("click", function() {
        navSearch.classList.add("active");
        navCharts.classList.remove("active");
        pageSearch.classList.add("active");
        pageCharts.classList.remove("active");

        // only load the cluster pills once - no point fetching them every time
        if (clusterPillBox.dataset.ready !== "true") {
            fetchAndBuildClusterPills();
        }
    });


    // ---- discover sub-tabs (search vs browse by cluster) ----

    tabSearchBtn.addEventListener("click", function() {
        tabSearchBtn.classList.add("active");
        tabClusterBtn.classList.remove("active");
        panelSearch.classList.remove("hidden");
        panelCluster.classList.add("hidden");
    });

    tabClusterBtn.addEventListener("click", function() {
        tabClusterBtn.classList.add("active");
        tabSearchBtn.classList.remove("active");
        panelCluster.classList.remove("hidden");
        panelSearch.classList.add("hidden");

        // same deal - only load once
        if (clusterPillBox.dataset.ready !== "true") {
            fetchAndBuildClusterPills();
        }
    });


    // ---- the song search bar ----

    searchInput.addEventListener("input", function() {
        var typed = searchInput.value.trim();

        // clear any pending search if the user is still typing
        clearTimeout(searchDelay);

        if (typed.length === 0) {
            searchResults.innerHTML = '<div class="empty-state">Start typing to search through the dataset.</div>';
            return;
        }

        // wait 300ms after they stop typing, then actually search
        // avoids hammering flask with requests mid-word
        searchDelay = setTimeout(function() {
            runSearch(typed);
        }, 300);
    });

    function runSearch(term) {
        searchResults.innerHTML = '<div class="empty-state">Searching...</div>';

        fetch("/api/search?q=" + encodeURIComponent(term))
            .then(function(res) { return res.json(); })
            .then(function(songList) {
                if (songList.length === 0) {
                    searchResults.innerHTML = '<div class="empty-state">Nothing found for "' + term + '" - try a different spelling?</div>';
                    return;
                }
                searchResults.innerHTML = buildTrackListHTML(songList, true);
            })
            .catch(function(err) {
                console.log("search failed:", err);
                searchResults.innerHTML = '<div class="empty-state" style="color:#e74c3c">Couldn\'t reach the server. Make sure Flask is running.</div>';
            });
    }


    // ---- similar songs feature ----
    // using event delegation here because the buttons are created dynamically
    // so i can't attach listeners to them directly when the page first loads

    searchResults.addEventListener("click", function(e) {
        if (!e.target.classList.contains("similar-btn")) return;

        var btn = e.target;
        var card = btn.closest(".track-item");
        var cluster = btn.dataset.cluster;
        var songName = btn.dataset.track;

        // toggle: if the panel is already there, just close it
        var alreadyOpen = card.querySelector(".similar-results");
        if (alreadyOpen) {
            alreadyOpen.remove();
            btn.textContent = "Discover Similar";
            return;
        }

        btn.textContent = "Loading...";

        // ask flask for 3 tracks from the same cluster, excluding the current song
        var url = "/api/cluster/" + cluster + "?limit=3&exclude=" + encodeURIComponent(songName);

        fetch(url)
            .then(function(res) { return res.json(); })
            .then(function(similar) {
                if (similar.length === 0) {
                    btn.textContent = "Nothing else here";
                    return;
                }

                // build a little list that slides in below the track card
                var block = '<div class="similar-results">';
                block += '<div class="similar-title">Tracks from the same cluster (sounds like this):</div>';

                for (var i = 0; i < similar.length; i++) {
                    var s = similar[i];
                    block += '<div class="similar-track">';
                    block += '<div class="s-title">' + s.track_name + '</div>';
                    block += '<div class="s-artist">' + s.artists + '</div>';
                    block += '</div>';
                }

                block += '</div>';
                card.insertAdjacentHTML("beforeend", block);
                btn.textContent = "Hide Similar";
            })
            .catch(function(err) {
                console.log("similar songs fetch failed:", err);
                btn.textContent = "Discover Similar";
            });
    });


    // ---- cluster browser ----

    function fetchAndBuildClusterPills() {
        fetch("/api/clusters")
            .then(function(res) { return res.json(); })
            .then(function(clusterList) {
                if (clusterList.length === 0) {
                    clusterPillBox.innerHTML = '<div class="empty-state">No clusters found in the data.</div>';
                    return;
                }

                var pillHTML = "";
                for (var i = 0; i < clusterList.length; i++) {
                    var c = clusterList[i];
                    var countLabel = c.track_count.toLocaleString() + " tracks";
                    pillHTML += '<button class="cluster-pill" data-cid="' + c.cluster_id + '">';
                    pillHTML += 'Cluster ' + c.cluster_id;
                    pillHTML += ' <span class="pill-count">(' + countLabel + ')</span>';
                    pillHTML += '</button>';
                }

                clusterPillBox.innerHTML = pillHTML;
                clusterPillBox.dataset.ready = "true";

                // add click handlers to the pills now that they exist in the DOM
                clusterPillBox.addEventListener("click", function(e) {
                    var clickedPill = e.target.closest(".cluster-pill");
                    if (!clickedPill) return;

                    // visually mark which one is selected
                    var allPills = clusterPillBox.querySelectorAll(".cluster-pill");
                    allPills.forEach(function(p) { p.classList.remove("active"); });
                    clickedPill.classList.add("active");

                    var chosenCluster = clickedPill.dataset.cid;
                    clusterResults.innerHTML = '<div class="empty-state">Fetching songs from Cluster ' + chosenCluster + '...</div>';

                    fetch("/api/cluster/" + chosenCluster + "?limit=10")
                        .then(function(r) { return r.json(); })
                        .then(function(tracks) {
                            if (tracks.length === 0) {
                                clusterResults.innerHTML = '<div class="empty-state">This cluster seems to be empty.</div>';
                                return;
                            }
                            clusterResults.innerHTML = buildTrackListHTML(tracks, false);
                        })
                        .catch(function(err) {
                            console.log("cluster fetch failed:", err);
                        });
                });
            })
            .catch(function(err) {
                console.log("couldn't get cluster list:", err);
                clusterPillBox.innerHTML = '<div class="empty-state" style="color:#e74c3c">Failed to load clusters.</div>';
            });
    }


    // ---- shared helper: builds the track card HTML ----
    // showSimilar is a boolean — true when we want the "discover similar" button

    function buildTrackListHTML(tracks, showSimilar) {
        var output = '<div class="track-list">';

        for (var i = 0; i < tracks.length; i++) {
            var t = tracks[i];

            // only show genre if it's a real value (sometimes it's "nan" from pandas)
            var genreLabel = "";
            if (t.track_genre && t.track_genre !== "nan") {
                genreLabel = "Genre in dataset: " + t.track_genre;
            }

            // strip quotes from track name so they don't break the data attribute
            var safeName = t.track_name.replace(/"/g, "");

            var similarBtn = "";
            if (showSimilar) {
                similarBtn = '<button class="similar-btn" data-cluster="' + t.cluster + '" data-track="' + safeName + '">Discover Similar</button>';
            }

            output += '<div class="track-item">';
            output += '<div class="track-top-row">';
            output += '<div class="track-info">';
            output += '<div class="title">' + t.track_name + '</div>';
            output += '<div class="artist">' + t.artists + '</div>';
            output += '</div>';
            output += '<div class="track-meta">';
            output += '<div class="cluster-badge">Cluster ' + t.cluster + '</div>';
            output += '<span class="track-genre">' + genreLabel + '</span>';
            output += '</div>';
            output += '</div>';
            output += similarBtn;
            output += '</div>';
        }

        output += '</div>';
        return output;
    }

});
