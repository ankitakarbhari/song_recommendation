from fastapi import FastAPI
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Initialize FastAPI
# -----------------------------
app = FastAPI(title="Song Recommendation API")

# -----------------------------
# Load dataset safely
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "songs.csv")

df = pd.read_csv(CSV_PATH)
df = df.fillna("")

# -----------------------------
# Normalize column names
# -----------------------------
df = df.rename(columns={
    "track_name": "song",
    "title": "song",
    "artist_name": "artist",
    "url": "link"
})

# Ensure required columns exist
for col in ["song", "artist", "link"]:
    if col not in df.columns:
        df[col] = ""

# -----------------------------
# Combine FEATURES (artist + song + link)
# -----------------------------
df["combined_features"] = (
    df["song"] + " " +
    df["artist"] + " " +
    df["link"]
)

# -----------------------------
# TF-IDF Vectorization (Memory Safe)
# -----------------------------
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)
tfidf_matrix = tfidf.fit_transform(df["combined_features"])

# -----------------------------
# Recommendation Logic (On-Demand)
# -----------------------------
def recommend_songs(song_name, top_n=5):
    if song_name not in df["song"].values:
        return []

    idx = df[df["song"] == song_name].index[0]

    similarity_scores = cosine_similarity(
        tfidf_matrix[idx], tfidf_matrix
    ).flatten()

    similar_indices = similarity_scores.argsort()[::-1][1:top_n+1]

    return df.loc[similar_indices, ["song", "artist", "link"]].to_dict(orient="records")

# -----------------------------
# API Endpoint
# -----------------------------
@app.get("/recommend")
def get_recommendations(song: str, limit: int = 5):
    recommendations = recommend_songs(song, limit)

    if not recommendations:
        return {
            "error": "Song not found",
            "message": "Please check the song name"
        }

    return {
        "selected_song": song,
        "recommended_songs": recommendations
    }
