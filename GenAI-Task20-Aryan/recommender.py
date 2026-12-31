"""Content-based Movie Recommendation Engine (Python, Pandas, scikit-learn only)."""

from pathlib import Path
import re
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path(__file__).resolve().parent / "movies.csv"


def load_dataset(csv_path=DATA_PATH):
    """Load the movie dataset CSV into a Pandas DataFrame."""
    return pd.read_csv(csv_path)


def clean_text_value(text):
    """Lowercase text, strip punctuation/special characters, and remove English stopwords."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [word for word in text.split() if word not in ENGLISH_STOP_WORDS and len(word) > 1]
    return " ".join(tokens)


def preprocess_movies(df):
    """Handle missing text values and create the combined clean_text column."""
    df = df.copy()
    text_columns = ["genres", "overview", "keywords", "director"]
    for col in text_columns:
        df[col] = df[col].fillna("")

    # Combine key metadata columns into one rich text representation
    combined_raw = (
        df["genres"] + " " + df["genres"] + " "
        + df["overview"] + " "
        + df["keywords"] + " "
        + df["director"]
    )
    df["clean_text"] = combined_raw.apply(clean_text_value)
    return df


def build_similarity_model(df, max_features=2000, ngram_range=(1, 2)):
    """Vectorize clean_text with TF-IDF and compute pairwise cosine similarity."""
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
    )
    tfidf_matrix = vectorizer.fit_transform(df["clean_text"])
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return vectorizer, tfidf_matrix, similarity_matrix


def recommend(item_name, df, similarity_matrix, top_n=5):
    """Return top_n most similar movies to item_name using cosine similarity."""
    matches = df.index[df["title"].str.lower() == str(item_name).strip().lower()].tolist()
    if not matches:
        raise ValueError(f"Item '{item_name}' not found in dataset.")

    idx = matches[0]
    sim_scores = list(enumerate(similarity_matrix[idx]))
    # Sort descending by similarity score and exclude the item itself
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    top_matches = [pair for pair in sim_scores if pair[0] != idx][:top_n]

    results = []
    for rec_idx, score in top_matches:
        row = df.iloc[rec_idx]
        results.append({
            "Title": row["title"],
            "Genres": row["genres"],
            "Director": row["director"],
            "Year": int(row["release_year"]),
            "Rating": float(row["rating"]),
            "Similarity": round(float(score), 4),
            "Overview": row["overview"] if row["overview"] else "Overview unavailable.",
        })
    return pd.DataFrame(results)
