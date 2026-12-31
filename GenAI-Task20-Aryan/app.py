"""Streamlit UI for Content-Based Movie Recommendation System (Assignment 20)."""

import streamlit as st
from recommender import (
    build_similarity_model,
    load_dataset,
    preprocess_movies,
    recommend,
)

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="centered")


@st.cache_resource
def initialize_engine():
    raw_df = load_dataset()
    clean_df = preprocess_movies(raw_df)
    _, _, sim_matrix = build_similarity_model(clean_df)
    return clean_df, sim_matrix


df, similarity_matrix = initialize_engine()

st.title("🎬 Content-Based Movie Recommendation System")
st.write(
    "Select a movie below to find similar titles using **TF-IDF vectorization** "
    "and **Cosine Similarity**."
)

movie_titles = sorted(df["title"].tolist())
selected_movie = st.selectbox("Choose a movie:", movie_titles)
top_n = st.slider("Number of recommendations:", min_value=3, max_value=10, value=5)

if st.button("Recommend Movies"):
    recs_df = recommend(selected_movie, df, similarity_matrix, top_n=top_n)
    st.success(f"Top {top_n} movies similar to **{selected_movie}**:")

    st.dataframe(
        recs_df[["Title", "Genres", "Director", "Year", "Rating", "Similarity"]],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Details")
    for idx, row in recs_df.iterrows():
        st.markdown(
            f"**{idx + 1}. {row['Title']} ({row['Year']})** — "
            f"*{row['Genres']}* | Rating: `{row['Rating']}` | Similarity: `{row['Similarity']:.2f}`"
        )
        st.caption(row["Overview"])

st.divider()
st.caption(
    "Dataset reference: TMDB 5000 Movie Dataset "
    "(https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)"
)
