# Assignment 20: Content-Based Movie Recommendation System (Streamlit + Render)

## Live Deployed App
- **Deployed Render URL:** `https://<your-app-name>.onrender.com` *(update this line after completing Render deployment in Task 8)*

## Dataset Used
- **Dataset Name:** TMDB 5000 Movie Dataset (curated 60-movie CSV subset in `movies.csv` following the TMDB schema for fast, lightweight deployment)
- **Kaggle Link:** https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
- **Identifier Column:** `title`
- **Text Feature Columns:** `genres`, `overview`, `keywords`, `director`

## Project Structure
```text
GenAI-Task20-Aryan/
├── app.py                                   # Streamlit web application (Task 6)
├── recommender.py                           # Reusable preprocessing, TF-IDF & recommendation engine
├── assignment20_recommendation_system.ipynb # Step-by-step executed notebook (Tasks 1–5)
├── movies.csv                               # Movie metadata dataset
├── requirements.txt                         # Python dependencies for local & Render deployment
├── .gitignore                               # Git ignore rules
└── README.md                                # Documentation & deployment guide
```

## How It Works
1. **Preprocessing (`Task 1 & 2`):** Replaces missing text values with `""`, combines `genres`, `overview`, `keywords`, and `director`, converts text to lowercase, strips punctuation/special characters, and removes English stopwords into `clean_text`.
2. **Vectorization (`Task 3`):** Transforms `clean_text` with `TfidfVectorizer(max_features=2000, ngram_range=(1, 2))`.
3. **Similarity (`Task 4`):** Computes an $N \times N$ pairwise **Cosine Similarity** matrix across all movies.
4. **Recommendations (`Task 5`):** `recommend(item_name, top_n=5)` locates the movie index, sorts similarity scores descending, excludes the query movie itself, and returns the top-N matches.
5. **Web UI (`Task 6`):** Streamlit app with a movie dropdown, recommendation count slider, and `"Recommend Movies"` button.

## Run Locally
```bash
pip3 install -r requirements.txt
streamlit run app.py
```

## Git & GitHub Setup (Task 7)
```bash
cd GenAI-Task20-Aryan
git init
git add .
git commit -m "Add content-based movie recommendation system"
git branch -M main
git remote add origin https://github.com/AryaAlgo/movie-recommendation-system.git
git push -u origin main
```

## Deploy on Render (Task 8 & Task 9)
1. Sign in to [Render](https://render.com) and click **New + -> Web Service**.
2. Connect your GitHub account and select your repository.
   - *(If pushing inside `GenAI-Course-Assignments`, set **Root Directory** to `GenAI-Task20-Aryan`.)*
3. Configure the service:
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
   - **Instance Type:** `Free`
4. Click **Create Web Service**, wait for the build to go **Live**, open the `.onrender.com` URL, test recommendations across multiple movies, and paste the live URL at the top of this `README.md`.
