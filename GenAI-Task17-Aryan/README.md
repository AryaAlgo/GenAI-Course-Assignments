# Assignment 17: Text Cleaning, Preprocessing & NLP Pipeline

## Overview
This submission contains a complete executed Jupyter notebook (`assignment17_nlp_preprocessing.ipynb`) covering all 3 parts (Tasks 1–10) of Assignment 17 using Python, Pandas, NLTK, spaCy, and Regular Expressions (`re`) only — with no vectorization and no ML model training.

## Dataset Used
- **Dataset Source:** Custom-created 25-sample Product Reviews & Customer Tweets text dataset (`product_reviews_dataset.csv`), created per the assignment guideline (*"create your own small text dataset (20–30 text samples)"*).
- **Text Noise Covered:** Mixed casing, punctuation, numbers, extra whitespace, URLs, email addresses, HTML tags, emojis & special symbols, `@mentions`, `#hashtags`, contractions, repeated characters (`soooo`, `amaaaazing`), and informal slang (`u`, `gr8`, `thx`, `pls`, `omg`, `btw`, `idk`, `ur`, `luv`, `awsm`, `b4`).

## Folder Contents
- `assignment17_nlp_preprocessing.ipynb` — Executed Jupyter notebook solving Tasks 1–10 with side-by-side comparisons and conceptual observations.
- `product_reviews_dataset.csv` — Raw 25-sample text dataset.
- `preprocessed_reviews.csv` — Output CSV storing raw text alongside `clean_text_basic`, `clean_text_advanced`, `text_no_stopwords`, and `final_clean_text`.
- `README.md` — Assignment overview, dataset source, task breakdown, and run instructions.

## Tasks Covered
### Part 1 — NLP Pipeline & Basic Text Cleaning
1. **Task 1 (Understanding Raw Text Data):** Loads the CSV in Pandas, prints the first 5 samples and text lengths (characters & words), and audits raw-text issues.
2. **Task 2 (Basic Text Cleaning):** Applies lowercasing, contraction expansion, punctuation removal, digit removal, and whitespace normalization into `clean_text_basic`, with a side-by-side comparison against raw text.

### Part 2 — Advanced Text Cleaning
3. **Task 3 (Removing Noise):** Removes HTML tags, URLs, email addresses, `@mentions`, `#` symbols, emojis/special characters, and Unicode accents into `clean_text_advanced`.
4. **Task 4 (Handling Stopwords):** Loads English stopwords via NLTK/spaCy and removes them from `clean_text_advanced` into `text_no_stopwords`.
5. **Task 5 (Repeated Characters & Slang — Optional):** Normalizes elongated words (`soooo good` -> `so good`) and expands slang via a custom dictionary (`u` -> `you`, `gr8` -> `great`, etc.).

### Part 3 — Basic Text Preprocessing in NLP
6. **Task 6 (Tokenization):** Performs sentence tokenization and word tokenization using spaCy and displays outputs for 4 text samples.
7. **Task 7 (Stemming):** Applies NLTK's `PorterStemmer` and `SnowballStemmer` and compares original vs. stemmed words.
8. **Task 8 (Lemmatization):** Applies WordNet/spaCy lemmatization and compares stemming vs. lemmatization side by side.
9. **Task 9 (Final NLP Pipeline Creation):** Combines lowercasing, noise removal, tokenization, stopword removal, and lemmatization into a single `nlp_preprocess(text)` function and saves results to `final_clean_text`.
10. **Task 10 (Observations & Insights):** Summarizes basic vs. advanced cleaning, why lemmatization is preferred over stemming, and why preprocessing matters for NLP models.

## How to Run
```bash
pip3 install pandas nltk spacy jupyter
# Optional: download NLTK WordNet & stopwords corpora on your machine
python3 -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
jupyter notebook assignment17_nlp_preprocessing.ipynb
```
