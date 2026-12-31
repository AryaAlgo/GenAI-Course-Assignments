# Assignment 18: Text Vectorization Techniques

## Overview
This submission contains a complete executed Jupyter notebook (`assignment18_text_vectorization.ipynb`) covering all 5 parts (Tasks 1–10) of Assignment 18 using `scikit-learn`, `pandas`, and `numpy` only — with no ML model training or classifiers. It reuses the cleaned 25-sample text dataset (`preprocessed_reviews.csv` and its `final_clean_text` column) from Assignment 17.

## Folder Contents
- `assignment18_text_vectorization.ipynb` — Executed Jupyter notebook solving Tasks 1–10 with full outputs, comparison tables, and conceptual explanations.
- `preprocessed_reviews.csv` — Cleaned 25-sample Product Reviews & Customer Tweets dataset from Assignment 17 (`final_clean_text` column).
- `README.md` — Assignment overview, task summary, and run instructions.

## Tasks Covered
### Part 1 — One-Hot Encoding (Text Level)
1. **Task 1 (Manual One-Hot Encoding):** Selects 5 short cleaned sentences (`REV-02`, `REV-03`, `REV-05`, `REV-09`, `REV-13`), builds a vocabulary manually with Python sets/dicts, and constructs binary one-hot vectors.
2. **Task 2 (Scikit-learn One-Hot Encoding):** Applies `CountVectorizer(binary=True)` to the same 5 sentences, displays the vocabulary and DataFrame matrix, and verifies an exact match with the manual implementation.

### Part 2 — Bag of Words (BoW)
3. **Task 3 (Bag of Words Representation):** Fits `CountVectorizer()` across all 25 documents and displays the vocabulary size and sample feature vectors (including repeated-word counts such as `keyboard = 2` in `REV-03`).
4. **Task 4 (Understanding Word Frequency):** Calculates total corpus word frequencies, identifies the top 10 most frequent and least frequent words, and explains how BoW captures frequency information.

### Part 3 — N-Grams
5. **Task 5 (Unigrams, Bigrams & Trigrams):** Compares `ngram_range=(1,1)`, `(2,2)`, and `(3,3)` across vocabulary size, sparsity, and sample feature vectors.
6. **Task 6 (Combined N-Grams):** Applies `ngram_range=(1,2)` and demonstrates how multi-word phrases (`wireless mouse`, `noise cancellation`, `customer service`) preserve local context.

### Part 4 — TF-IDF Vectorization
7. **Task 7 (TF-IDF Implementation):** Fits `TfidfVectorizer()` on the full corpus and displays the vocabulary, matrix shape, and sample TF-IDF weights.
8. **Task 8 (BoW vs TF-IDF Comparison):** Compares BoW counts against IDF and TF-IDF weights, identifies high- and low-TF-IDF words, and explains why TF-IDF down-weights common terms.

### Part 5 — Practical Insights
9. **Task 9 (Vectorizer Parameter Exploration):** Benchmarks `max_features`, `min_df`, and `max_df` across 11 settings to show how vocabulary size shrinks.
10. **Task 10 (Conceptual Questions):** Concise written answers on One-Hot vs. BoW, why N-grams increase dimensionality, when to prefer TF-IDF over BoW, and limitations of count-based vectorization.

## How to Run
```bash
pip3 install scikit-learn pandas numpy jupyter
jupyter notebook assignment18_text_vectorization.ipynb
```
