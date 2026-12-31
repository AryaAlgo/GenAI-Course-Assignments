# Assignment 19: Word2Vec Text Embeddings

## Overview
This submission contains a complete Jupyter notebook (`assignment19_word2vec.ipynb`) covering all 4 parts (Tasks 1–10) of Assignment 19 using **Gensim**, **spaCy**, **Pandas**, and **NumPy** (plus Matplotlib for optional 2D PCA visualization), with no deep learning frameworks.

## Dataset Used
- **File:** `word2vec_corpus.csv` (46 documents / 76 sentences)
- **Content:** Combines our e-commerce product reviews corpus from earlier NLP assignments with structured royalty/gender semantic sentences so both domain relationships (`mouse`/`keyboard`, `delivery`/`shipping`) and the classic `king - man + woman ≈ queen` analogy can be trained and tested directly on custom embeddings.

## Folder Contents
- `assignment19_word2vec.ipynb` — Complete notebook covering Tasks 1–10 (conceptual explanations, architecture diagram, preprocessing, Gensim CBOW & Skip-Gram training, vector operations, optional 2D PCA visualization, and limitations).
- `word2vec_corpus.csv` — 76-sentence text corpus ready for Word2Vec training.
- `README.md` — Assignment overview, task breakdown, and run instructions.

## Tasks Covered
### Part 1 & Part 2 — Conceptual Foundations
1. **Task 1 (Word Embeddings):** Explains dense embeddings, why One-Hot Encoding and BoW fail to capture semantics, and how embeddings resolve sparsity and similarity.
2. **Task 2 (Word2Vec Overview):** Covers Word2Vec, the Distributional Hypothesis (predicting words from context), and definitions of Vocabulary, Context Window, and Embedding Dimension.
3. **Task 3 (CBOW vs Skip-Gram):** Explains both architectures with concrete examples and when to use each.
4. **Task 4 (Neural Network Intuition):** Breaks down input one-hot vectors, the hidden embedding layer, output Softmax/Negative Sampling, how weights become embeddings, and an ASCII architecture diagram.

### Part 3 — Training Word2Vec on Custom Data
5. **Task 5 (Prepare Text):** Cleans and tokenizes the 76-sentence corpus into a list of word lists using spaCy.
6. **Task 6 (CBOW Model):** Trains Gensim `Word2Vec(vector_size=100, window=5, min_count=1, sg=0)` and prints vocabulary size and a sample word vector.
7. **Task 7 (Skip-Gram Model):** Trains Gensim `Word2Vec(..., sg=1)` and compares training time and top-5 similar words against CBOW.
8. **Task 8 (Similarity & Vector Operations):** Runs `most_similar()`, `king - man + woman ≈ queen`, additional domain analogies, pairwise `similarity()`, `doesnt_match()`, `n_similarity()`, and model save/load.

### Part 4 — Evaluation & Insights
9. **Task 9 (2D Visualization — Optional):** Projects 100D embeddings to 2D via pure NumPy SVD PCA and plots semantic clusters in Matplotlib.
10. **Task 10 (Observations & Limitations):** Summarizes CBOW vs. Skip-Gram in practice, Word2Vec vs. TF-IDF, static embedding & OOV limitations, and why contextualized models (Transformers) matter.

## How to Run Locally (Recommended to Render Gensim Outputs)
```bash
pip3 install gensim spacy pandas numpy matplotlib jupyter
jupyter nbconvert --to notebook --execute --inplace assignment19_word2vec.ipynb
# Or open interactively:
jupyter notebook assignment19_word2vec.ipynb
```
