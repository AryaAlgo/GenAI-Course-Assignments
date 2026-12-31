# Assignment 15: Core Algorithms, Metrics & Model Behavior

## Overview
This submission contains a complete executed Jupyter notebook (`assignment15_core_ml_algorithms.ipynb`) covering all 5 parts (Tasks 1–8) of Assignment 15 using `scikit-learn`, `pandas`, `numpy`, and `matplotlib` only (no hyperparameter tuning, no Seaborn). Both regression and classification tasks run on the E-Commerce Customer dataset (`ecommerce_customers.csv`).

## Folder Contents
- `assignment15_core_ml_algorithms.ipynb` — Executed Jupyter notebook solving Tasks 1–8 with 4 inline Matplotlib charts, evaluation tables, and conceptual explanations.
- `ecommerce_customers.csv` — E-Commerce Customer dataset (300 records) supporting both regression (`annual_spend`) and binary classification (`is_premium`).
- `README.md` — Assignment overview, task summary, and run instructions.

## Tasks Covered
### Part 1 & 2 — Regression Algorithm & Metrics
1. **Task 1 (Linear Regression):** Trains `LinearRegression` to predict `annual_spend` on an 80/20 split and plots Actual vs Predicted values with an ideal fit reference line.
2. **Task 2 (Regression Metrics):** Calculates and interprets MAE, MSE, and RMSE on test predictions.

### Part 3 & 4 — Classification Algorithms & Metrics
3. **Task 3 (Logistic Regression):** Predicts `is_premium` (`0` = Standard, `1` = Premium) using a scaled `LogisticRegression` pipeline on an 80/20 stratified split.
4. **Task 4 (Naive Bayes):** Trains `GaussianNB` on the same split and compares accuracy directly against Logistic Regression.
5. **Task 5 (K-Nearest Neighbors):** Evaluates KNN across 8 values of `k` (`1, 3, 5, 7, 9, 11, 15, 21`), plots Accuracy vs `k`, and selects the best-performing `k`.
6. **Task 6 (Classification Metrics):** Computes Accuracy, Precision, Recall, F1-score, full `classification_report`, and side-by-side Confusion Matrices for Logistic Regression, Naive Bayes, and KNN.

### Part 5 — Model Behavior & Conceptual Analysis
7. **Task 7 (Overfitting & Underfitting):** Compares very complex (`k=1`, overfitting), balanced, and very simple (`k=180`, underfitting) KNN models across training vs. testing accuracy with a complexity curve plot and explanation.
8. **Task 8 (Bias & Variance):** Structured conceptual answers explaining bias, variance, their link to underfitting/overfitting, and practical ways to reduce overfitting.

## How to Run
```bash
pip3 install scikit-learn pandas numpy matplotlib jupyter
jupyter notebook assignment15_core_ml_algorithms.ipynb
```
