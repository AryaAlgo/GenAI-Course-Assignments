# Assignment 16: SVM, Trees, Ensembles & Validation

## Overview
This submission contains a complete executed Jupyter notebook (`assignment16_svm_trees_ensembles.ipynb`) covering all 3 parts (Tasks 1–6) of Assignment 16 using `scikit-learn`, `pandas`, `numpy`, `matplotlib`, and `seaborn` only (no deep learning).

## Dataset Used
- **Dataset Name:** Breast Cancer Wisconsin (Diagnostic) Data Set
- **Kaggle Link:** https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data
- **Local File:** `breast_cancer_wisconsin.csv` (569 samples, 30 numerical diagnostic features, binary classification target `diagnosis`: `0` = Malignant, `1` = Benign)

## Folder Contents
- `assignment16_svm_trees_ensembles.ipynb` — Executed Jupyter notebook solving Tasks 1–6 with 4 inline Matplotlib/Seaborn visualizations, evaluation tables, and conceptual explanations.
- `breast_cancer_wisconsin.csv` — Local CSV copy of the Kaggle Breast Cancer Wisconsin (Diagnostic) dataset so the notebook runs offline out of the box.
- `README.md` — Assignment overview, dataset reference, task summary, and run instructions.

## Tasks Covered
### Part 1 — Advanced Supervised Algorithms
1. **Task 1 (Support Vector Machine):** Trains scaled `SVC` models with `linear` and `rbf` kernels on an 80/20 stratified split and compares accuracy.
2. **Task 2 (Decision Tree Algorithm):** Visualizes a depth-limited tree (`max_depth=3`) and compares low `max_depth` (underfitting) vs. high/unlimited `max_depth` (overfitting) across train and test accuracy.

### Part 2 — Model Validation & Cross-Validation
3. **Task 3 (Train vs Validation vs Test Split):** Splits data into 60% train / 20% validation / 20% test, tunes `C` for RBF `SVC` on the validation set, and evaluates the chosen model on the untouched test set.
4. **Task 4 (Cross-Validation):** Runs 5-Fold Cross-Validation (`KFold(n_splits=5)`), reports average accuracy and standard deviation, and compares against the single train-test split.

### Part 3 — Ensemble Learning
5. **Task 5 (Bagging vs Boosting):** Explains Bagging vs. Boosting conceptually, trains `BaggingClassifier` and `AdaBoostClassifier`, and compares their performance.
6. **Task 6 (Random Forest):** Trains `RandomForestClassifier`, compares performance against a single Decision Tree and Bagging Classifier, and ranks/visualizes feature importances.

## How to Run
```bash
pip3 install scikit-learn pandas numpy matplotlib seaborn jupyter
jupyter notebook assignment16_svm_trees_ensembles.ipynb
```
