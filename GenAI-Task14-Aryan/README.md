# Assignment 14: Feature Engineering, Encoding, Scaling & Pipelines

## Overview
This submission contains a complete executed Jupyter notebook (`assignment14_feature_engineering_pipelines.ipynb`) covering all 4 parts (Tasks 1–9) of Assignment 14 using `scikit-learn`, `pandas`, and `numpy` only. It builds on the E-Commerce Customer dataset (`ecommerce_customers.csv`) from Assignment 13, predicting `annual_spend` (regression) through a reusable end-to-end Scikit-learn Pipeline without hyperparameter tuning or deep learning.

## Folder Contents
- `assignment14_feature_engineering_pipelines.ipynb` — Executed Jupyter notebook solving Tasks 1–9 with full outputs and conceptual answers.
- `ecommerce_customers.csv` — E-Commerce Customer dataset (250 records with numerical, categorical, date, text, and regression target columns).
- `README.md` — Assignment overview, task summary, and run instructions.

## Tasks Covered
### Part 1 — Feature Engineering
1. **Task 1 (Creating New Features):** Engineers `annual_engagement_minutes`, `income_per_order`, `age_group`, and `income_category` from predictor columns.
2. **Task 2 (Handling Date & Text Features):** Extracts `signup_year`, `signup_month`, and `signup_day` from `signup_date`, plus `feedback_length` and `feedback_word_count` from `customer_feedback`.

### Part 2 — Feature Encoding
3. **Task 3 (One-Hot Encoding):** Identifies categorical features and transforms them with `pd.get_dummies()`.
4. **Task 4 (ColumnTransformer):** Separates numerical and categorical columns and applies `OneHotEncoder` to categoricals while passing numericals through unchanged.

### Part 3 — Feature Scaling
5. **Task 5 (Standardization):** Applies `StandardScaler` to numerical features and verifies `mean ~ 0` and `std ~ 1`.
6. **Task 6 (Normalization):** Applies `MinMaxScaler` to scale numerical features into `[0, 1]` and compares outputs side-by-side with `StandardScaler`.

### Part 4 — Building ML Pipeline
7. **Task 7 (Preprocessing Pipeline):** Builds dedicated numerical (`SimpleImputer` + `StandardScaler`) and categorical (`SimpleImputer` + `OneHotEncoder`) pipelines combined in a `ColumnTransformer`.
8. **Task 8 (Full Scikit-learn Pipeline):** Chains the preprocessing `ColumnTransformer` with `LinearRegression`, splits train/test (`80/20`), fits on training data, and evaluates test predictions without tuning hyperparameters.
9. **Task 9 (Pipeline Benefits):** Short conceptual answers explaining why pipelines matter, what problems they solve, and how pipeline-based preprocessing compares to manual preprocessing.

## How to Run
```bash
pip3 install scikit-learn pandas numpy jupyter
jupyter notebook assignment14_feature_engineering_pipelines.ipynb
```
