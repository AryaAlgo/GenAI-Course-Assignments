# Assignment 13: Data Gathering, Preprocessing & EDA

## Overview
This submission contains a complete executed Jupyter notebook (`assignment13_eda.ipynb`) covering pre-ML foundations across all 10 tasks: multi-source data gathering (CSV, JSON, SQLite, and TMDB REST API), data cleaning and feature preparation, comprehensive univariate and bivariate EDA (Matplotlib & Seaborn), and written insights. Only Pandas, NumPy, Matplotlib, Seaborn, Requests, and SQLite3 are used (no ML model training).

## Folder Contents
- `assignment13_eda.ipynb` — Complete executed notebook for Parts 1–3 (Tasks 1–10) with 14 inline Matplotlib/Seaborn figures and markdown insights.
- `ecommerce_customers.csv` — Kaggle-style E-Commerce Customer dataset (255 raw rows including missing values, duplicates, currency-formatted strings, and outliers) used in Tasks 1 and 5–10.
- `products.json` — Sample JSON dataset loaded into Pandas in Task 2.
- `sample.db` — SQLite database containing the `employees` table (6 records) created and queried in Task 3.
- `tmdb_movies.csv` — Popular movies dataset exported in Task 4.
- `tmdb_top_rated_movies.csv` — Optional top-rated movies dataset exported in Task 4.
- `README.md` — Assignment overview, task summary, and instructions.

## Tasks Covered
### Part 1 — Data Gathering
1. **Task 1 (CSV):** Loads `ecommerce_customers.csv` and inspects shape, columns, `.head()`, `.tail()`, `.sample()`, duplicates, and `.nunique()`.
2. **Task 2 (JSON):** Loads `products.json` via `pd.read_json()` into a DataFrame.
3. **Task 3 (SQLite):** Creates `sample.db` with an `employees` table (`id`, `name`, `department`, `salary`), inserts 6 records, and queries it into Pandas via `pd.read_sql_query()`.
4. **Task 4 (TMDB API):** Fetches popular movies (and optional top-rated movies) using `requests`, extracts title, release date, rating, popularity, vote count, and language, and exports `tmdb_movies.csv` and `tmdb_top_rated_movies.csv`. Set `TMDB_API_KEY` to pull live TMDB data.

### Part 2 — Data Preprocessing & Cleaning
5. **Task 5 (Understanding Data):** Inspects shape, dtypes, numerical vs categorical columns, missing counts/percentages, `.info()`, `.describe()`, duplicates, and value counts.
6. **Task 6 (Data Cleaning):** Standardizes column names to lowercase `snake_case`, parses currency/string numeric columns into `float`/`int`, drops duplicate rows, and imputes missing values (median for numerical; mode/`"Unknown"` for categorical).
7. **Task 7 (Feature Preparation):** Applies ordinal Label Encoding (`membership_tier`) and Pandas One-Hot Encoding (`pd.get_dummies`) and separates features (`X`) from target (`y = annual_spend`).

### Part 3 — Exploratory Data Analysis (EDA)
8. **Task 8 (Univariate Analysis):** Histograms + KDE, KDE + Rug plot, categorical count plots, pie chart, outlier boxplots with IQR stats, and violin plots.
9. **Task 9 (Bivariate Analysis):** Scatter plots, regression plot (`regplot`), line plot, bivariate KDE, correlation heatmap, pair plot, vertical/horizontal/grouped/stacked bar charts, box/violin plots, and `FacetGrid`.
10. **Task 10 (Insights & Observations):** Six data-backed insights covering data quality issues, spending drivers, membership tiers, outliers, satisfaction, and device/city trends.

## How to Run
```bash
pip3 install pandas numpy matplotlib seaborn requests jupyter
# Optional: export your TMDB API key before launching Jupyter to pull live movie data
export TMDB_API_KEY="your_actual_tmdb_api_key"
jupyter notebook assignment13_eda.ipynb
```
