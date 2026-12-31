# Assignment 12: Seaborn (Relational, Distribution, Categorical & Multi-Plots)

## Overview
This submission contains a single executed Jupyter notebook (`assignment12_seaborn.ipynb`) performing Exploratory Data Analysis (EDA) across all 8 Seaborn tasks using Pandas, Matplotlib, and Seaborn only. All tasks use the same Kaggle-style Student Performance dataset (`student_performance.csv`).

## Folder Contents
- `assignment12_seaborn.ipynb` — Complete executed notebook containing Tasks 1–8 with all 23 inline Seaborn plots rendered.
- `student_performance.csv` — Student Performance dataset (200 records; 3 categorical columns: `Gender`, `Test_Prep`, `Study_Group`; 5 numerical columns: `Study_Hours`, `Attendance_Pct`, `Math_Score`, `Reading_Score`, `Writing_Score`).
- `README.md` — Assignment overview, task summary, and run instructions.

## Tasks Covered
1. **Task 1 — Relational Plot:** `sns.relplot()` mapping `Study_Hours` vs `Math_Score` with `hue="Test_Prep"`, plus a scatter-style version using `kind="scatter"` and `style="Gender"`.
2. **Task 2 — Line Plot as Scatter & Facet:** Standard `sns.lineplot()`, scatter-style line plot (`marker="o"`, `linestyle=""`), and faceted `sns.relplot(kind="line", col="Test_Prep")`.
3. **Task 3 — Distribution Plots:** Histogram (`sns.histplot`), KDE (`sns.kdeplot`), Rug plot (`sns.rugplot`), and combined Histogram + KDE (`kde=True`) for `Math_Score`.
4. **Task 4 — Bivariate Distribution Plots:** Bivariate histogram and bivariate KDE plot for `Math_Score` vs `Reading_Score`.
5. **Task 5 — Matrix Plots:** Multi-variable `sns.pairplot()` and correlation matrix `sns.heatmap(annot=True)`.
6. **Task 6 — Categorical Plots:** `sns.barplot()`, `sns.boxplot()`, `sns.violinplot()`, and `sns.countplot()` across `Study_Group` and `Math_Score`.
7. **Task 7 — Regression Plots:** `sns.regplot()` (`Reading_Score` vs `Writing_Score`) and `sns.lmplot()` with `hue="Test_Prep"` (`Study_Hours` vs `Math_Score`).
8. **Task 8 — Multi-Plots & Figure-Level Plots:** `sns.FacetGrid` (`col="Study_Group"`) and a figure-level multi-plot dashboard combining `relplot`, `catplot`, and `displot`.

## How to Run
Ensure `seaborn`, `pandas`, `matplotlib`, and `jupyter` are installed:
```bash
pip3 install seaborn pandas matplotlib jupyter
jupyter notebook assignment12_seaborn.ipynb
```
