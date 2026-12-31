# Assignment 10: Pandas (Series, DataFrame, Functions, Filtering & Analysis)

## Overview
This folder contains a single Jupyter notebook (`assignment10_pandas.ipynb`) solving all 9 tasks of Assignment 10 in order using Pandas vectorized operations and built-in Pandas plotting (`DataFrame.plot()` and `Series.plot()`).

## Folder Contents
- `assignment10_pandas.ipynb` — Complete notebook with all 9 tasks executed, including outputs and inline charts.
- `README.md` — Assignment overview, task summary, and run instructions.

## Tasks Covered
1. **Task 1 — Pandas Series Basics:** Creates a Series from `[78, 85, 90, 66, 72]`, prints values, index, and dtype, and accesses the first element and last two elements.
2. **Task 2 — Mathematical Operations on Series:** Performs vectorized addition (`+ 5`), subtraction (`- 2`), multiplication (`* 1.05`), and division (`/ 2`).
3. **Task 3 — Python Functionalities on Series:** Computes max, min, sum, and mean, applies a `lambda` check for pass status (`>= 70`), and counts passing students.
4. **Task 4 — Create a DataFrame:** Builds the `students` DataFrame and inspects the first 3 rows, last 2 rows, shape, and column names.
5. **Task 5 — Important DataFrame Functions:** Runs `.info()`, `.describe()`, `.head()`, `.tail()`, sorts by `Marks` descending, and resets the index.
6. **Task 6 — Filtering & Conditional Selection:** Filters marks `> 75`, `Subject == 'Math'`, marks above average, and failing marks (`< 70`).
7. **Task 7 — Grouping & Basic Analysis:** Uses `groupby('Subject')` to compute average marks, student count, and maximum marks per subject.
8. **Task 8 — Pandas Plotting:** Generates bar (names vs marks), line (marks), and histogram (marks) plots using `DataFrame.plot()` and `Series.plot()`.
9. **Task 9 — Mini Use Case (Sales Data Analysis):** Calculates total revenue, average daily revenue, highest revenue day, days exceeding average revenue, and plots revenue vs day.

## How to Run
Make sure `pandas` and `matplotlib` (required by Pandas built-in plotting) are installed:
```bash
pip3 install pandas matplotlib jupyter
jupyter notebook assignment10_pandas.ipynb
```
