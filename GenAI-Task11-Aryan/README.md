# Assignment 11: Matplotlib (Core Plot Types & Visualization)

## Overview
This folder contains a single Jupyter notebook (`assignment11_matplotlib.ipynb`) solving all 7 tasks of Assignment 11 using Matplotlib (`matplotlib.pyplot as plt`) directly, with no Seaborn or Pandas plotting shortcuts. A self-contained Kaggle-style retail sales dataset (`retail_sales_dataset.csv`) is included so every cell runs out of the box.

## Folder Contents
- `assignment11_matplotlib.ipynb` — Executed Jupyter notebook with all 7 visualization tasks and rendered inline charts.
- `retail_sales_dataset.csv` — Retail sales dataset (144 orders across 2023–2024, 12 months, 4 regions, and 3 product categories).
- `README.md` — Assignment overview, task breakdown, and run instructions.

## Tasks Covered
1. **Task 1 — Line Plot (Sales Trend):** Plots total monthly sales across Jan–Dec with title and axis labels.
2. **Task 2 — Scatter Plot:** Visualizes the numerical relationship between `Sales` and `Profit`.
3. **Task 3 — Bar Plot (Vertical & Horizontal):** Displays total sales by `Category` using both `plt.bar()` and `plt.barh()`.
4. **Task 4 — Multiple Bar Plot:** Compares 2023 vs 2024 sales across product categories with aligned bar widths and legend.
5. **Task 5 — Stacked Bar Chart:** Shows total sales per `Region` stacked by `Category` (`Electronics`, `Furniture`, `Office Supplies`) with legend and labels.
6. **Task 6 — Histogram:** Plots the numeric distribution of order sales amounts across 12 bins.
7. **Task 7 — Pie Chart (Market Share):** Shows each product category's share of total sales with percentage labels (`autopct='%1.1f%%'`).

## How to Run
Ensure `matplotlib` and `jupyter` are installed:
```bash
pip3 install matplotlib jupyter
jupyter notebook assignment11_matplotlib.ipynb
```
