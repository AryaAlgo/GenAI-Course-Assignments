# Assignment 4: Python File Handling (Read, Write, Append, Modes)

## Overview
This folder contains seven standalone Python scripts built for Assignment 4 on retail analytics file handling. All scripts use standard Python file operations (`with open()`, `.read()`, `.readline()`, `.readlines()`, write/append modes, and `os.path.exists()` where permitted) without external libraries like `pandas` or `csv`.

## Folder Contents

| File | Task | Description |
| :--- | :--- | :--- |
| `task1_write_sales.py` | Task 1 | Writes initial sales records (`[1200, 450, 980, 1500, 3000]`) to `sales_data.txt` (one per line) and optionally writes comma-separated values to `sales_data_comma.txt`, then reopens and prints both. |
| `task2_read_sales.py` | Task 2 | Demonstrates reading `sales_data.txt` with `.read()`, `.readline()`, and `.readlines()`, cleaning newline characters and converting records into integers. |
| `task3_append_sales.py` | Task 3 | Appends `[5000, 2500, 1700]` to `sales_data.txt`, prints the full updated file, and displays the total line count. |
| `task4_summary_report.py` | Task 4 | Reads all sales records from `sales_data.txt` and prints Total Sales, Highest Sale, Lowest Sale, and Average Sale. |
| `task5_product_info.py` | Task 5 | Takes 3 product names and prices from user input, saves them in `ProductName | Price` format to `products.txt`, and prints the formatted contents. |
| `task6_safe_read.py` | Task 6 | Prompts for a filename and safely checks if it exists using `os.path.exists()` before reading it; prints `"File not found. Please check the filename."` if missing. |
| `task7_discount_report.py` | Task 7 | Applies a user-supplied discount percentage to a product dictionary, exports the table and summary (`Total Items`, `Average Discounted Price`) to `discount_report.txt`, and prints the report. |

## How to Run

Run the scripts in order from inside the `GenAI-Task4-Aryan` directory (Tasks 2, 3, and 4 depend on `sales_data.txt` created by Task 1):

```bash
python3 task1_write_sales.py
python3 task2_read_sales.py
python3 task3_append_sales.py
python3 task4_summary_report.py
python3 task5_product_info.py
python3 task6_safe_read.py
python3 task7_discount_report.py
```

## Notes
- Every file operation uses a `with open(...)` context manager so files close automatically.
- Running the scripts generates `sales_data.txt`, `sales_data_comma.txt`, `products.txt`, and `discount_report.txt` in the working directory.
