# Assignment 6: Exception Handling

## Overview
This folder contains five standalone Python scripts for Assignment 6, demonstrating Python's exception handling mechanisms (`try`, multiple `except` blocks, `else`, `finally`, and raising custom `ValueError` exceptions) without using OOP, classes, or external modules.

## Folder Contents

| File | Task | Description |
| :--- | :--- | :--- |
| `task1_safe_division.py` | Task 1 | Safe division utility handling `ValueError` and `ZeroDivisionError`, printing results in `else`, and printing `"Operation Complete"` in `finally`. |
| `task2_bill_calculator.py` | Task 2 | Iterates through `[120, 350, 'abc', 500, -200, 800]`, catches `TypeError` for non-numeric entries and raises `ValueError("Negative price not allowed")` for negative values, printing the running total while skipping invalid items. |
| `task3_age_validator.py` | Task 3 | Defines `check_age(age)` which raises `ValueError("Age must be between 1 and 120")` for out-of-range inputs, and catches/prints the error in the main flow. |
| `task4_file_reader.py` | Task 4 | Prompts for a filename, handles `FileNotFoundError` and `PermissionError`, prints the first 3 lines if readable, and prints `"File operation attempted."` in `finally`. |
| `task5_safe_shopping_cart.py` | Task 5 | Interactive shopping cart loop (`'q'` to quit) that converts inputs to floats, handles invalid `ValueError` inputs, raises a custom error on negative prices, and prints total items and total bill. |

## How to Run

```bash
python3 task1_safe_division.py
python3 task2_bill_calculator.py
python3 task3_age_validator.py
python3 task4_file_reader.py
python3 task5_safe_shopping_cart.py
```
