# Assignment 5: Importing, Creating Modules & Packages

## Overview
This submission demonstrates organizing reusable Python functions into standalone modules (`math_utils.py`, `string_utils.py`) and a structured package (`shop_package/`), then importing and testing them from `main.py` without OOP, exceptions, or file I/O.

## Folder Structure
```text
GenAI-Task5-Aryan/
├── README.md
└── modules_assignment/
    ├── main.py
    ├── math_utils.py
    ├── string_utils.py
    └── shop_package/
        ├── __init__.py
        ├── discount.py
        └── billing.py
```

## Module & Package Breakdown
- **`math_utils.py`**: Defines `add(a, b)`, `subtract(a, b)`, and `square(n)`. Imported in `main.py` using both `import math_utils` and `from math_utils import square`.
- **`string_utils.py`**: Defines `capitalize_words(text)`, `reverse_string(text)`, and `word_count(text)`.
- **`shop_package/discount.py`**: Defines `apply_discount(price, percent)` and `flat_discount(price)`.
- **`shop_package/billing.py`**: Defines `calculate_total(prices)` and `apply_tax(amount)` (adds 5% tax).
- **`shop_package/__init__.py`**: Exposes `apply_discount`, `flat_discount`, `calculate_total`, and `apply_tax` directly at the package level.
- **`main.py`**: Imports and tests all functions from both modules and `shop_package`.

## How to Run
```bash
cd modules_assignment
python3 main.py
```
