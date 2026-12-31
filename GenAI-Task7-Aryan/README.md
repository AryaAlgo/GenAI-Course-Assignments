# Assignment 7: Object-Oriented Programming (OOP)

## Overview
This folder contains seven standalone Python scripts built for Assignment 7, covering Python OOP fundamentals for an online electronics store: classes, objects, constructors, encapsulation, single-level inheritance, polymorphism, abstract base classes, magic methods, operator overloading, and a mini OOP-only inventory system.

## Folder Contents

| File | Task | Description |
| :--- | :--- | :--- |
| `task1_basic_class.py` | Task 1 | Defines `Product` with `name`, `price`, `category`, `get_info()`, and optional `apply_discount(percent)`, then creates and displays two objects. |
| `task2_encapsulation.py` | Task 2 | Encapsulates price as private attribute `__price` with `get_price()` and validated `set_price(new_price)` (`new_price > 0`). |
| `task3_inheritance.py` | Task 3 | Creates `ElectronicProduct(Product)` adding `warranty_years` and overriding `get_info()`. |
| `task4_polymorphism.py` | Task 4 | Implements `Laptop(Product)` and `Mobile(Product)` with distinct `get_info()` overrides and iterates over instances in a loop. |
| `task5_abstraction.py` | Task 5 | Defines abstract base class `Payment` with `@abstractmethod process_payment(amount)` and concrete subclasses `CreditCardPayment` and `UPIPayment`. |
| `task6_magic_methods.py` | Task 6 | Adds `__str__` (`Product(name, price, category)`) and `__add__` (combined price of two products) to `Product`. |
| `task7_inventory_system.py` | Task 7 | Mini OOP-only project with `Product`, `Inventory`, and `Store` classes; adds 3 user-entered products, prints the store summary, and combines two product prices using `__add__`. |

## How to Run

```bash
python3 task1_basic_class.py
python3 task2_encapsulation.py
python3 task3_inheritance.py
python3 task4_polymorphism.py
python3 task5_abstraction.py
python3 task6_magic_methods.py
python3 task7_inventory_system.py
```
