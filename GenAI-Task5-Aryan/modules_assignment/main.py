# Assignment 5: Testing Modules and Packages

# Task 1: Import math_utils in two different ways
import math_utils
from math_utils import square

# Task 2: Import string_utils
import string_utils

# Task 4: Import shop_package modules and functions
import shop_package
import shop_package.discount as disc
from shop_package.billing import calculate_total

print("--- Task 1: math_utils ---")
print("add(10, 5):", math_utils.add(10, 5))
print("subtract(10, 5):", math_utils.subtract(10, 5))
print("square(6):", square(6))

print("\n--- Task 2: string_utils ---")
sample_text = "python modules and packages"
print("capitalize_words:", string_utils.capitalize_words(sample_text))
print("reverse_string:", string_utils.reverse_string(sample_text))
print("word_count:", string_utils.word_count(sample_text))

print("\n--- Task 4: shop_package ---")
print("apply_discount(1000, 10):", disc.apply_discount(1000, 10))
print("flat_discount(500):", disc.flat_discount(500))
total_bill = calculate_total([100, 200, 300])
print("calculate_total([100, 200, 300]):", total_bill)
print("apply_tax(600):", shop_package.apply_tax(total_bill))
