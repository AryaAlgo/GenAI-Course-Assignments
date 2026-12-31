# Task 1: Creating NumPy Arrays

import numpy as np

# 1D array of integers from 1 to 10
arr_1d = np.arange(1, 11)

# 2D array of shape (3, 3) with values from 1 to 9
arr_2d = np.arange(1, 10).reshape(3, 3)

# NumPy array from a Python list
arr_from_list = np.array([10, 20, 30, 40, 50])

print("1D Array (1 to 10):")
print(arr_1d)
print(f"Shape: {arr_1d.shape} | Data type: {arr_1d.dtype}\n")

print("2D Array (3x3, 1 to 9):")
print(arr_2d)
print(f"Shape: {arr_2d.shape} | Data type: {arr_2d.dtype}\n")

print("Array from List:")
print(arr_from_list)
print(f"Shape: {arr_from_list.shape} | Data type: {arr_from_list.dtype}")
