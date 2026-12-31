# Task 5: Statistical Operations (Core Focus)

import numpy as np

marks = np.array([78, 85, 90, 66, 72, 88, 95, 60])

mean_marks = np.mean(marks)
median_marks = np.median(marks)
variance_marks = np.var(marks)
std_marks = np.std(marks)
min_marks = np.min(marks)
max_marks = np.max(marks)
marks_range = max_marks - min_marks

print("Marks:", marks)
print(f"1. Mean:               {mean_marks:.2f}")
print(f"2. Median:             {median_marks:.2f}")
print(f"3. Variance:           {variance_marks:.2f}")
print(f"4. Standard Deviation: {std_marks:.2f}")
print(f"5. Minimum & Maximum:  Min = {min_marks}, Max = {max_marks}")
print(f"6. Range (max - min):  {marks_range}")
