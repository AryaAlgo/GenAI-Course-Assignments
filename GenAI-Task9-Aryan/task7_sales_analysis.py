# Task 7: Mini Use Case - Sales Analysis

import numpy as np

sales = np.array([1200, 1500, 900, 2000, 1800, 1700, 1600])
days = np.array(["Day 1", "Day 2", "Day 3", "Day 4", "Day 5", "Day 6", "Day 7"])

total_sales = np.sum(sales)
avg_sales = np.mean(sales)
highest_idx = np.argmax(sales)
lowest_idx = np.argmin(sales)
std_sales = np.std(sales)

above_avg_mask = sales > avg_sales
above_avg_days = days[above_avg_mask]
above_avg_values = sales[above_avg_mask]

print("Daily Sales:", sales)
print(f"1. Total Weekly Sales:        {total_sales}")
print(f"2. Average Daily Sales:       {avg_sales:.2f}")
print(f"3. Highest Sales Day:         {days[highest_idx]} ({sales[highest_idx]})")
print(f"   Lowest Sales Day:          {days[lowest_idx]} ({sales[lowest_idx]})")
print(f"4. Standard Deviation:        {std_sales:.2f}")
print("5. Days Above Average Sales:")
print("   Days:  ", above_avg_days)
print("   Values:", above_avg_values)
