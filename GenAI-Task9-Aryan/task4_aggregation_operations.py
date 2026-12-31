# Task 4: Aggregation Operations

import numpy as np

data = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

print("2D Array:\n", data)
print()
print("1. Row-wise sum:   ", np.sum(data, axis=1))
print("2. Column-wise sum:", np.sum(data, axis=0))
print("3. Minimum value:  ", np.min(data))
print("4. Maximum value:  ", np.max(data))
print("5. Overall mean:   ", np.mean(data))
