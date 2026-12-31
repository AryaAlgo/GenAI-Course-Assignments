# Task 2: Recursive Function - Factorial Utility

def factorial(n):
    if n < 0:
        print("Error: factorial is not defined for negative numbers.")
        return None

    # Base cases stop the recursion.
    if n == 0 or n == 1:
        return 1

    # Recursive case: reduce n until a base case is reached.
    return n * factorial(n - 1)


print("factorial(5):", factorial(5))
print("factorial(0):", factorial(0))
print("factorial(-3):", factorial(-3))
