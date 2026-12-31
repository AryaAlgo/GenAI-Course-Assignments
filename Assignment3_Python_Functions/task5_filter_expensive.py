# Task 5: Using filter() - Filter Expensive Products

prices = [100, 250, 400, 1200, 50, 2000, 850]

# Keep prices greater than 500.
expensive_prices = list(filter(lambda price: price > 500, prices))

# Keep prices less than or equal to 500.
lower_prices = list(filter(lambda price: price <= 500, prices))

print("Prices greater than 500:", expensive_prices)
print("Prices less than or equal to 500:", lower_prices)
