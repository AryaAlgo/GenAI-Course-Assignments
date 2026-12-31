# Task 6: Combined Utility Function

def process_prices(prices):
    # Apply a 10% discount to every price using map() and lambda.
    discounted_prices = list(
        map(lambda price: price - (price * 10 / 100), prices)
    )

    # Keep only discounted prices greater than 300.
    filtered_prices = list(
        filter(lambda price: price > 300, discounted_prices)
    )

    return discounted_prices, filtered_prices


discounted_prices, filtered_prices = process_prices([100, 500, 900, 50, 750])

print("Discounted prices:", discounted_prices)
print("Discounted prices above 300:", filtered_prices)
