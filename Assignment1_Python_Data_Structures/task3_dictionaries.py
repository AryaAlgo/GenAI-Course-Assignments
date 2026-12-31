# Task 3: Product Pricing (Dictionaries)

# 1. Product names are keys and prices are values.
price_dict = {
    "Laptop": 50000,
    "Mouse": 700,
    "Keyboard": 1500,
    "Monitor": 12000,
    "Headphones": 2500,
    "Webcam": 1800,
}

# 2a. Add a new product and its price.
price_dict["Printer"] = 8500
print("After adding Printer:", price_dict)

# 2b. Update the price of an existing product.
price_dict["Mouse"] = 800
print("After updating Mouse:", price_dict)

# 2c. Remove a product safely, including the case where it is absent.
product_to_remove = "Webcam"

if product_to_remove in price_dict:
    del price_dict[product_to_remove]
    print(product_to_remove, "was removed.")
else:
    print(product_to_remove, "does not exist.")

print("After removal:", price_dict)

# 3. Calculate the average price using dictionary operations and arithmetic.
total_price = 0

for price in price_dict.values():
    total_price = total_price + price

average_price = total_price / len(price_dict)
print("Average price:", average_price)

# Extra: Find and print the products with maximum and minimum prices.
maximum_price = max(price_dict.values())
minimum_price = min(price_dict.values())

for product, price in price_dict.items():
    if price == maximum_price:
        print("Product with maximum price:", product, price)
    if price == minimum_price:
        print("Product with minimum price:", product, price)
