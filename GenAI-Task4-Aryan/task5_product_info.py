# Task 5: Create Product Info File (User Input)

# Collect 3 product names and prices from the user and save to products.txt
with open("products.txt", "w") as f:
    for i in range(1, 4):
        product_name = input(f"Enter name for product {i}: ").strip()
        product_price = input(f"Enter price for {product_name}: ").strip()
        f.write(f"{product_name} | {product_price}\n")

# Read products.txt and print each line with clean formatting
print("\nSaved Product Details:")
print("-" * 30)
with open("products.txt", "r") as f:
    for index, line in enumerate(f, start=1):
        parts = line.strip().split(" | ")
        if len(parts) == 2:
            name, price = parts
            print(f"{index}. Product: {name} | Price: {price}")
