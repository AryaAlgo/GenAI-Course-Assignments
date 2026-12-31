# Task 1: Product Collections (Lists & Tuples)

# 1. Create a list containing at least 6 product names.
products = ["Laptop", "Mouse", "Keyboard", "Monitor", "Headphones", "Webcam"]

# 2. Store one product's name, price, and category in a tuple.
sample_product = ("Laptop", 50000, "Electronics")

# 3. Print the second and last products.
print("Second product:", products[1])
print("Last product:", products[-1])

# 4. Append two new product names and print the updated list.
products.append("Printer")
products.append("USB Drive")
print("Updated products:", products)

# Extra: Convert the tuple to a list, change its price, and convert it back.
sample_product_list = list(sample_product)
sample_product_list[1] = 48000
sample_product = tuple(sample_product_list)
print("Updated sample product tuple:", sample_product)
