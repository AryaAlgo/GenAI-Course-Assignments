# Task 4: Combined Operations

# Product names, prices, and categories are kept in matching order.
products = ["Laptop", "Mouse", "Keyboard", "Monitor",
            "Headphones", "Webcam", "Printer", "USB Drive"]

categories = ["Electronics", "Accessories", "Accessories", "Electronics",
              "Accessories", "Electronics", "Office", "Accessories"]

price_dict = {
    "Laptop": 50000,
    "Mouse": 800,
    "Keyboard": 1500,
    "Monitor": 12000,
    "Headphones": 2500,
    "Webcam": 1800,
    "Printer": 8500,
    "USB Drive": 600,
}

# 1. Create a list of tuples: (product_name, price, category).
catalog = []

for i in range(len(products)):
    product_name = products[i]
    price = price_dict[product_name]
    category = categories[i]
    catalog.append((product_name, price, category))

print("Catalog:")
for item in catalog:
    print(item)

# 2. Create a dictionary mapping each category to its product names.
category_to_products = {}

for product_name, price, category in catalog:
    if category not in category_to_products:
        category_to_products[category] = []

    category_to_products[category].append(product_name)

print("\nCategory to products:")
print(category_to_products)

# 3. Find the category with the maximum number of products.
maximum_count = 0
maximum_category = ""

for category, product_list in category_to_products.items():
    if len(product_list) > maximum_count:
        maximum_count = len(product_list)
        maximum_category = category

print("\nCategory with the most products:", maximum_category)
print("Number of products:", maximum_count)
print("Products in this category:", category_to_products[maximum_category])
