# Task 2: Categories (Sets)

# Parallel category list: each category matches the product at the same index.
categories = [
    "Electronics",
    "Accessories",
    "Accessories",
    "Electronics",
    "Accessories",
    "Electronics",
]

# 1. Create a set of unique categories.
categories_set = set(categories)
print("Unique categories:", categories_set)

# 2. Add a new category, then try adding a duplicate.
categories_set.add("Office")
categories_set.add("Office")  # A set keeps only one copy of "Office".
print("After adding categories:", categories_set)

# 3. Check whether a category exists.
print("Is Electronics present?", "Electronics" in categories_set)

# Extra: Print the number of unique categories.
print("Number of unique categories:", len(categories_set))
