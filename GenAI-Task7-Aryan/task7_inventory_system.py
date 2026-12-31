# Task 7: Mini Project - Simple Inventory System (OOP Only)

class Product:
    def __init__(self, name, price, category):
        self.name = name
        self.__price = price
        self.category = category

    def get_price(self):
        return self.__price

    def set_price(self, new_price):
        if new_price > 0:
            self.__price = new_price

    def get_info(self):
        print(f"Product: {self.name} | Price: {self.__price} | Category: {self.category}")

    def __str__(self):
        return f"Product({self.name}, {self.__price}, {self.category})"

    def __add__(self, other):
        return self.__price + other.__price


class Inventory:
    def __init__(self):
        self.products = []

    def add_product(self, product):
        self.products.append(product)

    def remove_product(self, name):
        for product in self.products:
            if product.name.lower() == name.lower():
                self.products.remove(product)
                print(f"Removed product: {product.name}")
                return
        print(f"Product '{name}' not found in inventory.")

    def get_total_value(self):
        return sum(product.get_price() for product in self.products)

    def show_all_products(self):
        if not self.products:
            print("Inventory is empty.")
            return
        for product in self.products:
            product.get_info()


class Store:
    def __init__(self, store_name):
        self.store_name = store_name
        self.inventory = Inventory()

    def add_new_product(self):
        name = input("Enter product name: ").strip()
        price = float(input("Enter product price: ").strip())
        category = input("Enter product category: ").strip()
        product = Product(name, price, category)
        self.inventory.add_product(product)
        print(f"Added {product} to {self.store_name}.")

    def show_summary(self):
        print(f"\n--- {self.store_name} Summary ---")
        self.inventory.show_all_products()
        print(f"Total Items: {len(self.inventory.products)}")
        print(f"Total Inventory Value: {self.inventory.get_total_value():.2f}")


# Test the Inventory System
store = Store("ElectroMart")

print("Add 3 products to the store:")
for i in range(1, 4):
    print(f"\nProduct {i}:")
    store.add_new_product()

# Show store summary
store.show_summary()

# Demonstrate __add__ operator overloading on two products
if len(store.inventory.products) >= 2:
    first_product = store.inventory.products[0]
    second_product = store.inventory.products[1]
    combined_price = first_product + second_product
    print(f"\nCombined price of {first_product.name} + {second_product.name}: {combined_price:.2f}")
