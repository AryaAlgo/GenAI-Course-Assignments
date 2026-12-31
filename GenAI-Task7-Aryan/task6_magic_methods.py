# Task 6: Magic Methods & Operator Overloading

class Product:
    def __init__(self, name, price, category):
        self.name = name
        self.__price = price
        self.category = category

    def get_price(self):
        return self.__price

    def __str__(self):
        return f"Product({self.name}, {self.__price}, {self.category})"

    def __add__(self, other):
        return self.__price + other.__price


# Test __str__ and __add__ with two Product objects
product1 = Product("Monitor", 12000, "Displays")
product2 = Product("Webcam", 3500, "Accessories")

print(product1)
print(product2)
print("Combined Price (product1 + product2):", product1 + product2)
