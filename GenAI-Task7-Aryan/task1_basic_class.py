# Task 1: Basic Class & Object Creation

class Product:
    def __init__(self, name, price, category):
        self.name = name
        self.price = price
        self.category = category

    def get_info(self):
        print(f"Product: {self.name} | Price: {self.price} | Category: {self.category}")

    # Extra (optional): Return discounted price
    def apply_discount(self, percent):
        return self.price - (self.price * percent / 100)


# Create two objects and call get_info()
product1 = Product("Wireless Mouse", 799, "Accessories")
product2 = Product("Mechanical Keyboard", 2499, "Accessories")

product1.get_info()
product2.get_info()

# Test optional discount method
print(f"Discounted price of {product1.name} (10% off): {product1.apply_discount(10):.2f}")
