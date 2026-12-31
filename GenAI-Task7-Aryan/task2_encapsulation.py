# Task 2: Constructor & Encapsulation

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
            print(f"Price updated to {self.__price}")
        else:
            print("Invalid price. Price must be greater than 0.")

    def get_info(self):
        print(f"Product: {self.name} | Price: {self.__price} | Category: {self.category}")


# Test getter and setter methods
item = Product("Bluetooth Speaker", 1500, "Audio")
item.get_info()
print("Current price via getter:", item.get_price())

# Valid update
item.set_price(1800)
print("Updated price via getter:", item.get_price())

# Invalid update (should not modify price)
item.set_price(-500)
print("Price after invalid update:", item.get_price())
