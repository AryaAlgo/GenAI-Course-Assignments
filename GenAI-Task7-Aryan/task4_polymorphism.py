# Task 4: Polymorphism

class Product:
    def __init__(self, name, price, category):
        self.name = name
        self.price = price
        self.category = category

    def get_info(self):
        print(f"Product: {self.name} | Price: {self.price} | Category: {self.category}")


class Laptop(Product):
    def __init__(self, name, price, ram_gb):
        super().__init__(name, price, "Laptop")
        self.ram_gb = ram_gb

    def get_info(self):
        print(f"[Laptop] {self.name} ({self.ram_gb}GB RAM) - Priced at Rs.{self.price}")


class Mobile(Product):
    def __init__(self, name, price, storage_gb):
        super().__init__(name, price, "Mobile")
        self.storage_gb = storage_gb

    def get_info(self):
        print(f"[Mobile] {self.name} ({self.storage_gb}GB Storage) -> Rs.{self.price}")


# Iterate over Laptop and Mobile objects to show polymorphism
devices = [
    Laptop("MacBook Air", 99000, 16),
    Mobile("Pixel 9", 72000, 256),
    Laptop("ThinkPad X1", 115000, 32),
    Mobile("Galaxy S25", 79000, 128),
]

for device in devices:
    device.get_info()
