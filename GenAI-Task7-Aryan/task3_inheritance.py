# Task 3: Inheritance (Single-Level)

class Product:
    def __init__(self, name, price, category):
        self.name = name
        self.__price = price
        self.category = category

    def get_price(self):
        return self.__price

    def get_info(self):
        print(f"Product: {self.name} | Price: {self.__price} | Category: {self.category}")


class ElectronicProduct(Product):
    def __init__(self, name, price, category, warranty_years):
        super().__init__(name, price, category)
        self.warranty_years = warranty_years

    def get_info(self):
        print(
            f"Electronic Product: {self.name} | Price: {self.get_price()} "
            f"| Category: {self.category} | Warranty: {self.warranty_years} years"
        )


# Demonstrate inheritance and method overriding
smart_tv = ElectronicProduct("4K Smart TV", 42000, "Home Electronics", 2)
smart_tv.get_info()
