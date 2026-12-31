# Task 5: Abstraction (Using Abstract Base Class)

from abc import ABC, abstractmethod


class Payment(ABC):
    @abstractmethod
    def process_payment(self, amount):
        pass


class CreditCardPayment(Payment):
    def process_payment(self, amount):
        print(f"Processing Credit Card payment of Rs.{amount}...")
        print("Credit Card payment successful.")


class UPIPayment(Payment):
    def process_payment(self, amount):
        print(f"Processing UPI payment of Rs.{amount}...")
        print("UPI payment successful.")


# Test all payment subclasses
card_payment = CreditCardPayment()
upi_payment = UPIPayment()

card_payment.process_payment(2500)
print()
upi_payment.process_payment(850)
