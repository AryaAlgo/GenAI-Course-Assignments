# Task 1: Basic Function - Price After Discount

def apply_discount(price, discount_percent=5):
    # Optional extra: do not allow a discount greater than 60%.
    if discount_percent > 60:
        discount_percent = 60

    discount_amount = price * discount_percent / 100
    final_price = price - discount_amount
    return final_price


print("Price after 10% discount:", apply_discount(1000, 10))
print("Price with default 5% discount:", apply_discount(500))
