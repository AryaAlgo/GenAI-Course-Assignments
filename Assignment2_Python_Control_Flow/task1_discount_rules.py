# Task 1: Discount Rules (if / elif / else)

try:
    order_amount = int(input("Enter order amount: "))

    if order_amount >= 2000:
        discount_rate = 15
    elif order_amount >= 1500:
        discount_rate = 10
    elif order_amount >= 1000:
        discount_rate = 7
    else:
        discount_rate = 0

    discount = order_amount * discount_rate / 100
    final_amount = order_amount - discount

    print("Order amount:", order_amount)
    print("Discount:", discount_rate, "%")
    print("Discount amount:", discount)
    print("Final amount:", final_amount)

    # Extra: Add fixed 5% tax after discount.
    tax = final_amount * 5 / 100
    total_with_tax = final_amount + tax

    print("Subtotal after discount:", final_amount)
    print("Tax (5%):", tax)
    print("Final total with tax:", total_with_tax)

except ValueError:
    print("Error: Please enter a valid integer order amount.")
