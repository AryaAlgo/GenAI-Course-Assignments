# Task 3: User Menu (while loop + break/continue)

orders = []

while True:
    print("\nORDER MENU")
    print("1 - Add order amount")
    print("2 - Show all orders and totals after discounts")
    print("q - Quit")

    choice = input("Enter your choice: ")

    if choice == "1":
        try:
            order_amount = int(input("Enter order amount: "))
            orders.append(order_amount)
            print("Order added.")
        except ValueError:
            print("Invalid amount. Please enter an integer.")
            continue

    elif choice == "2":
        if len(orders) == 0:
            print("No orders have been added yet.")
            continue

        total_revenue = 0

        print("\nOrder Amount | Discount % | Final Amount")
        print("-----------------------------------------")

        for order_amount in orders:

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

            print(order_amount, "       |", discount_rate, "%        |", final_amount)
            total_revenue = total_revenue + final_amount

        print("-----------------------------------------")
        print("Total revenue after discounts:", total_revenue)

    elif choice == "q":
        print("Exiting the menu.")
        break

    else:
        print("Invalid choice. Please choose 1, 2, or q.")
        continue
