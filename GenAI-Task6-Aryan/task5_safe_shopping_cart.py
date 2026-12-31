# Task 5: Mini Program - Safe Shopping Cart

cart = []

while True:
    user_input = input("Enter item price (or 'q' to quit): ").strip()
    if user_input.lower() == 'q':
        break

    try:
        price = float(user_input)
        if price < 0:
            raise ValueError("Negative price is not allowed.")
    except ValueError as e:
        print(f"Invalid input: {e}")
    else:
        cart.append(price)

print("\nShopping Cart Summary")
print("-" * 25)
print(f"Total items: {len(cart)}")
print(f"Total bill:  {sum(cart):.2f}")
