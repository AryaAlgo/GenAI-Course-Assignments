# Task 7: Mini Problem - Menu Using Functions

def add_price(prices_list, price):
    prices_list.append(price)


def get_average_price(prices_list):
    if len(prices_list) == 0:
        return 0

    total = 0
    for price in prices_list:
        total = total + price

    return total / len(prices_list)


def get_max_price(prices_list):
    if len(prices_list) == 0:
        return None

    maximum = prices_list[0]

    for price in prices_list:
        if price > maximum:
            maximum = price

    return maximum


prices = []

while True:
    print("\nPRICE MENU")
    print("1 - Add price")
    print("2 - Show average price")
    print("3 - Show highest price")
    print("q - Quit")

    choice = input("Enter your choice: ")

    if choice == "1":
        price = float(input("Enter price: "))
        add_price(prices, price)
        print("Price added.")

    elif choice == "2":
        if len(prices) == 0:
            print("No prices have been added.")
        else:
            print("Average price:", get_average_price(prices))

    elif choice == "3":
        if len(prices) == 0:
            print("No prices have been added.")
        else:
            print("Highest price:", get_max_price(prices))

    elif choice == "q":
        print("Exiting menu.")
        break

    else:
        print("Invalid choice. Please try again.")
