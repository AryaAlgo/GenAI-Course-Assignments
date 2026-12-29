# Task 7: Mini Project - Export Discounted Prices

prices = {
    "Mouse": 500,
    "Keyboard": 800,
    "Monitor": 7000,
    "Pendrive": 400,
    "Camera": 5000
}

discount_percent = float(input("Enter discount percentage: "))
discounted_values = []

# Calculate discounted prices and write report to discount_report.txt
with open("discount_report.txt", "w") as f:
    f.write("Product | Original Price | Discounted Price\n")
    for product, original_price in prices.items():
        discounted_price = original_price * (1 - discount_percent / 100)
        discounted_values.append(discounted_price)
        f.write(f"{product} | {original_price} | {discounted_price:.2f}\n")

    # Extra (optional): Summary section at the bottom of the file
    total_items = len(prices)
    avg_discounted_price = sum(discounted_values) / total_items
    f.write(f"\nTotal Items: {total_items}\n")
    f.write(f"Average Discounted Price: {avg_discounted_price:.2f}\n")

# Read and print the generated report
print("\nGenerated Discount Report:")
print("-" * 45)
with open("discount_report.txt", "r") as f:
    print(f.read().strip())
