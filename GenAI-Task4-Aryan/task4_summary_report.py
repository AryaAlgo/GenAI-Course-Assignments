# Task 4: Generate Summary Report from File

# Read all sales values from sales_data.txt and convert to integers
with open("sales_data.txt", "r") as f:
    sales_values = [int(line.strip()) for line in f if line.strip()]

total_sales = sum(sales_values)
highest_sale = max(sales_values)
lowest_sale = min(sales_values)
average_sale = total_sales / len(sales_values)

print("Sales Summary Report")
print("-" * 25)
print(f"Total Sales:   {total_sales}")
print(f"Highest Sale:  {highest_sale}")
print(f"Lowest Sale:   {lowest_sale}")
print(f"Average Sale:  {average_sale:.2f}")
