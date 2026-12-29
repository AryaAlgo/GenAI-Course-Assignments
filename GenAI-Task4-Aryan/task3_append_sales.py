# Task 3: Append New Sales

new_sales = [5000, 2500, 1700]

# Append new sales records to sales_data.txt
with open("sales_data.txt", "a") as f:
    for amount in new_sales:
        f.write(f"{amount}\n")

# Reopen and print the entire updated file
with open("sales_data.txt", "r") as f:
    updated_lines = f.readlines()
    print("Updated contents of sales_data.txt:")
    for line in updated_lines:
        print(line.strip())

    # Extra (optional): Print the total number of lines after appending
    print(f"\nTotal number of lines: {len(updated_lines)}")
