# Task 1: Write Sales Records to a File

sales = [1200, 450, 980, 1500, 3000]

# Open sales_data.txt in write mode and write each sale on a new line
with open("sales_data.txt", "w") as f:
    for amount in sales:
        f.write(f"{amount}\n")

# Reopen the file and print its contents
with open("sales_data.txt", "r") as f:
    print("Contents of sales_data.txt:")
    print(f.read().strip())

# Extra (optional): Write the sales data in comma-separated format
with open("sales_data_comma.txt", "w") as f:
    f.write(", ".join(str(amount) for amount in sales))

with open("sales_data_comma.txt", "r") as f:
    print("\nContents of sales_data_comma.txt:")
    print(f.read())
