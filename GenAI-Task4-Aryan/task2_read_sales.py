# Task 2: Read File in Different Ways

# 1. Read the entire file using .read()
with open("sales_data.txt", "r") as f:
    full_content = f.read()
    print("1. Full file content using .read():")
    print(full_content.strip())

# 2. Read the first line using .readline()
with open("sales_data.txt", "r") as f:
    first_line = f.readline().strip()
    print("\n2. First line using .readline():")
    print(first_line)

# 3. Read all lines using .readlines() and convert them into a list of integers
with open("sales_data.txt", "r") as f:
    raw_lines = f.readlines()
    sales_list = [int(line.strip()) for line in raw_lines if line.strip()]
    print("\n3. Sales values as integers using .readlines():")
    print(sales_list)
