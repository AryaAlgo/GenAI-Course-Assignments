# Task 6: Read File Safely (Using os.path.exists)

import os

filename = input("Enter the filename to open: ").strip()

if os.path.exists(filename):
    with open(filename, "r") as f:
        print(f"\nContents of {filename}:")
        print("-" * 30)
        print(f.read().strip())
else:
    print("File not found. Please check the filename.")
