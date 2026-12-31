# Task 4: File Reader with Exception Handling

filename = input("Enter the filename to read: ").strip()

try:
    with open(filename, "r") as f:
        print(f"First 3 lines of {filename}:")
        for _ in range(3):
            line = f.readline()
            if not line:
                break
            print(line.rstrip("\n"))
except FileNotFoundError:
    print("Error: File not found. Please check the filename.")
except PermissionError:
    print("Error: Permission denied. Unable to read the file.")
finally:
    print("File operation attempted.")
