# Task 5: Loop Control with Conditions (break & continue)

daily = [200, 150, 0, 400, 50, -1, 300]

total_sales = 0

for day_sales in daily:

    if day_sales == -1:
        print("Corrupted data found. Stopping the loop.")
        break

    if day_sales == 0:
        print("No sales today. Skipping this day.")
        continue

    if day_sales > 0:
        total_sales = total_sales + day_sales
        print("Sales today:", day_sales)
        print("Running total:", total_sales)

print("Final total sales:", total_sales)
