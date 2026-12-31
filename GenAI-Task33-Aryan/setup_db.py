"""Part 1 (Tasks 1 & 2): Create SQLite company.db and populate employees & sales tables."""

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "company.db"

EMPLOYEES_DATA = [
    (1, "Aarav Sharma", "Engineering", 145000),
    (2, "Priya Nair", "Engineering", 160000),
    (3, "Rohan Verma", "Engineering", 132000),
    (4, "Ananya Iyer", "Sales", 118000),
    (5, "Kabir Mehta", "Sales", 128000),
    (6, "Sneha Kulkarni", "Sales", 112000),
    (7, "Vikram Desai", "Sales", 135000),
    (8, "Meera Joshi", "Marketing", 105000),
    (9, "Arjun Patel", "Marketing", 115000),
    (10, "Divya Reddy", "Finance", 140000),
    (11, "Siddharth Rao", "Finance", 152000),
    (12, "Neha Gupta", "HR", 98000),
]

SALES_DATA = [
    (101, 4, 42000, "2026-01-12"),
    (102, 5, 58000, "2026-01-19"),
    (103, 6, 31000, "2026-02-04"),
    (104, 7, 76000, "2026-02-15"),
    (105, 4, 49500, "2026-03-03"),
    (106, 5, 64000, "2026-03-21"),
    (107, 7, 83000, "2026-04-08"),
    (108, 6, 39000, "2026-04-17"),
    (109, 8, 27500, "2026-05-05"),
    (110, 4, 53000, "2026-05-22"),
    (111, 5, 71000, "2026-06-11"),
    (112, 7, 92000, "2026-06-28"),
    (113, 6, 44500, "2026-07-14"),
    (114, 9, 36000, "2026-08-02"),
    (115, 5, 68500, "2026-08-19"),
]


def create_and_populate_sqlite(db_path: Path = DB_PATH) -> Path:
    """Create company.db with exact employees and sales schema and insert sample records."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("PRAGMA foreign_keys = ON;")
    cur.execute("DROP TABLE IF EXISTS sales;")
    cur.execute("DROP TABLE IF EXISTS employees;")

    # Task 1: Exact schema required by assignment
    cur.execute(
        """
        CREATE TABLE employees (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            salary INTEGER NOT NULL
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE sales (
            sale_id INTEGER PRIMARY KEY,
            employee_id INTEGER NOT NULL,
            amount INTEGER NOT NULL,
            sale_date TEXT NOT NULL,
            FOREIGN KEY (employee_id) REFERENCES employees(id)
        );
        """
    )

    # Task 2: Insert at least 10 records into each table (12 employees, 15 sales)
    cur.executemany(
        "INSERT INTO employees (id, name, department, salary) VALUES (?, ?, ?, ?);",
        EMPLOYEES_DATA,
    )
    cur.executemany(
        "INSERT INTO sales (sale_id, employee_id, amount, sale_date) VALUES (?, ?, ?, ?);",
        SALES_DATA,
    )

    conn.commit()
    conn.close()
    return db_path


def verify_sqlite_data(db_path: Path = DB_PATH) -> None:
    """Run basic verification queries confirming row counts and sample rows."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    emp_count = cur.execute("SELECT COUNT(*) FROM employees;").fetchone()[0]
    sales_count = cur.execute("SELECT COUNT(*) FROM sales;").fetchone()[0]

    print(f"Database verified: {db_path.name}")
    print(f"  employees rows: {emp_count}")
    print(f"  sales rows:     {sales_count}")

    print("\nSample rows from employees (first 5):")
    for row in cur.execute("SELECT id, name, department, salary FROM employees LIMIT 5;"):
        print(" ", row)

    print("\nSample rows from sales (first 5):")
    for row in cur.execute("SELECT sale_id, employee_id, amount, sale_date FROM sales LIMIT 5;"):
        print(" ", row)

    conn.close()


if __name__ == "__main__":
    create_and_populate_sqlite()
    verify_sqlite_data()
