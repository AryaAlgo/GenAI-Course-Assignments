-- Assignment 33 (Part 3): MySQL Workbench Setup Script
-- Open this file in MySQL Workbench and execute the entire script (Lightning Bolt icon)
-- to create the `company_db` database with matching `employees` and `sales` tables.

CREATE DATABASE IF NOT EXISTS company_db;
USE company_db;

DROP TABLE IF EXISTS sales;
DROP TABLE IF EXISTS employees;

CREATE TABLE employees (
    id INT PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    department VARCHAR(100) NOT NULL,
    salary INT NOT NULL
);

CREATE TABLE sales (
    sale_id INT PRIMARY KEY,
    employee_id INT NOT NULL,
    amount INT NOT NULL,
    sale_date VARCHAR(20) NOT NULL,
    CONSTRAINT fk_sales_employee FOREIGN KEY (employee_id) REFERENCES employees(id)
);

INSERT INTO employees (id, name, department, salary) VALUES
    (1,  'Aarav Sharma',   'Engineering', 145000),
    (2,  'Priya Nair',     'Engineering', 160000),
    (3,  'Rohan Verma',    'Engineering', 132000),
    (4,  'Ananya Iyer',    'Sales',       118000),
    (5,  'Kabir Mehta',    'Sales',       128000),
    (6,  'Sneha Kulkarni', 'Sales',       112000),
    (7,  'Vikram Desai',   'Sales',       135000),
    (8,  'Meera Joshi',    'Marketing',   105000),
    (9,  'Arjun Patel',    'Marketing',   115000),
    (10, 'Divya Reddy',    'Finance',     140000),
    (11, 'Siddharth Rao',  'Finance',     152000),
    (12, 'Neha Gupta',     'HR',           98000);

INSERT INTO sales (sale_id, employee_id, amount, sale_date) VALUES
    (101, 4, 42000, '2026-01-12'),
    (102, 5, 58000, '2026-01-19'),
    (103, 6, 31000, '2026-02-04'),
    (104, 7, 76000, '2026-02-15'),
    (105, 4, 49500, '2026-03-03'),
    (106, 5, 64000, '2026-03-21'),
    (107, 7, 83000, '2026-04-08'),
    (108, 6, 39000, '2026-04-17'),
    (109, 8, 27500, '2026-05-05'),
    (110, 4, 53000, '2026-05-22'),
    (111, 5, 71000, '2026-06-11'),
    (112, 7, 92000, '2026-06-28'),
    (113, 6, 44500, '2026-07-14'),
    (114, 9, 36000, '2026-08-02'),
    (115, 5, 68500, '2026-08-19');

-- Quick verification queries inside MySQL Workbench
SELECT COUNT(*) AS employee_count FROM employees;
SELECT COUNT(*) AS sales_count FROM sales;
SELECT * FROM employees LIMIT 5;
SELECT * FROM sales LIMIT 5;
