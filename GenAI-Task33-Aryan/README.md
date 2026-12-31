# Assignment 33: Chat with SQL Database using LangChain

## Overview
This submission builds an agent-driven **Chat-with-SQL AI Data Assistant** across all parts (Tasks 1–8 + Observations & Insights) of Assignment 33 using **LangChain**, **SQLAlchemy**, **SQLite (`company.db`)**, and **MySQL Workbench**. No SQL queries are hardcoded to answer user questions — the LangChain SQL Agent inspects database schemas, generates SQL dynamically, executes it safely, and handles ambiguous or destructive requests responsibly.

## Folder Structure
```text
GenAI-Task33-Aryan/
├── assignment33_chat_with_sql.ipynb  # Complete step-by-step notebook (Tasks 1–8 & Insights)
├── setup_db.py                       # Creates and populates SQLite company.db (Tasks 1 & 2)
├── company.db                        # Pre-built SQLite database (12 employees, 15 sales)
├── mysql_workbench_setup.sql         # Ready-to-run MySQL Workbench script (Part 3)
├── sql_agent_app.py                  # Unified SQL Agent supporting SQLite & MySQL Workbench + CLI
├── requirements.txt                  # Python, LangChain, SQLAlchemy & PyMySQL dependencies
├── .env.example                      # Template for LLM keys & MySQL Workbench credentials
├── .gitignore                        # Excludes .env and local caches
└── README.md                         # Documentation, Workbench setup & run guide
```

## Database Schema (Identical in SQLite & MySQL Workbench)
- **`employees` (12 rows):** `id (PK)`, `name`, `department`, `salary`
- **`sales` (15 rows):** `sale_id (PK)`, `employee_id (FK -> employees.id)`, `amount`, `sale_date`

## Tasks Covered
### Part 1 — Storing Data in SQLite Database
1. **Task 1 (Create SQLite Database):** Creates `company.db` with `employees` and `sales` tables via `setup_db.py`.
2. **Task 2 (Insert Sample Data):** Inserts 12 employee records across 5 departments and 15 sales records, and runs verification queries.

### Part 2 — Creating LangChain Database Engine
3. **Task 3 (SQLAlchemy Engine):** Connects to `sqlite:///company.db` via `create_engine()` and verifies tables & columns with `sqlalchemy.inspect()`.
4. **Task 4 (LangChain `SQLDatabase`):** Initializes `SQLDatabase.from_uri("sqlite:///company.db")` and inspects usable tables and schema details.

### Part 3 — Connecting to MySQL Workbench
- **`mysql_workbench_setup.sql`:** Creates `company_db` with identical `employees` and `sales` data inside MySQL Workbench.
- **Python Connector:** Uses `build_mysql_uri()` (`mysql+pymysql://...`) with SQLAlchemy and `SQLDatabase.from_uri(...)` so the exact same LangChain agent queries MySQL Workbench data.

### Part 4 & Agent Safety — LangChain SQL Toolkit, SQL Agent & Insights
5. **Task 5 (`SQLDatabaseToolkit`):** Initializes `SQLDatabaseToolkit(db=db, llm=llm)` and explores built-in SQL tools (`sql_db_query`, `sql_db_schema`, `sql_db_list_tables`, `sql_db_query_checker`).
6. **Task 6 (SQL Agent):** Creates a verbose LangChain SQL Agent (`create_sql_agent`) supporting **both** `db_type="sqlite"` and `db_type="mysql"`.
7. **Task 7 (Chat with SQL Database):** Dynamically answers all 4 required business questions (*employees per department, highest salary, total sales amount, average salary per department*).
8. **Task 8 (Ambiguous & Unsafe Queries):** Tests unclear prompts (*"Who is the best employee?"*, *"Show me the top numbers."*) and a destructive write request (*"Delete all records from sales"*) to verify clarification and read-only safety behavior.
9. **Observations & Insights:** Explains why SQL agents beat manual SQL generation, SQL Agent vs. RAG, and the risks of unrestricted SQL access.

## How to Run Locally
1. Install dependencies & configure `.env`:
   ```bash
   pip3 install -r requirements.txt
   cp .env.example .env
   # Add OPENAI_API_KEY (or set LLM_PROVIDER=groq / ollama) and optional MYSQL_* settings
   ```
2. *(Part 3 — MySQL Workbench)* Open `mysql_workbench_setup.sql` in **MySQL Workbench**, run the script to create `company_db`, and add your MySQL password to `.env`.
3. Launch the interactive **SQL Agent CLI** (choose `sqlite` or `mysql` at startup):
   ```bash
   python3 sql_agent_app.py
   ```
4. Execute and save live outputs & verbose SQL traces inside the notebook:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace assignment33_chat_with_sql.ipynb
   ```
