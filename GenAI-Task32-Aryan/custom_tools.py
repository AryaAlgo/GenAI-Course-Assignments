"""Built-in LangChain Tools, Custom Tools & Custom Toolkit (Assignment 32 — Parts 1 & 2).

Includes:
- Task 2: Built-in LangChain tools (WikipediaQueryRun, DuckDuckGoSearchRun, PythonAstREPLTool)
- Task 3: Custom `@tool` `company_policy_lookup(query: str) -> str`
- Task 4: Custom `NovaTechToolkit(BaseToolkit)` grouping policy lookup, read-only SQLite
          database query, date/time tool, and safe calculator tool.
"""

import ast
import datetime
import math
import operator
import os
import sqlite3
from pathlib import Path
from typing import List

from langchain_core.tools import BaseTool, BaseToolkit, tool

DB_PATH = Path(__file__).resolve().parent / "company.db"

# Structured company policy knowledge base (used by Task 3 custom tool)
COMPANY_POLICIES = {
    "leave": (
        "Leave Policy: Full-time NovaTech employees receive 20 days of paid annual leave, "
        "10 days of sick leave, and 12 public holidays per calendar year. Requests for 3 or "
        "more consecutive leave days must be submitted at least 7 days in advance via the HR portal."
    ),
    "stipend": (
        "Learning & Certification Stipend: Every engineer is eligible for Rs. 50,000 per year "
        "for online courses, technical books, cloud sandboxes, and AI conferences. Receipts must "
        "be uploaded within 30 days of purchase for reimbursement."
    ),
    "hybrid": (
        "Hybrid Work Policy: Core collaboration hours are 10:30 AM to 4:30 PM IST (Monday–Friday). "
        "Engineers work from the Bengaluru or Hyderabad offices on Tuesdays and Thursdays; "
        "Mondays, Wednesdays, and Fridays are remote-friendly."
    ),
    "security": (
        "Security & Data Hygiene Policy: Never commit API keys, database credentials, or customer "
        "PII to Git repositories. Confidential documents must be scanned for PII before vector indexing."
    ),
    "incident": (
        "Incident Escalation SLA: Severity-1 outages must be acknowledged within 15 minutes and "
        "escalated to the Platform Engineering Lead if unresolved after 45 minutes. Post-incident "
        "reviews must be published within 48 hours."
    ),
    "travel": (
        "Travel & Expense Policy: Economy domestic flights and hotels up to Rs. 6,500 per night "
        "are pre-approved for client visits. Daily meal allowance is Rs. 1,500 per day."
    ),
}

# Safe AST operators for deterministic arithmetic evaluation
_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "pow": pow,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "ceil": math.ceil,
    "floor": math.floor,
}


def _eval_math_node(node):
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        return _SAFE_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return _SAFE_UNARY_OPS[type(node.op)](_eval_math_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        args = [_eval_math_node(arg) for arg in node.args]
        return _SAFE_FUNCS[node.func.id](*args)
    if isinstance(node, ast.Name) and node.id in ("pi", "e"):
        return getattr(math, node.id)
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def ensure_company_db(db_path: Path = DB_PATH) -> Path:
    """Ensure company.db exists with sample employees and projects tables."""
    if db_path.exists():
        return db_path

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS employees (
            emp_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            role TEXT NOT NULL,
            location TEXT NOT NULL,
            annual_salary_inr INTEGER NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS projects (
            project_id TEXT PRIMARY KEY,
            project_name TEXT NOT NULL,
            owner_emp_id TEXT NOT NULL,
            budget_inr INTEGER NOT NULL,
            status TEXT NOT NULL
        )
        """
    )
    cur.executemany(
        "INSERT OR IGNORE INTO employees VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("EMP-101", "Aarav Sharma", "AI Engineering", "Senior GenAI Engineer", "Bengaluru", 2400000),
            ("EMP-102", "Priya Nair", "Data Science", "Lead Data Scientist", "Hyderabad", 2600000),
            ("EMP-103", "Rohan Verma", "Platform Engineering", "MLOps Engineer", "Bengaluru", 2100000),
            ("EMP-104", "Ananya Iyer", "Product", "AI Product Manager", "Mumbai", 2500000),
            ("EMP-105", "Kabir Mehta", "AI Engineering", "NLP Engineer", "Pune", 1950000),
            ("EMP-106", "Sneha Kulkarni", "Data Engineering", "Data Pipeline Architect", "Hyderabad", 2300000),
        ],
    )
    cur.executemany(
        "INSERT OR IGNORE INTO projects VALUES (?, ?, ?, ?, ?)",
        [
            ("PRJ-01", "Enterprise PDF RAG Assistant", "EMP-101", 1200000, "Active"),
            ("PRJ-02", "Customer Support ReAct Agent", "EMP-105", 950000, "Active"),
            ("PRJ-03", "Realtime Telemetry Pipeline", "EMP-103", 800000, "Completed"),
            ("PRJ-04", "Forecasting Analytics Suite", "EMP-102", 1500000, "Active"),
        ],
    )
    conn.commit()
    conn.close()
    return db_path


# ---------------------------------------------------------------------------
# Task 2: Built-in LangChain Tools (Wikipedia, Web Search, Calculator/REPL)
# ---------------------------------------------------------------------------
def get_builtin_tools() -> dict:
    """Initialize 3 built-in LangChain tools: Wikipedia, Web Search, and Python Calculator."""
    from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
    from langchain_community.utilities import WikipediaAPIWrapper
    from langchain_experimental.tools import PythonAstREPLTool

    wiki_wrapper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=800)
    wikipedia_tool = WikipediaQueryRun(api_wrapper=wiki_wrapper)
    wikipedia_tool.name = "wikipedia_search"
    wikipedia_tool.description = (
        "Useful for answering factual or encyclopedic questions about people, places, "
        "history, science, and technology from Wikipedia. Input should be a clear search topic."
    )

    # Use Tavily if TAVILY_API_KEY is configured; otherwise default to free DuckDuckGoSearchRun
    if os.getenv("TAVILY_API_KEY", "").strip():
        try:
            from langchain_community.tools.tavily_search import TavilySearchResults

            web_search_tool = TavilySearchResults(max_results=3)
            web_search_tool.name = "web_search"
        except Exception:
            web_search_tool = DuckDuckGoSearchRun()
            web_search_tool.name = "web_search"
    else:
        web_search_tool = DuckDuckGoSearchRun()
        web_search_tool.name = "web_search"

    web_search_tool.description = (
        "Useful for searching current events or live information on the web. "
        "Input should be a concise search query."
    )

    python_calc_tool = PythonAstREPLTool()
    python_calc_tool.name = "python_calculator"
    python_calc_tool.description = (
        "Built-in Python AST calculator for evaluating mathematical expressions "
        "(for example: '(2400000 * 0.15) + 50000' or 'round(12500 / 12, 2)')."
    )

    return {
        "wikipedia": wikipedia_tool,
        "web_search": web_search_tool,
        "calculator": python_calc_tool,
    }


# ---------------------------------------------------------------------------
# Task 3: Custom Tool (`company_policy_lookup`)
# ---------------------------------------------------------------------------
@tool
def company_policy_lookup(query: str) -> str:
    """Returns NovaTech company policy information (leave, stipend, hybrid work, security, incident SLA, travel)."""
    q_lower = query.lower()
    keyword_map = {
        "leave": ["leave", "vacation", "holiday", "sick", "pto", "time off"],
        "stipend": ["stipend", "learning", "certification", "course", "book", "reimbursement", "conference"],
        "hybrid": ["hybrid", "remote", "office", "hours", "collaboration", "work from home", "wfh"],
        "security": ["security", "pii", "api key", "password", "git", "hygiene", "confidential"],
        "incident": ["incident", "sla", "outage", "severity", "sev-1", "on-call", "escalation"],
        "travel": ["travel", "flight", "hotel", "meal", "allowance", "expense"],
    }

    matched_sections = []
    for key, keywords in keyword_map.items():
        if any(kw in q_lower for kw in keywords):
            matched_sections.append(COMPANY_POLICIES[key])

    if matched_sections:
        return "\n".join(matched_sections)

    available = ", ".join(sorted(COMPANY_POLICIES.keys()))
    return (
        f"No exact policy matched '{query}'. Available company policy topics are: {available}. "
        "Try asking specifically about one of those topics."
    )


# ---------------------------------------------------------------------------
# Task 4: Additional Custom Tools + Custom Toolkit (`NovaTechToolkit`)
# ---------------------------------------------------------------------------
@tool
def employee_db_query(sql_query: str) -> str:
    """Execute a read-only SQLite SELECT query on company.db (tables: employees, projects).

    Schema:
    - employees(emp_id, name, department, role, location, annual_salary_inr)
    - projects(project_id, project_name, owner_emp_id, budget_inr, status)
    """
    cleaned = sql_query.strip().rstrip(";")
    if not cleaned.lower().startswith("select"):
        return "Error: Only read-only SELECT queries are permitted on company.db."

    forbidden = ("drop ", "delete ", "update ", "insert ", "alter ", "pragma ", "attach ")
    if any(tok in cleaned.lower() for tok in forbidden):
        return "Error: Modifying statements are blocked for safety."

    ensure_company_db(DB_PATH)
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(cleaned)
        rows = cur.fetchall()
        cols = [desc[0] for desc in cur.description] if cur.description else []
        conn.close()

        if not rows:
            return "Query executed successfully, but returned 0 rows."

        lines = [" | ".join(cols), "-" * 60]
        for row in rows[:20]:
            lines.append(" | ".join(str(val) for val in row))
        return "\n".join(lines)
    except sqlite3.Error as err:
        return f"SQLite query error: {err}"


@tool
def get_current_datetime(timezone_label: str = "IST") -> str:
    """Returns the current date, day of week, and time in IST (UTC+5:30) or UTC."""
    tz_clean = timezone_label.strip().upper()
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    if tz_clean == "UTC":
        dt = now_utc
        label = "UTC"
    else:
        ist = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
        dt = now_utc.astimezone(ist)
        label = "IST"
    return f"Current Date & Time ({label}): {dt.strftime('%A, %B %d, %Y — %I:%M:%S %p %Z')}"


@tool
def safe_calculator(expression: str) -> str:
    """Safely evaluate arithmetic and math expressions (e.g., '(2400000 * 0.12) + 50000' or 'sqrt(144) * 5')."""
    cleaned = expression.strip().replace("^", "**").replace(",", "")
    try:
        tree = ast.parse(cleaned, mode="eval")
        result = _eval_math_node(tree)
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        elif isinstance(result, float):
            result = round(result, 4)
        return f"{expression} = {result}"
    except Exception as err:
        return f"Calculation error for '{expression}': {err}"


class NovaTechToolkit(BaseToolkit):
    """Task 4: Custom LangChain Toolkit grouping company policy, database, datetime, and calculator tools."""

    include_calculator: bool = True

    def get_tools(self) -> List[BaseTool]:
        """Return all tools packaged inside the NovaTech custom toolkit."""
        tools: List[BaseTool] = [
            company_policy_lookup,
            employee_db_query,
            get_current_datetime,
        ]
        if self.include_calculator:
            tools.append(safe_calculator)
        return tools


if __name__ == "__main__":
    # Quick local sanity test of custom tools & toolkit (zero LLM calls)
    ensure_company_db()
    toolkit = NovaTechToolkit()
    print("NovaTechToolkit tools:", [t.name for t in toolkit.get_tools()])
    print("\n1. Policy Lookup:", company_policy_lookup.invoke("What is the learning stipend?"))
    print("\n2. Employee DB:\n" + employee_db_query.invoke("SELECT name, role, annual_salary_inr FROM employees WHERE department = 'AI Engineering'"))
    print("\n3. Current DateTime:", get_current_datetime.invoke("IST"))
    print("\n4. Safe Calculator:", safe_calculator.invoke("(2400000 * 0.10) + 50000"))
