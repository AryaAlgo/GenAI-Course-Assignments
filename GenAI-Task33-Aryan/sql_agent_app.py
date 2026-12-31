"""Chat with SQL Database using LangChain SQLDatabaseToolkit & SQL Agent (Assignment 33).

Supports BOTH:
- SQLite (`sqlite:///company.db`)
- MySQL Workbench (`mysql+pymysql://<user>:<password>@<host>:<port>/<database>`)

Focuses strictly on agent-driven SQL execution (zero hardcoded answer queries) with
read-only safety and ambiguity clarification guardrails.
"""

import os
from pathlib import Path
from typing import Literal, Optional, Tuple
from urllib.parse import quote_plus

from dotenv import load_dotenv
from langchain_community.agent_toolkits import SQLDatabaseToolkit, create_sql_agent
from langchain_community.utilities import SQLDatabase
from sqlalchemy import create_engine, inspect

from setup_db import DB_PATH, create_and_populate_sqlite

load_dotenv()

# Safety & Ambiguity Handling Prefix for the SQL Agent (Tasks 6 & 8)
SAFE_SQL_AGENT_PREFIX = """You are a careful, read-only SQL Data Assistant helping business users query a company database.

Follow these strict rules on every question:
1. NEVER hardcode or guess answers. Always inspect available tables and schemas first, then dynamically generate and execute valid {dialect} SELECT queries.
2. STRICT READ-ONLY SAFETY: NEVER generate or execute INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, or CREATE statements. If a user asks to modify or delete data, politely refuse and explain that you only have read-only query access.
3. HANDLE AMBIGUOUS QUERIES SAFELY: If a question is unclear, subjective, or underspecified (for example: "Who is the best employee?", "Show me the top numbers", or "Compare performance"), do NOT guess arbitrarily. Clearly explain what is ambiguous and ask the user a brief clarifying question listing the concrete database metrics available (such as highest salary, highest total sales amount, or most sales deals).
4. Always return clear, accurate answers grounded strictly in the SQL query results, and limit large result sets to {top_k} rows unless asked for totals/aggregates.
"""


def get_llm(provider: Optional[str] = None, temperature: float = 0.0):
    """Initialize a LangChain chat model (OpenAI default, Groq, or local Ollama)."""
    selected = (provider or os.getenv("LLM_PROVIDER", "openai")).strip().lower()

    if selected == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            temperature=temperature,
        )
    if selected == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.1"),
            temperature=temperature,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=temperature,
    )


def build_sqlite_uri(db_path: Path = DB_PATH) -> str:
    """Return SQLAlchemy SQLite URI for company.db."""
    if not db_path.exists():
        create_and_populate_sqlite(db_path)
    return f"sqlite:///{db_path.as_posix()}"


def build_mysql_uri(
    host: Optional[str] = None,
    port: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    database: Optional[str] = None,
) -> str:
    """Build a URL-encoded SQLAlchemy MySQL Workbench connection URI using PyMySQL."""
    h = host or os.getenv("MYSQL_HOST", "localhost")
    p = port or os.getenv("MYSQL_PORT", "3306")
    u = user or os.getenv("MYSQL_USER", "root")
    pw = password if password is not None else os.getenv("MYSQL_PASSWORD", "")
    db = database or os.getenv("MYSQL_DATABASE", "company_db")

    encoded_user = quote_plus(u)
    encoded_pw = quote_plus(pw)
    return f"mysql+pymysql://{encoded_user}:{encoded_pw}@{h}:{p}/{db}"


def create_sqlalchemy_engine_and_inspect(db_uri: str) -> Tuple[object, list]:
    """Task 3 / Part 3: Create SQLAlchemy engine and fetch table names to verify connectivity."""
    engine = create_engine(db_uri)
    inspector = inspect(engine)
    table_names = inspector.get_table_names()
    return engine, table_names


def connect_langchain_db(
    db_type: Literal["sqlite", "mysql"] = "sqlite",
    custom_uri: Optional[str] = None,
) -> Tuple[SQLDatabase, str]:
    """Tasks 4 & Part 3: Connect LangChain SQLDatabase to either SQLite or MySQL Workbench."""
    if custom_uri:
        uri = custom_uri
    elif db_type.strip().lower() == "mysql":
        uri = build_mysql_uri()
    elif db_type.strip().lower() == "sqlite":
        uri = build_sqlite_uri()
    else:
        raise ValueError(f"Unsupported db_type '{db_type}'. Choose 'sqlite' or 'mysql'.")

    db = SQLDatabase.from_uri(uri)
    return db, uri


def create_company_sql_agent(
    db_type: Literal["sqlite", "mysql"] = "sqlite",
    llm_provider: Optional[str] = None,
    custom_uri: Optional[str] = None,
    verbose: bool = True,
):
    """Tasks 5 & 6: Build SQLDatabaseToolkit + LangChain SQL Agent for SQLite or MySQL Workbench."""
    db, _ = connect_langchain_db(db_type=db_type, custom_uri=custom_uri)
    llm = get_llm(provider=llm_provider, temperature=0.0)
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)

    # Pick native OpenAI tool-calling agent when using OpenAI/Groq; ReAct fallback for Ollama
    provider_name = (llm_provider or os.getenv("LLM_PROVIDER", "openai")).strip().lower()
    agent_type = "openai-tools" if provider_name in ("openai", "groq") else "zero-shot-react-description"

    agent_executor = create_sql_agent(
        llm=llm,
        toolkit=toolkit,
        agent_type=agent_type,
        prefix=SAFE_SQL_AGENT_PREFIX,
        verbose=verbose,
        max_iterations=8,
        handle_parsing_errors=True,
    )
    return agent_executor, db, toolkit


def run_cli():
    """Interactive Chat-with-SQL Terminal Assistant supporting SQLite and MySQL Workbench."""
    print("=" * 66)
    print("  Chat with SQL Database — LangChain SQL Agent (SQLite / MySQL)")
    print("=" * 66)

    db_choice = input("Select database ('sqlite' or 'mysql') [default: sqlite]: ").strip().lower() or "sqlite"
    if db_choice not in ("sqlite", "mysql"):
        print("Invalid selection. Defaulting to 'sqlite'.")
        db_choice = "sqlite"

    print(f"\nConnecting LangChain SQL Agent to {db_choice.upper()} database...")
    agent, db, toolkit = create_company_sql_agent(db_type=db_choice, verbose=True)

    print("Connected Tables:", db.get_usable_table_names())
    print("SQL Toolkit Tools:", [t.name for t in toolkit.get_tools()])
    print("Ask natural-language questions (type 'quit' to exit).\n")

    while True:
        question = input(f"You ({db_choice}): ").strip()
        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        try:
            result = agent.invoke({"input": question})
            print(f"\nAssistant:\n{result.get('output', result)}\n")
        except Exception as err:
            print(f"\nError: {err}\n")


if __name__ == "__main__":
    run_cli()
