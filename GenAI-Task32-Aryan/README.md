# Assignment 32: AI Agents using LangChain

## Overview
This submission builds tool-augmented **AI Agents** across all 5 parts (Tasks 1–11) of Assignment 32 using **LangChain** and Python (supporting **OpenAI**, **Groq**, or **Ollama** via `.env`) — focusing purely on agent logic, tool calling, and ReAct reasoning traces with no UI overhead.

## Folder Structure
```text
GenAI-Task32-Aryan/
├── assignment32_langchain_agents.ipynb  # Complete step-by-step notebook covering Parts 1–5 (Tasks 1–11)
├── custom_tools.py                      # Built-in LangChain tools, custom @tool functions & NovaTechToolkit
├── ai_agent_assistant.py                # Tool-binding flow, ReAct AI Agent builder & interactive CLI
├── company.db                           # SQLite database (employees & projects tables) for database queries
├── requirements.txt                     # Python & LangChain dependencies
├── .env.example                         # Multi-provider environment template (OpenAI / Groq / Ollama / Tavily)
├── .gitignore                           # Excludes .env and local caches
└── README.md                            # Documentation, architecture & run instructions
```

## Tasks Covered
### Part 1 — Tools in AI Agents
1. **Task 1 (Understanding Tools):** Conceptual explanation of agent tools, why agents need them, and how agents differ from chatbots.
2. **Task 2 (Built-in Tools in LangChain):** Initializes and tests 3 built-in LangChain tools individually:
   - **Calculator:** `PythonAstREPLTool`
   - **Wikipedia:** `WikipediaQueryRun` (`WikipediaAPIWrapper`)
   - **Web Search:** `DuckDuckGoSearchRun` (automatically switches to `TavilySearchResults` if `TAVILY_API_KEY` is set)

### Part 2 — Creating Custom Tools & Toolkits
3. **Task 3 (Custom Tool):** Implements `@tool def company_policy_lookup(query: str) -> str` covering leave, learning stipend, hybrid work, security, incident SLA, and travel policies, tested independently.
4. **Task 4 (Custom Toolkit):** Implements `NovaTechToolkit(BaseToolkit)` grouping:
   - `company_policy_lookup` (policy knowledge lookup)
   - `employee_db_query` (safe read-only `SELECT` SQLite query tool over `company.db`)
   - `get_current_datetime` (current date/time in IST or UTC)
   - `safe_calculator` (AST-based deterministic math evaluator)

### Part 3 — Tool Binding & Tool Calling
5. **Task 5 (Tool Binding):** Binds tools to the LLM via `llm.bind_tools(tools)` and inspects tool-selection decisions.
6. **Task 6 (Tool Calling Flow):** Implements `run_tool_calling_flow()` demonstrating `User Query -> LLM -> Tool Selection -> Tool Execution -> Final Answer`, tested on single-tool queries (policy lookup, date/time) and a multi-tool query (SQLite DB + policy lookup + calculator).

### Part 4 — Creating a ReAct AI Agent
7. **Task 7 (ReAct Overview):** Explains ReAct (`Reason + Act`) and why iterative `Thought -> Action -> Observation` loops are powerful.
8. **Task 8 (Build a ReAct Agent):** Creates an explicit ReAct prompt and attaches all tools via `build_react_agent()` (using LangChain's `create_react_agent` + `AgentExecutor`, with a version-proof `TransparentReActExecutor` fallback for LangChain 1.x compatibility).
9. **Task 9 (Testing the ReAct Agent):** Tests a factual Wikipedia question, a calculation question, and a multi-step DB + GST math reasoning question with verbose reasoning traces.

### Part 5 — Mini Project: AI Agent Assistant & Insights
10. **Task 10 (AI Assistant Agent):** Packaged as both notebook demonstrations and an interactive Terminal CLI (`python3 ai_agent_assistant.py`) that automatically chooses tools across factual, policy, database, date/time, and math queries.
11. **Task 11 (Observations & Insights):** Concise written answers on benefits of tool-augmented agents, agent challenges, chains vs. agents, and when to use agents over RAG.

## How to Run Locally
1. Install dependencies & configure `.env`:
   ```bash
   pip3 install -r requirements.txt
   cp .env.example .env
   # Add OPENAI_API_KEY (or set LLM_PROVIDER=groq with GROQ_API_KEY, or LLM_PROVIDER=ollama)
   ```
2. Verify custom tools & SQLite database without any API call:
   ```bash
   python3 custom_tools.py
   ```
3. Launch the interactive **AI Assistant ReAct Agent** in Terminal (Task 10):
   ```bash
   python3 ai_agent_assistant.py
   ```
4. Execute and save all live outputs & ReAct reasoning traces inside the notebook:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace assignment32_langchain_agents.ipynb
   ```
