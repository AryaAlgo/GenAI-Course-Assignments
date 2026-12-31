# Assignment 29: Q&A Chatbot Application (OpenAI & Ollama)

## Overview
This submission builds a pure conversational Q&A chatbot application across all 4 parts (Tasks 1–9) of Assignment 29 using **LangChain**, **OpenAI** (cloud-based LLM), and **Ollama** (local open-source `llama3`) — with no RAG required. It lets users switch seamlessly between online API-based inference and offline local inference via both a **Streamlit Web UI (`app.py`)** and a **Terminal CLI (`qa_engine.py`)**.

## Folder Structure
```text
GenAI-Task29-Aryan/
├── assignment29_openai_ollama_qa.ipynb  # Step-by-step notebook covering Parts 1–4 (Tasks 1–9)
├── qa_engine.py                         # Unified model-switch engine (`get_answer`) & interactive CLI
├── app.py                               # Simple Streamlit Q&A UI with OpenAI/Ollama toggle
├── requirements.txt                     # Python & LangChain dependencies
├── .env.example                         # Environment template for OpenAI & Ollama settings
├── .gitignore                           # Excludes .env and local caches
└── README.md                            # Setup, run instructions & task breakdown
```

## Tasks Covered
### Part 1 — Q&A Chatbot using OpenAI
1. **Task 1 (OpenAI Setup):** Loads `OPENAI_API_KEY` from environment variables and initializes `ChatOpenAI(model="gpt-4o-mini")`.
2. **Task 2 (Basic OpenAI Q&A Chatbot):** Builds a `ChatPromptTemplate` (System + Human) and tests 5 distinct questions while recording response latency.
3. **Task 3 (Multi-Turn Q&A — Optional):** Maintains conversation history via `MessagesPlaceholder` and tests contextual follow-up turns.

### Part 2 — Q&A Chatbot using Ollama (Open-Source Model)
4. **Task 4 (Ollama Setup):** Documents local Ollama installation (`ollama pull llama3`) and verifies the local daemon via `verify_ollama_running()`.
5. **Task 5 (Ollama Chat Model with LangChain):** Initializes `ChatOllama(model="llama3")`, reuses the exact same `ChatPromptTemplate`, and runs the same 5 questions with latency tracking.
6. **Task 6 (Compare OpenAI vs. Ollama):** Compares Response Quality, Latency, Cost, and Privacy side-by-side.

### Part 3 — Unified Q&A Chatbot App
7. **Task 7 (Model Switch Logic):** Implements `get_answer(question, model_type="openai")` in `qa_engine.py` supporting `"openai"` and `"ollama"`.
8. **Task 8 (Simple Chatbot App — CLI & Streamlit):**
   - **Streamlit UI (`app.py`):** Clean chat interface with sidebar OpenAI/Ollama switcher, optional multi-turn memory, live status indicators, and latency readouts.
   - **Terminal CLI (`qa_engine.py`):** Lightweight CLI supporting `/switch` and `/clear` commands.

### Part 4 — Observations & Insights
9. **Task 9 (Conceptual Questions):** Covers when to prefer OpenAI vs. open-source models, production trade-offs, and cost/scalability considerations.

## How to Run Locally
1. Install Python dependencies & configure `.env`:
   ```bash
   pip3 install -r requirements.txt
   cp .env.example .env
   # Edit .env and add your OPENAI_API_KEY
   ```
2. Start local Ollama & pull `llama3`:
   ```bash
   brew install ollama   # Skip if already installed
   ollama serve &
   ollama pull llama3
   ```
3. Launch the **Streamlit Q&A App** (Task 8):
   ```bash
   streamlit run app.py
   ```
4. Or run the **Terminal CLI Chatbot** (Task 8):
   ```bash
   python3 qa_engine.py
   ```
5. Execute and save live outputs inside the notebook:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace assignment29_openai_ollama_qa.ipynb
   ```
