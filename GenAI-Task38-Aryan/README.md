# Assignment 38: CodeLlama with Ollama (Local AI Coding Assistant)

## Overview
This submission builds a 100% local, developer-focused **AI Coding Assistant** powered by **CodeLlama (`codellama:7b`)** on **Ollama**, integrated with **LangChain** (`ChatOllama`) and a clean **Streamlit** web application across both parts (Tasks 1–5) of Assignment 38.

## Folder Structure
```text
GenAI-Task38-Aryan/
├── app.py                               # Streamlit Code Assistant UI (Task 4)
├── prompts.py                           # Engineered structured prompt templates per task (Task 5)
├── codellama_assistant.py               # Ollama verification, 4 coding functions & CLI (Tasks 1–3)
├── assignment38_codellama_ollama.ipynb  # Step-by-step notebook covering Tasks 1–5
├── requirements.txt                     # Python, LangChain & Streamlit dependencies
├── .env.example                         # Local Ollama host & CodeLlama model tag template
├── .gitignore                           # Excludes .env and local caches
└── README.md                            # Setup, pull commands & run guide
```

## Tasks Covered
### Part 1 — Working with CodeLlama & Ollama
1. **Task 1 (Setup CodeLlama with Ollama):** Documents local Ollama installation (`ollama pull codellama:7b`) and verifies server + model readiness via `verify_ollama_codellama()`.
2. **Task 2 (Basic CodeLlama Interaction):** Uses LangChain's `ChatOllama` wrapper (`basic_codellama_prompt`) to test `"Write a Python function to check prime numbers"` and `"Explain this code"`.
3. **Task 3 (Code Assistant Features):** Implements 4 dedicated functions in `codellama_assistant.py`:
   - `generate_code(...)` — Code generation
   - `explain_code(...)` — Code explanation
   - `debug_code(...)` — Bug fixing & root-cause analysis
   - `optimize_code(...)` — Performance & readability optimization suggestions

### Part 2 — Building CodeLlama Application & Prompt Engineering
4. **Task 4 (Streamlit Code Assistant App):** `app.py` provides:
   - Dropdown (`st.selectbox`) for task type: `Generate Code`, `Explain Code`, `Debug Code`, `Optimize Code`
   - Multi-line text area (`st.text_area`) for code or prompt (plus optional traceback input for debugging)
   - Clear structured Markdown output display, latency readout, live Ollama status indicator, sample buttons, and session history.
5. **Task 5 (Prompt Engineering for CodeLlama):** Dedicated `ChatPromptTemplate` objects in `prompts.py` enforcing clear section headers, fenced code blocks, complexity analysis, and concise explanations for every task type.

## How to Run Locally
1. Install Ollama, start the server, and pull `codellama:7b`:
   ```bash
   brew install ollama        # Skip if already installed
   ollama serve &
   ollama pull codellama:7b
   ```
2. Install Python dependencies:
   ```bash
   pip3 install -r requirements.txt
   ```
3. Launch the **Streamlit CodeLlama Coding Assistant App** (Task 4):
   ```bash
   streamlit run app.py
   ```
4. Or run the **Terminal CLI** / execute the notebook:
   ```bash
   python3 codellama_assistant.py
   jupyter nbconvert --to notebook --execute --inplace assignment38_codellama_ollama.ipynb
   ```
