# Assignment 35: Text-to-Math Agent (LangChain + Streamlit Session State)

## Overview
This submission builds a step-by-step **Text-to-Math Problem Solver Agent** using **LangChain** and **Streamlit** across all 3 tasks of Assignment 35. The agent translates natural-language arithmetic word problems, percentage calculations, and simple algebra equations into deterministic tool calls (`calculator` and `algebra_solver`) while preserving multi-turn math context via `st.session_state`.

## Folder Structure
```text
GenAI-Task35-Aryan/
├── app.py                                 # Streamlit Text-to-Math App using st.session_state (Task 3)
├── math_agent.py                          # LangChain TextToMathAgent & @tool wrappers (Task 2)
├── math_core.py                           # Safe AST calculator & linear/quadratic algebra solver
├── assignment35_text_to_math_agent.ipynb  # Complete notebook covering Tasks 1, 2 & 3
├── requirements.txt                       # Python, LangChain & Streamlit dependencies
├── .env.example                           # Environment template (OpenAI / Ollama / HuggingFace)
├── .gitignore                             # Excludes .env and local caches
└── README.md                              # Setup, usage & task breakdown
```

## Tasks Covered
1. **Task 1 (Text-to-Math Agent Overview):** Explains what a Text-to-Math problem is, why tool-augmented agents outperform standalone LLMs for math reasoning, and contrasts normal LLM output vs. agent-based reasoning.
2. **Task 2 (Build Text-to-Math Agent):** Implements `TextToMathAgent` in `math_agent.py` with:
   - Safe AST **`calculator`** tool (arithmetic, shorthand percentages like `15%`, powers, `sqrt`, rounding)
   - Deterministic **`algebra_solver`** tool (single-variable linear & quadratic equations like `4x + 9 = 37` or `x^2 - 5x + 6 = 0`)
   - Switchable LLM backends (**OpenAI**, **Ollama**, or **HuggingFace** via `LLM_PROVIDER`)
   - Tested on arithmetic word problems, percentage problems, and simple algebra.
3. **Task 3 (Streamlit App with `st.session_state`):** Implements `app.py` using `st.session_state.messages` and `st.session_state.qa_history` to maintain full conversation history, store previous questions & answers in a dedicated sidebar history panel, preserve math context across follow-up turns (e.g., *"Now divide that result among 4 people"*), and display expandable step-by-step tool calculations.

## How to Run Locally
1. Install dependencies & configure `.env`:
   ```bash
   pip3 install -r requirements.txt
   cp .env.example .env
   # Add OPENAI_API_KEY (or set LLM_PROVIDER=ollama / huggingface)
   ```
2. Launch the **Streamlit Text-to-Math App** (Task 3):
   ```bash
   streamlit run app.py
   ```
3. Or test interactively in Terminal:
   ```bash
   python3 math_agent.py
   ```
4. Execute and save live outputs inside the notebook:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace assignment35_text_to_math_agent.ipynb
   ```
