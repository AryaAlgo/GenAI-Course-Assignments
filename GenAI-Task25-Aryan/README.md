# Assignment 25: Prompting & LangChain Chains

## Overview
This submission implements a modular Generative AI architecture across all 4 parts (Tasks 1–10) of Assignment 25 using **LangChain** and **Pydantic** only. It reuses the `.txt`, `.csv`, and `.pdf` knowledge-base documents from earlier assignments (`data/`), loads and chunks them into a **FAISS** vector store, and demonstrates Prompt Templates, Message Prompt Templates, Pydantic Structured Output with Retry/Fallback validation, Simple / Conditional / Parallel Chains, and **Runnables + LCEL**.

## Folder Structure
```text
GenAI-Task25-Aryan/
├── assignment25_prompting_chains.ipynb  # Complete notebook covering Setup & Tasks 1–10
├── schemas.py                           # Pydantic Answer(BaseModel) schema & field validators
├── chains_pipeline.py                   # Modular LangChain + LCEL chains & retry/fallback helpers
├── requirements.txt                     # Python dependencies (LangChain, Pydantic, FAISS)
├── .env.example                         # Environment template (supports OpenAI or local Ollama)
├── .gitignore                           # Excludes .env and local caches
├── README.md                            # Documentation & execution guide
└── data/                                # Reused knowledge base from previous GenAI assignments
    ├── company_notes.txt                # Engineering & hybrid work notes
    ├── employees_directory.csv          # 8-row company employee directory
    └── company_handbook.pdf             # 3-page leave, stipend & deployment handbook PDF
```

## Tasks Covered
### Part 1 — Prompt Templates
1. **Task 1 (`PromptTemplate`):** Creates a dynamic prompt with system instruction + `{question}` placeholder and tests multiple user inputs.
2. **Task 2 (`ChatPromptTemplate` & Message Templates):** Uses `SystemMessagePromptTemplate`, few-shot `HumanMessage` / `AIMessage`, and `HumanMessagePromptTemplate`, with a direct comparison against `PromptTemplate`.

### Part 2 — Structured Output using Pydantic
3. **Task 3 (Pydantic Output Schema):** Defines `Answer(BaseModel)` (`answer: str`, `confidence: float`, `source: str` with `0.0 <= confidence <= 1.0` validation) in `schemas.py` and pairs it with `PydanticOutputParser`.
4. **Task 4 (Validation & Error Handling):** Demonstrates catching malformed JSON, out-of-range confidence, and missing fields, followed by automatic LLM retry with validation feedback and a graceful structured `Answer` fallback (`parse_with_retry_and_fallback`).

### Part 3 — Chains in LangChain
5. **Task 5 (Simple Chain):** Executes a basic `Prompt | LLM | StrOutputParser` chain.
6. **Task 6 (Conditional Chain):** Uses `RunnableBranch` to classify queries and route factual company questions to FAISS RAG retrieval while sending general/creative prompts directly to the LLM.
7. **Task 7 (Parallel Chain):** Uses `RunnableParallel` to concurrently generate an `answer`, a 1-sentence `summary`, and `follow_up_questions` from the same retrieved context and combine all outputs.

### Part 4 — Runnables & LCEL
8. **Task 8 (Runnables Basics):** Wraps Python helpers with `RunnableLambda`, preserves inputs via `RunnablePassthrough` / `RunnablePassthrough.assign`, and composes steps with LCEL pipe (`|`) syntax.
9. **Task 9 (LCEL-Based RAG Chain):** Builds `Retriever | Prompt | LLM | Output Parser` (both `PydanticOutputParser` structured and `StrOutputParser` text variants) and evaluates it across 4 user queries.
10. **Task 10 (Observations & Insights):** Answers why structured output matters, LCEL's advantages over traditional chains, and when to choose parallel vs. conditional chains.

## How to Run Locally
1. Install dependencies:
   ```bash
   pip3 install -r requirements.txt
   ```
2. Configure `.env` (either OpenAI or local Ollama):
   ```bash
   cp .env.example .env
   # Add your OPENAI_API_KEY, OR set LLM_PROVIDER=ollama (with `ollama serve` running)
   ```
3. Execute the notebook to render all live outputs, or run the modular pipeline script directly:
   ```bash
   python3 chains_pipeline.py
   jupyter nbconvert --to notebook --execute --inplace assignment25_prompting_chains.ipynb
   ```
