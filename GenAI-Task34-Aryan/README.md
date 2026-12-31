# Assignment 34: Text Summarization using LangChain

## Overview
This submission implements and benchmarks all four LangChain text summarization strategies — **Prompt-Based**, **Stuff Chain**, **Map-Reduce Chain**, and **Refine Chain** — across all 5 parts (Tasks 1–14) of Assignment 34, complete with intermediate chunk summary analysis and a unified `summarize_document(text, method="map_reduce")` module.

## Folder Structure
```text
GenAI-Task34-Aryan/
├── assignment34_text_summarization.ipynb  # Complete step-by-step notebook (Tasks 1–14)
├── summarizer.py                          # Reusable summarize_document() module & interactive CLI
├── data/
│   └── enterprise_genai_report.txt        # Long 6-section technical report (~8,000+ chars) requiring chunking
├── requirements.txt                       # Python & LangChain dependencies
├── .env.example                           # Environment template (OpenAI / Groq / Ollama)
├── .gitignore                             # Excludes .env and local caches
└── README.md                              # Documentation, strategy summary & run instructions
```

## Tasks Covered
### Part 1 — Basic Text Summarisation using `PromptTemplate`
1. **Task 1 (Load & Prepare Text):** Loads `data/enterprise_genai_report.txt` via LangChain `TextLoader`, printing total character count (~8,000+ chars), word count, and sample preview.
2. **Task 2 (Prompt-Based Summarization):** Builds a `PromptTemplate` with a summarizer role instruction and `{text}` placeholder and invokes the LLM via LangChain.
3. **Task 3 (Prompt Variations):** Compares a **5–6 line short executive summary** against a **bullet-point summary**.

### Part 2 — Stuff Summarization Chain
4. **Task 4 (Conceptual):** Explains how Stuff works, when it is suitable, and its context-window limitations.
5. **Task 5 (Implement Stuff Chain):** Runs `load_summarize_chain(..., chain_type="stuff")` over the entire document.
6. **Task 6 (Comparison):** Compares Prompt-only vs. Stuff chain output quality, structure, and shared limitations.

### Part 3 — Map-Reduce Summarization Chain
7. **Task 7 (Conceptual):** Explains why large documents require Map-Reduce and how Map + Reduce steps operate.
8. **Task 8 (Implement Map-Reduce Chain):** Splits the report using `RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)` and executes `load_summarize_chain(..., chain_type="map_reduce")`.
9. **Task 9 (Analyze Map Outputs — Optional):** Captures and prints every chunk's intermediate Map summary (`return_intermediate_steps=True`) and analyzes how Reduce combines them.

### Part 4 — Refine Summarization Chain
10. **Task 10 (Conceptual):** Explains iterative Refine summarization and compares Map-Reduce vs. Refine.
11. **Task 11 (Implement Refine Chain):** Runs `load_summarize_chain(..., chain_type="refine", return_intermediate_steps=True)` across all chunks iteratively.
12. **Task 12 (Comparison of All 4 Methods):** Compares Prompt-based, Stuff, Map-Reduce, and Refine quantitatively (LLM calls, latency, length) and qualitatively (quality, coherence, long-document suitability).

### Part 5 — Mini Project: Document Summarizer & Insights
13. **Task 13 (`summarize_document` Function):** Implements `summarize_document(text, method="map_reduce")` in `summarizer.py` supporting `"prompt"`, `"stuff"`, `"map_reduce"`, and `"refine"`.
14. **Task 14 (Observations & Insights):** Summarizes the best strategy for very long documents, speed vs. quality trade-offs, and real-world use cases for each method.

## How to Run Locally
1. Install dependencies & configure `.env`:
   ```bash
   pip3 install -r requirements.txt
   cp .env.example .env
   # Add OPENAI_API_KEY (or set LLM_PROVIDER=groq with GROQ_API_KEY, or LLM_PROVIDER=ollama)
   ```
2. Run the interactive CLI summarizer (`summarizer.py`):
   ```bash
   python3 summarizer.py
   ```
3. Execute and save all live summaries & comparisons inside the notebook:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace assignment34_text_summarization.ipynb
   ```
