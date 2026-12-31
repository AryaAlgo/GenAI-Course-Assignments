# Assignment 36: HuggingFace Integration with LangChain

## Overview
This submission integrates open-source **HuggingFace** models with **LangChain** (`HuggingFaceEndpoint`, `ChatHuggingFace`, and optional local `HuggingFacePipeline`) so teams can replace closed-source LLM APIs like OpenAI seamlessly inside standard LCEL chains.

## Folder Structure
```text
GenAI-Task36-Aryan/
├── assignment36_huggingface_integration.ipynb  # Complete step-by-step notebook covering all 3 sections
├── hf_langchain_integration.py                 # Reusable HuggingFace + LangChain wrappers, chains & CLI
├── requirements.txt                            # Python, HuggingFace & LangChain dependencies
├── .env.example                                # Template for HUGGINGFACEHUB_API_TOKEN & model IDs
├── .gitignore                                  # Excludes .env and local caches
└── README.md                                   # Setup, token configuration & run instructions
```

## Sections Covered
1. **Getting Started with HuggingFace Models:**
   - Connects to an open-source HuggingFace model (`mistralai/Mistral-7B-Instruct-v0.3` via `InferenceClient`, plus an optional local `google/flan-t5-base` snippet).
   - Generates a response for a simple prompt and documents output quality observations.
2. **HuggingFace with LangChain:**
   - Integrates HuggingFace using LangChain's `HuggingFaceEndpoint` and `ChatHuggingFace` wrappers (`langchain_huggingface`).
   - Demonstrates drop-in replacement of `ChatOpenAI` with HuggingFace inside an LCEL chain (`PromptTemplate | llm | StrOutputParser()`).
   - Tests the HuggingFace chain across 4 diverse prompts (RAG, Python, Machine Learning, AI Architecture).
3. **`ChatPromptTemplate` with HuggingFace:**
   - Builds a `ChatPromptTemplate` with explicit `system` and `human` messages.
   - Generates structured responses via `ChatHuggingFace`.
   - Compares `ChatPromptTemplate` vs. normal `PromptTemplate` both live side-by-side and in a conceptual summary table.

## How to Run Locally
1. Create a free HuggingFace Read token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
2. Install dependencies & configure `.env`:
   ```bash
   pip3 install -r requirements.txt
   cp .env.example .env
   # Edit .env and paste your token into HUGGINGFACEHUB_API_TOKEN
   ```
3. Execute and save all live outputs inside the notebook:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace assignment36_huggingface_integration.ipynb
   ```
4. Or chat interactively with your HuggingFace model in Terminal:
   ```bash
   python3 hf_langchain_integration.py
   ```
