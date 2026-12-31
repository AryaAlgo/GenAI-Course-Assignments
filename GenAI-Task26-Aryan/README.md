# Assignment 26: Groq API Chatbot, RAG & FastAPI Serving

## Overview
This submission builds a low-latency, production-style Generative AI backend powered by the **Groq Python SDK** (`llama-3.3-70b-versatile`), **FAISS RAG** (with local Hugging Face embeddings so only `GROQ_API_KEY` is required), and **FastAPI** — covering all 5 parts (Tasks 1–10) of Assignment 26.

## Folder Structure
```text
GenAI-Task26-Aryan/
├── main.py                              # FastAPI REST server: GET /health, POST /chat, Pydantic validation, logging
├── groq_service.py                      # Groq SDK setup, groq_chat(), structured RAG prompt template & FAISS RAG pipeline
├── test_api.py                          # End-to-end API validation script with latency & validation checks
├── assignment26_groq_rag_fastapi.ipynb  # Interactive notebook covering Tasks 1–4, API demo & Task 10 insights
├── requirements.txt                     # Python dependencies
├── .env.example                         # Environment template for GROQ_API_KEY & settings
├── .gitignore                           # Excludes .env and local caches
├── README.md                            # Setup, run, Swagger/Postman/curl test guide
└── data/                                # Reused knowledge base from earlier GenAI assignments
    ├── company_notes.txt                # Multi-section engineering & hybrid work notes
    ├── employees_directory.csv          # 8-row company employee directory
    └── company_handbook.pdf             # 3-page leave, stipend & deployment handbook PDF
```

## API Endpoints (`main.py`)

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Root status message with links to `/docs` and `/health` |
| `GET` | `/health` | Returns service health, configured model, API key status, and FAISS chunk count |
| `POST` | `/chat` | Accepts `{"query": "..."}` (and optional `"use_rag": true/false`, `"top_k": 3`) and returns `{"answer": "...", "mode": "...", "model": "...", "latency_ms": ..., "sources": [...]}` |
| `GET` | `/docs` | Auto-generated interactive Swagger UI documentation |

## Step-by-Step Setup & Run Guide

### 1. Install Dependencies & Set Groq API Key
```bash
pip3 install -r requirements.txt
cp .env.example .env
```
Open `.env` and paste your Groq API key from [console.groq.com](https://console.groq.com) into `GROQ_API_KEY`.

### 2. Test Core Groq Chat & RAG Directly (Optional)
```bash
python3 groq_service.py
```

### 3. Serve the FastAPI Backend Locally (Task 7)
```bash
uvicorn main:app --reload
```

### 4. Test Endpoints (Task 7 & Task 9)
- **Browser:** Open `http://127.0.0.1:8000/health`
- **Swagger UI:** Open `http://127.0.0.1:8000/docs` and try `POST /chat`
- **Postman / curl:**
  ```bash
  curl -X POST http://127.0.0.1:8000/chat     -H "Content-Type: application/json"     -d '{"query": "How many paid annual leave days do NovaTech employees receive?"}'
  ```
- **Automated End-to-End Validation Script (Task 9):**
  ```bash
  python3 test_api.py
  ```
- **Notebook (Tasks 1–4 & Task 10 Insights):**
  ```bash
  jupyter nbconvert --to notebook --execute --inplace assignment26_groq_rag_fastapi.ipynb
  ```
