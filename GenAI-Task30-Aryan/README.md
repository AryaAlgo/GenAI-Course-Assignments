# Assignment 30: Chat Groq RAG Application with Streamlit UI

## Overview
This submission builds a fast, grounded, multi-turn **Document Q&A RAG Application** powered by **Groq (`ChatGroq`)**, **LangChain**, **FAISS**, and **Streamlit** across all 6 parts (Tasks 1–11) of Assignment 30. Users can dynamically upload PDF or TXT documents in the Streamlit UI (or load the included sample manuals in `data/`), ask multi-turn follow-up questions with session history, inspect retrieved grounding chunks, and observe low-latency Groq responses.

## Folder Structure
```text
GenAI-Task30-Aryan/
├── app.py                             # Interactive Streamlit ChatGroq RAG UI (Tasks 7, 8 & 10)
├── rag_engine.py                      # Modular ChatGroq + LangChain + FAISS RAG backend
├── assignment30_chatgroq_rag.ipynb    # Step-by-step notebook (Tasks 1–6, 9 & 11 insights)
├── requirements.txt                   # Required Python & LangChain dependencies
├── .env.example                       # Environment template for GROQ_API_KEY & model config
├── .gitignore                         # Excludes .env and local caches
├── README.md                          # Documentation, setup & run instructions
└── data/                              # Sample multi-document PDF & TXT manuals
    ├── company_handbook.pdf           # 3-page NovaTech leave, stipend & engineering handbook PDF
    ├── company_notes.txt              # Engineering, hybrid work & security notes
    └── conversational_rag_runbook.txt # Conversational RAG, trimming & incident response runbook
```

## Tasks Covered
### Part 1 — Groq Setup & Basic Chat
1. **Task 1 (`ChatGroq` Setup):** Configures `GROQ_API_KEY` via environment variables and initializes `ChatGroq` in LangChain (`openai/gpt-oss-120b` default, switchable to `openai/gpt-oss-20b` or Enterprise `llama-3.3-70b-versatile`).
2. **Task 2 (Basic Chat):** Sends a prompt to `ChatGroq`, prints the response, and measures millisecond latency.

### Part 2 & Part 3 — RAG Backend Pipeline & Chain
3. **Task 3 (Document Loading & Splitting):** Loads PDF (`PyPDFLoader`) and TXT (`TextLoader`) documents and splits them with `RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=90)`.
4. **Task 4 (Embeddings & Vector Store):** Embeds chunks using local Hugging Face embeddings (`sentence-transformers/all-MiniLM-L6-v2`, switchable to OpenAI or Ollama), indexes them in **FAISS**, and exposes a retriever.
5. **Task 5 (RAG Prompt Template):** Builds a `ChatPromptTemplate` injecting `{context}`, `{chat_history}` (`MessagesPlaceholder`), and `{question}` with strict context-only grounding rules.
6. **Task 6 (Build RAG Chain):** Connects `User Question -> Retriever -> Context -> Prompt -> ChatGroq -> Answer` via LCEL and tests multiple factual questions.

### Part 4 — Streamlit UI
7. **Task 7 (Streamlit Chat Interface):** `app.py` provides a multi-file PDF/TXT uploader, `st.chat_input`, `st.chat_message` display for user/assistant turns, and `st.session_state` conversation memory.
8. **Task 8 (Integrate RAG Backend with UI):** Connects the uploaded/sample FAISS index and `ChatGroqRAGEngine` to the chat UI, showing per-turn latency and expandable retrieved source excerpts.

### Part 5 & Part 6 — Testing, Final Deliverable & Insights
9. **Task 9 (Multi-Turn Chat Testing):** Evaluates an initial factual question, a follow-up referencing the previous turn, and an out-of-context question confirming grounded refusal and preserved history.
10. **Task 10 (Final ChatGroq RAG App):** Dynamic PDF/TXT loading, fast Groq responses, multi-turn history with query rewriting, and graceful error handling.
11. **Task 11 (Observations & Insights):** Answers why Groq suits RAG chatbots, Groq RAG vs. OpenAI RAG, and Streamlit's role in rapid GenAI prototyping.

## How to Run Locally
1. Install dependencies & configure your Groq API key (free at [console.groq.com](https://console.groq.com)):
   ```bash
   pip3 install -r requirements.txt
   cp .env.example .env
   # Edit .env and add your GROQ_API_KEY
   ```
2. Launch the **Streamlit ChatGroq RAG App** (Tasks 7, 8 & 10):
   ```bash
   streamlit run app.py
   ```
   - Upload any `.pdf` or `.txt` files in the sidebar and click **Index Uploads** — or click **Load Sample Docs** to test immediately with `data/`.
3. Execute and save live outputs inside the notebook (Tasks 1–6, 9 & 11):
   ```bash
   jupyter nbconvert --to notebook --execute --inplace assignment30_chatgroq_rag.ipynb
   ```
