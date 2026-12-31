# Assignment 31: Conversational PDF Q&A Chatbot with Message History

## Overview
This submission builds a grounded, multi-turn **Conversational PDF Q&A Chatbot** across all 6 parts (Tasks 1–11) of Assignment 31 using **LangChain**, **`PyPDFLoader`**, **`RecursiveCharacterTextSplitter`**, **FAISS**, **`MessagesPlaceholder`**, and **`trim_messages`**. It includes a complete step-by-step notebook (`assignment31_conversational_pdf_rag.ipynb`), a reusable module & Terminal CLI (`pdf_rag_chatbot.py`), an optional **Streamlit PDF Chat UI (`app.py`)**, and 2 multi-page PDF manuals (8 pages total) in `data/`.

## Folder Structure
```text
GenAI-Task31-Aryan/
├── assignment31_conversational_pdf_rag.ipynb  # Complete notebook covering Parts 1–6 (Tasks 1–11)
├── pdf_rag_chatbot.py                         # Reusable ConversationalPDFChatbot module & CLI
├── app.py                                     # Optional Streamlit PDF Uploader & Chat UI (Task 10)
├── requirements.txt                           # Python & LangChain dependencies
├── .env.example                               # Environment template (OpenAI / Groq / Ollama)
├── .gitignore                                 # Excludes .env and local caches
├── README.md                                  # Documentation & run instructions
└── data/                                      # Multi-page PDF documents requiring chunking (8 pages)
    ├── novatech_ai_architecture_guide.pdf     # 5-page Enterprise AI, PDF RAG, security & SLA manual
    └── company_handbook.pdf                   # 3-page NovaTech leave, stipend & engineering handbook
```

## Tasks Covered
### Part 1 — PDF Ingestion & Preprocessing
1. **Task 1 (Load PDF Documents):** Loads all PDFs page-by-page using `PyPDFLoader` (`DirectoryLoader`), printing total pages (8) and sample page content.
2. **Task 2 (Text Splitting):** Splits PDF pages into overlapping chunks with `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)` while preserving source & page metadata.

### Part 2 — Embeddings & Vector Store
3. **Task 3 (Create Embeddings):** Generates dense embeddings for PDF chunks (defaults to local Hugging Face `sentence-transformers/all-MiniLM-L6-v2`, switchable to OpenAI or Ollama via `.env`).
4. **Task 4 (Vector Store Setup):** Stores PDF chunk embeddings in **FAISS** and exposes a similarity retriever (`k=4`).

### Part 3 — Conversational Prompt with Message History
5. **Task 5 (RAG Prompt Template):** Creates a `ChatPromptTemplate` with PDF-only grounding instructions (`"I don't know"` fallback + page citations), `MessagesPlaceholder(variable_name="chat_history")`, and `{question}`.

### Part 4 — Conversational RAG Chain
6. **Task 6 (Build Conversational RAG Chain):** Connects `User Question -> History-Aware Query Rewriter -> Retriever -> PDF Context -> Prompt + Message History -> LLM -> Answer`.
7. **Task 7 (Maintain Message History):** Stores `HumanMessage` and `AIMessage` after every turn in per-session `InMemoryChatMessageHistory` and injects them through `MessagesPlaceholder`.
8. **Task 8 (Trimming Chat History):** Uses LangChain's `trim_messages` (`strategy="last"`, `start_on="human"`) supporting both **max message count** (`token_counter=len`) and **approximate token length** (`approximate_token_counter`).

### Part 5 & Part 6 — Multi-Turn Testing, Final Chatbot & Insights
9. **Task 9 (Follow-Up Q&A Testing):** Evaluates an initial factual PDF question, a follow-up referencing the previous answer, a clarification question, and an out-of-PDF `"I don't know"` check confirming context preservation and strict PDF grounding.
10. **Task 10 (Final Chatbot Application):** Delivered as both `pdf_rag_chatbot.py` (reusable class + CLI) and `app.py` (Streamlit UI with dynamic multi-PDF uploader, history-trimming controls, rewritten-query display, and expandable PDF page citations).
11. **Task 11 (Observations & Insights):** Answers the 4 conceptual questions on PDF Q&A vs. conversational PDF Q&A, the role of message history, long memory vs. performance trade-offs, and how trimming affects answer quality.

## How to Run Locally
1. Install dependencies & configure `.env`:
   ```bash
   pip3 install -r requirements.txt
   cp .env.example .env
   # Add OPENAI_API_KEY (or set LLM_PROVIDER=groq with GROQ_API_KEY, or LLM_PROVIDER=ollama)
   ```
2. Launch the **Streamlit PDF Chat UI** (Task 10):
   ```bash
   streamlit run app.py
   ```
   - Upload any `.pdf` files in the sidebar and click **Index PDFs**, or click **Load Sample PDFs** to use `data/`.
3. Or run the **Terminal CLI Chatbot**:
   ```bash
   python3 pdf_rag_chatbot.py
   ```
4. Execute and save live outputs inside the notebook:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace assignment31_conversational_pdf_rag.ipynb
   ```
