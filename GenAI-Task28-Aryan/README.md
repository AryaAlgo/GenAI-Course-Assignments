# Assignment 28: Q&A RAG Chatbot with Message History

## Overview
This submission builds a grounded, multi-turn **Conversational Q&A RAG Assistant** across all 6 parts (Tasks 1–11) of Assignment 28 using **LangChain**, **`MessagesPlaceholder`**, **FAISS**, and **chat history trimming** (`trim_messages`). It includes a complete step-by-step notebook (`assignment28_conversational_rag.ipynb`), a reusable module & CLI (`conversational_rag.py`), and an optional **Streamlit Chat UI (`app.py`)**.

## Folder Structure
```text
GenAI-Task28-Aryan/
├── assignment28_conversational_rag.ipynb  # Complete notebook covering Parts 1–6 (Tasks 1–11)
├── conversational_rag.py                  # Reusable ConversationalRAGAssistant module & CLI
├── app.py                                 # Optional Streamlit Chat Interface with trimming controls
├── requirements.txt                       # Python & LangChain dependencies
├── .env.example                           # Environment template (OpenAI / Groq / Ollama)
├── .gitignore                             # Excludes .env and local caches
├── README.md                              # Documentation & run instructions
└── data/                                  # Multi-document knowledge base requiring chunking
    ├── company_handbook.pdf               # 3-page company leave, stipend & engineering handbook PDF
    ├── company_notes.txt                  # Onboarding, hybrid work & security notes
    └── conversational_rag_runbook.txt     # Conversational RAG, trimming & incident response runbook
```

## Tasks Covered
### Part 1 — Document Ingestion for RAG
1. **Task 1 (Load Documents):** Loads the 3-page PDF (`PyPDFLoader`) and multiple `.txt` files (`TextLoader` via `DirectoryLoader`), printing document counts and sample content.
2. **Task 2 (Text Splitting):** Splits documents into overlapping chunks with `RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=90)`.

### Part 2 — Vector Store & Retriever
3. **Task 3 (Create Embeddings):** Generates dense embeddings using local Hugging Face (`sentence-transformers/all-MiniLM-L6-v2`, switchable to OpenAI or Ollama via `.env`).
4. **Task 4 (Vector Store & Retriever):** Indexes chunks into **FAISS** and exposes a similarity retriever (`k=4`).

### Part 3 — Prompt with Message History
5. **Task 5 (RAG Prompt Template):** Builds a `ChatPromptTemplate` with strict grounding system instructions (answer only from retrieved context; say `"I don't know"` when absent), `MessagesPlaceholder(variable_name="chat_history")`, and `{question}`.

### Part 4 — Q&A RAG Chain with Message History
6. **Task 6 (Build RAG Chain):** Connects `User Question -> History-Aware Query Rewriter -> Retriever -> Context -> Prompt -> LLM -> Answer`, injecting both retrieved context and chat history.
7. **Task 7 (Maintain Message History):** Stores `HumanMessage` and `AIMessage` per session in `InMemoryChatMessageHistory` and injects them through `MessagesPlaceholder`.
8. **Task 8 (Trimming Chat History):** Uses LangChain's `trim_messages` supporting both **max message count** (`token_counter=len`) and **approximate token budget** (`approximate_token_counter`), trimming the oldest turns while preserving valid `HumanMessage`-first alternation.

### Part 5 & Part 6 — Multi-Turn Testing, Final Chatbot & Insights
9. **Task 9 (Multi-Turn Q&A Testing):** Evaluates an initial factual question, a follow-up referencing the previous answer, a clarification question, a topic shift, and an out-of-scope `"I don't know"` grounding check.
10. **Task 10 (Final Conversational RAG Assistant):** Delivered as both `conversational_rag.py` (reusable class + Terminal CLI) and `app.py` (Streamlit Chat UI with live history-trimming strategy & limit controls).
11. **Task 11 (Observations & Insights):** Explains normal vs. conversational RAG, the role of message history in follow-ups, memory vs. performance trade-offs, and how trimming impacts answer quality.

## How to Run Locally
1. Install dependencies & configure `.env`:
   ```bash
   pip3 install -r requirements.txt
   cp .env.example .env
   # Add your OPENAI_API_KEY (or set LLM_PROVIDER=groq with GROQ_API_KEY, or LLM_PROVIDER=ollama)
   ```
2. Launch the **Streamlit Chat UI** (Task 10):
   ```bash
   streamlit run app.py
   ```
3. Or run the **Terminal CLI Chatbot**:
   ```bash
   python3 conversational_rag.py
   ```
4. Execute and save all live outputs inside the notebook:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace assignment28_conversational_rag.ipynb
   ```
