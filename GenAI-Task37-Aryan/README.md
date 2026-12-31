# Assignment 37: AstraDB RAG (DataStax Cloud Vector Database + Streamlit)

## Overview
This submission builds a scalable, cloud-persisted **PDF Query RAG System** using **DataStax AstraDB**, **LangChain (`langchain-astradb`)**, and **Streamlit (`st.session_state`)** across all 6 tasks and observations of Assignment 37.

## Folder Structure
```text
GenAI-Task37-Aryan/
├── assignment37_astradb_rag.ipynb          # Complete step-by-step notebook (Tasks 1–6 & Observations)
├── astradb_rag.py                          # Modular AstraDBPDFRAG engine, verifier & CLI
├── app.py                                  # Interactive Streamlit PDF Query RAG UI with st.session_state
├── data/
│   └── novatech_ai_architecture_guide.pdf  # 5-page enterprise AI & RAG handbook PDF
├── requirements.txt                        # Python, LangChain, AstraDB & Streamlit dependencies
├── .env.example                            # Template for AstraDB token/endpoint & LLM keys
├── .gitignore                              # Excludes .env and local caches
└── README.md                               # Setup guide, AstraDB onboarding & run instructions
```

## Tasks Covered
1. **Task 1 (Getting Started with AstraDB):** Step-by-step guide to creating a free Serverless Vector database on [astra.datastax.com](https://astra.datastax.com) and generating an Application Token (`AstraCS:...`) and API Endpoint.
2. **Task 2 (Connect LangChain with AstraDB):** Connects via `langchain-astradb` + `astrapy` using `ASTRA_DB_APPLICATION_TOKEN` and `ASTRA_DB_API_ENDPOINT`, and verifies connectivity and existing collections.
3. **Task 3 (Load & Split PDF Document):** Loads the 5-page PDF (`data/novatech_ai_architecture_guide.pdf`) via `PyPDFLoader` and splits it with `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)`.
4. **Task 4 (Store Embeddings in AstraDB & Verify Persistence):** Generates embeddings (local HuggingFace `sentence-transformers/all-MiniLM-L6-v2` default, or OpenAI `text-embedding-3-small`), indexes them into `AstraDBVectorStore`, and verifies cloud persistence by reconnecting with a fresh `AstraDBVectorStore` client and running similarity search without re-uploading.
5. **Task 5 (PDF Query RAG Application):** Implements `PDF -> Splitter -> Embeddings -> AstraDB -> Retriever -> LLM -> Answer` in both `astradb_rag.py` and the Streamlit chat UI (`app.py`, using `st.session_state` to preserve chat history and collection state).
6. **Task 6 (Testing & Validation):** Tests 5 factual questions from the PDF (verifying grounded page citations) plus 1 out-of-context question confirming graceful refusal without hallucination.
7. **Observations & Insights:** Concise answers explaining why AstraDB excels in production RAG, why `st.session_state` is critical in GenAI apps, and how AstraDB compares to FAISS.

## How to Run Locally
1. Create a free Serverless Vector DB on [astra.datastax.com](https://astra.datastax.com) and copy your **Application Token** and **API Endpoint**.
2. Install dependencies & configure `.env`:
   ```bash
   pip3 install -r requirements.txt
   cp .env.example .env
   # Fill in ASTRA_DB_APPLICATION_TOKEN, ASTRA_DB_API_ENDPOINT, and OPENAI_API_KEY (or LLM_PROVIDER=groq/ollama)
   ```
3. Launch the **Streamlit AstraDB PDF RAG App**:
   ```bash
   streamlit run app.py
   ```
   - Click **Verify AstraDB Connection**, then **Index Sample PDF** (or upload your own PDF), or click **Connect to Existing AstraDB Collection** to query persisted cloud vectors directly.
4. Execute and save live cloud outputs inside the notebook:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace assignment37_astradb_rag.ipynb
   ```
