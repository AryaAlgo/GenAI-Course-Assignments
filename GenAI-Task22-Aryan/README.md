# Assignment 22: Embedding Models, Vector Stores & Similarity Search

## Overview
This submission builds the retrieval backbone for a **Personal Knowledge Search Engine** across all 5 parts (Tasks 1–11) of Assignment 22 using **LangChain**, **OpenAI**, **Hugging Face**, **Ollama**, **FAISS**, and **ChromaDB** — with no full RAG chat yet. It reuses the exact `.txt`, `.csv`, and `.pdf` knowledge-base documents from Assignment 21 (`data/`).

## Folder Structure
```text
GenAI-Task22-Aryan/
├── assignment22_embeddings_vectorstores.ipynb  # Complete notebook (Tasks 1–11)
├── search_pipeline.py                          # Switchable end-to-end pipeline module (Task 10)
├── requirements.txt                            # All required Python & LangChain dependencies
├── .env.example                                # Template for OPENAI_API_KEY
├── .gitignore                                  # Ignores .env & persisted local index folders
├── README.md                                   # Documentation & setup/run guide
└── data/                                       # Reused from Assignment 21
    ├── company_notes.txt                       # Multi-section company engineering notes
    ├── employees_directory.csv                 # 8-row company employee directory
    └── company_handbook.pdf                    # 3-page company policy & GenAI handbook
```

## Tasks Covered
### Part 1 — Embedding Models
1. **Task 1 (OpenAI Embeddings):** Embeds pre-split chunks with `OpenAIEmbeddings(model="text-embedding-3-small")` and prints vector length (`1536`) and sample float values.
2. **Task 2 (Hugging Face Embeddings):** Embeds the exact same chunks locally with `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` (`384D`) and compares dimension, speed, and ease of use against OpenAI.
3. **Task 3 (OpenAI vs Hugging Face Comparison):** Concise answers covering when to prefer each backend and cost vs. performance trade-offs.

### Part 2 — Document Similarity Search (OpenAI Embeddings)
4. **Task 4 (Core Similarity Search Logic):** Stores OpenAI document embeddings in memory, implements `search(query, top_k=3)` via cosine similarity, and tests 3 distinct queries.
5. **Task 5 (LangChain Abstraction):** Builds an `InMemoryVectorStore` with `OpenAIEmbeddings` and retrieves relevant chunks via `vectorstore.similarity_search(query)`.

### Part 3 — Ollama Embeddings (Local Setup)
6. **Task 6 (Ollama Local Embeddings):** Uses `OllamaEmbeddings(model="nomic-embed-text")` (`768D`) to embed chunks locally and compares speed, dimension, privacy, and cost against OpenAI.

### Part 4 — Vector Stores
7. **Task 7 (FAISS Vector Store):** Indexes chunks in FAISS, runs similarity search, saves locally (`save_local`), reloads (`load_local`), and verifies search parity.
8. **Task 8 (ChromaDB Vector Store):** Creates a persistent ChromaDB collection (`novatech_knowledge`), persists to disk (`chroma_novatech_db/`), reloads from disk, and runs similarity search.
9. **Task 9 (FAISS vs ChromaDB Comparison):** Contrasts in-memory vs. persistent storage and outlines ideal use cases for each.

### Part 5 — Mini Project Integration & Insights
10. **Task 10 (End-to-End Switchable Pipeline):** Implements `KnowledgeSearchPipeline` in `search_pipeline.py` (`Documents -> Splitter -> Embeddings -> Vector Store -> Similarity Search`) with switchable embedding backends (`openai` / `huggingface` / `ollama`) and switchable vector stores (`faiss` / `chroma`).
11. **Task 11 (Observations & Insights):** Explains the role of embeddings in GenAI, why vector databases are needed, and how this retrieval pipeline powers RAG systems.

## How to Run Locally
1. Install Python dependencies:
   ```bash
   pip3 install -r requirements.txt
   ```
2. Configure your OpenAI key (for Tasks 1, 4, 5, and OpenAI pipeline demos):
   ```bash
   cp .env.example .env
   # Edit .env and set OPENAI_API_KEY=sk-...
   ```
3. *(For Task 6 & Ollama pipeline demo)* Start Ollama and pull `nomic-embed-text`:
   ```bash
   brew install ollama
   ollama serve &
   ollama pull nomic-embed-text
   ```
4. Execute the notebook to render all live outputs, or test the standalone pipeline script:
   ```bash
   python3 search_pipeline.py
   jupyter nbconvert --to notebook --execute --inplace assignment22_embeddings_vectorstores.ipynb
   ```
