# Assignment 23: OpenAI & Retrieval-Augmented Generation (RAG)

## Overview
This submission implements complete Retrieval-Augmented Generation (RAG) workflows across all 5 parts (Tasks 1–11) of Assignment 23 using **LangChain**, **OpenAI** (`ChatOpenAI` & `OpenAIEmbeddings`), and **FAISS** — covering basic OpenAI prompting, Wikipedia & vector-store retrievers, advanced retrieval strategies (MMR, Multi-Query, Contextual Compression), and a conversational **YouTube Content RAG Chatbot**.

## Folder Structure
```text
GenAI-Task23-Aryan/
├── assignment23_openai_rag.ipynb   # Complete notebook solving Tasks 1–11
├── youtube_rag_chatbot.py          # Reusable conversational YouTube RAG Chatbot & CLI (Tasks 7–10)
├── requirements.txt                # Dependencies (includes langchain-classic for LangChain 1.x)
├── .env.example                    # Template for OPENAI_API_KEY
├── .gitignore                      # Ignores .env and saved FAISS index folders
└── README.md                       # Documentation & setup/run instructions
```

## Tasks Covered
### Part 1 — Getting Started with OpenAI
1. **Task 1 (OpenAI Setup & Basic Prompt):** Configures `OPENAI_API_KEY`, initializes `ChatOpenAI(model="gpt-4o-mini")`, sends a prompt, and prints the response.

### Part 2 — Retriever-Based RAG (Wikipedia + Vector Store)
2. **Task 2 (Wikipedia Retriever):** Uses `WikipediaRetriever` to retrieve live Wikipedia articles and prints retrieved content and metadata.
3. **Task 3 (Vector Store Retriever):** Chunks Wikipedia articles, embeds them with `OpenAIEmbeddings(model="text-embedding-3-small")`, indexes them in **FAISS**, and retrieves chunks via `vectorstore.as_retriever()`.

### Part 3 — Advanced Retrieval Strategies
4. **Task 4 (MMR Retriever):** Uses `search_type="mmr"` (`fetch_k=15`, `lambda_mult=0.5`), compares diversity against standard similarity search, and explains how MMR avoids redundant chunks.
5. **Task 5 (Multi-Query Retriever):** Wraps the base retriever in `MultiQueryRetriever.from_llm()` (`langchain_classic.retrievers.multi_query` with 0.3.x fallback) to generate multiple reformulated queries, retrieve their union, and compare coverage against single-query search.
6. **Task 6 (Contextual Compression Retriever):** Combines the base retriever with `LLMChainExtractor` via `ContextualCompressionRetriever`, comparing chunk counts and character volume before vs. after compression.

### Part 4 — YouTube Content RAG Chatbot (Mini Project)
7. **Task 7 (Load YouTube Content):** Loads a YouTube video's English transcript via `YoutubeLoader` (`https://www.youtube.com/watch?v=aircAruvnKk`) and splits it using `RecursiveCharacterTextSplitter`.
8. **Task 8 (Build Vector Store):** Embeds transcript chunks with `OpenAIEmbeddings`, persists them in **FAISS**, and exposes an MMR retriever.
9. **Task 9 (Build YouTube RAG Chatbot):** Implements multi-turn history-aware query rewriting (`MessagesPlaceholder("chat_history")`) and strictly grounded answer generation (in both the notebook and `youtube_rag_chatbot.py`).
10. **Task 10 (Testing & Evaluation):** Tests 5 in-video questions (including a follow-up relying on chat history) plus 1 off-topic question to verify graceful refusal without hallucination.

### Part 5 — Observations & Insights
11. **Task 11 (Conceptual Questions):** Answers the 5 conceptual questions on RAG vs. normal prompting, why vector stores are critical, MMR vs. similarity search, Multi-Query benefits, and Contextual Compression.

## How to Run Locally
1. Install dependencies:
   ```bash
   pip3 install -r requirements.txt
   ```
2. Set your OpenAI API key:
   ```bash
   cp .env.example .env
   # Edit .env and set OPENAI_API_KEY=sk-...
   ```
3. Run the complete notebook (renders all live Wikipedia, OpenAI, and YouTube RAG outputs):
   ```bash
   jupyter nbconvert --to notebook --execute --inplace assignment23_openai_rag.ipynb
   # Or open interactively:
   jupyter notebook assignment23_openai_rag.ipynb
   ```
4. Launch the interactive YouTube RAG Chatbot in Terminal:
   ```bash
   python3 youtube_rag_chatbot.py
   ```
