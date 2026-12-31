# Assignment 21: LangChain Document Loaders & Text Splitters

## Overview
This submission implements the data ingestion and chunking foundation for a **Personal Knowledge Assistant** using **LangChain** Document Loaders and Text Splitters (no vector databases or LLM calls yet). All 12 tasks across Parts 1–3 are solved inside `assignment21_langchain_loaders_splitters.ipynb`, backed by the mandatory `data/` directory containing `.txt`, `.csv`, and `.pdf` files.

## Folder Structure
```text
GenAI-Task21-Aryan/
├── assignment21_langchain_loaders_splitters.ipynb  # Complete notebook (Tasks 1–12)
├── requirements.txt                                # Required LangChain & loader dependencies
├── README.md                                       # Documentation & run instructions
└── data/
    ├── company_notes.txt                           # Multi-section company engineering notes
    ├── employees_directory.csv                     # 8-row company employee directory
    └── company_handbook.pdf                        # 3-page company policy & GenAI handbook
```

## Tasks Covered
### Part 1 — Document Loaders in LangChain
1. **Task 1 (`TextLoader`):** Loads `data/company_notes.txt` and prints document count, content preview, and metadata.
2. **Task 2 (`CSVLoader`):** Loads `data/employees_directory.csv` row-by-row into LangChain `Document` objects and inspects sample rows.
3. **Task 3 (`PyPDFLoader`):** Loads `data/company_handbook.pdf` page-by-page (3 pages) and prints total pages and sample content.
4. **Task 4 (`DirectoryLoader`):** Loads all `.txt`, `.csv`, and `.pdf` files from `data/` using appropriate `loader_cls` classes and verifies counts per file type.
5. **Task 5 (`WebBaseLoader`):** Scrapes readable textual content from a public documentation webpage (`https://docs.python.org/3/tutorial/introduction.html`) and prints the first 500 characters.

### Part 2 — Text Splitters in LangChain
6. **Task 6 (Why Splitting is Required):** Conceptual explanation of LLM context limits, cost/latency, and retrieval precision.
7. **Task 7 (`CharacterTextSplitter`):** Length-based splitting (`chunk_size=300`, `chunk_overlap=50`) with chunk count and sample previews.
8. **Task 8 (`RecursiveCharacterTextSplitter`):** Structure-aware splitting respecting paragraphs, lines, and sentences, compared directly against `CharacterTextSplitter`.
9. **Task 9 (Document Structure–Based Splitting):** Preserves Markdown headers in chunk metadata (`MarkdownHeaderTextSplitter`) and preserves PDF page metadata across chunks.
10. **Task 10 (Semantic Meaning–Based Splitting):** Explains semantic chunking and how embeddings detect topic shifts, accompanied by a zero-LLM local TF-IDF cosine-similarity boundary detection demo.

### Part 3 — Mini Integration Task & Insights
11. **Task 11 (Unified Pipeline):** Implements `load_and_split_documents(path_or_url)` supporting local directories, individual `.txt`/`.csv`/`.pdf` files, and web URLs, tested on both `data/` and a live documentation URL.
12. **Task 12 (Observations & Insights):** Summarizes loader-to-format mappings, best splitters for small text / large PDFs / web data, and why chunk overlap prevents boundary context loss.

## How to Run Locally (Recommended to Render Live LangChain Outputs)
```bash
pip3 install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace assignment21_langchain_loaders_splitters.ipynb
# Or open interactively:
jupyter notebook assignment21_langchain_loaders_splitters.ipynb
```
