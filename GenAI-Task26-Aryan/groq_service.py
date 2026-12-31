"""Groq API Chatbot & FAISS RAG Pipeline (Assignment 26 — Parts 1 & 2).

Implements:
- Task 1 & 2: Groq Python SDK setup & `groq_chat(prompt: str)` with system + user messages
- Task 3: Groq-based RAG pipeline loading .txt/.csv/.pdf docs into FAISS (local Hugging Face embeddings)
- Task 4: Structured RAG prompt template enforcing context-only grounded answers
"""

import logging
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

logger = logging.getLogger("groq_service")

DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
DEFAULT_EMBED_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, accurate, and concise AI assistant powered by Groq. "
    "Provide clear, direct answers."
)

# Task 4: Structured RAG Prompt Template (System Instructions + Retrieved Context + User Question)
RAG_SYSTEM_INSTRUCTIONS = (
    "You are NovaTech's Knowledge Assistant. Answer the user's question STRICTLY using "
    "the Retrieved Context provided below. Do NOT use outside knowledge or invent facts. "
    "If the answer is not present in the context, respond exactly with: "
    "\"I'm sorry, that information is not available in the provided documents.\" "
    "Cite the relevant source filename when answering."
)

RAG_USER_TEMPLATE = """### Retrieved Context
{context}

### User Question
{question}

### Grounded Answer (based ONLY on the Retrieved Context above):"""


def get_groq_client() -> Groq:
    """Create an authenticated Groq client using GROQ_API_KEY from environment variables."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to your .env file or shell environment."
        )
    return Groq(api_key=api_key)


def groq_chat(
    prompt: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    model: str | None = None,
    temperature: float = 0.2,
) -> str:
    """Task 2: Send system + user messages to Groq LLM and return the model response."""
    selected_model = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    client = get_groq_client()

    completion = client.chat.completions.create(
        model=selected_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=512,
    )
    return completion.choices[0].message.content.strip()


def build_rag_messages(context: str, question: str) -> list[dict[str, str]]:
    """Task 4: Construct structured system + user messages combining instructions, context, and query."""
    return [
        {"role": "system", "content": RAG_SYSTEM_INSTRUCTIONS},
        {
            "role": "user",
            "content": RAG_USER_TEMPLATE.format(context=context, question=question),
        },
    ]


class GroqRAGPipeline:
    """Task 3: Document Loader -> Splitter -> FAISS Vector Store -> Grounded Groq LLM."""

    def __init__(
        self,
        data_dir: str = "data",
        embedding_model_name: str = DEFAULT_EMBED_MODEL,
        groq_model: str | None = None,
        chunk_size: int = 400,
        chunk_overlap: int = 80,
    ):
        self.data_dir = data_dir
        self.embedding_model_name = embedding_model_name
        self.groq_model = groq_model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks = []
        self.vectorstore = None

    def build_index(self) -> int:
        """Load .txt, .csv, .pdf files from data_dir, split into chunks, and index in FAISS."""
        from langchain_community.document_loaders import (
            CSVLoader,
            DirectoryLoader,
            PyPDFLoader,
            TextLoader,
        )
        from langchain_community.vectorstores import FAISS
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        if not os.path.isdir(self.data_dir):
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        loaders = [
            DirectoryLoader(
                self.data_dir,
                glob="**/*.txt",
                loader_cls=TextLoader,
                loader_kwargs={"encoding": "utf-8"},
            ),
            DirectoryLoader(
                self.data_dir,
                glob="**/*.csv",
                loader_cls=CSVLoader,
                loader_kwargs={"encoding": "utf-8"},
            ),
            DirectoryLoader(
                self.data_dir,
                glob="**/*.pdf",
                loader_cls=PyPDFLoader,
            ),
        ]

        raw_docs = []
        for loader in loaders:
            raw_docs.extend(loader.load())

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.chunks = splitter.split_documents(raw_docs)

        embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model_name)
        self.vectorstore = FAISS.from_documents(self.chunks, embeddings)
        logger.info(
            "Indexed %d chunks from %d raw documents in '%s' into FAISS.",
            len(self.chunks),
            len(raw_docs),
            self.data_dir,
        )
        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 3):
        """Retrieve top_k relevant document chunks from FAISS."""
        if self.vectorstore is None:
            raise RuntimeError("RAG index not built. Call .build_index() first.")
        return self.vectorstore.similarity_search(query, k=top_k)

    @staticmethod
    def format_context(docs) -> tuple[str, list[str]]:
        """Format retrieved LangChain Documents into readable context and deduplicated source labels."""
        blocks = []
        sources = []
        for idx, doc in enumerate(docs, start=1):
            src_name = Path(doc.metadata.get("source", "unknown")).name
            page = doc.metadata.get("page")
            row = doc.metadata.get("row")
            loc = (
                f"page {page + 1}"
                if page is not None
                else (f"row {row}" if row is not None else "full text")
            )
            label = f"{src_name} ({loc})"
            if label not in sources:
                sources.append(label)
            blocks.append(f"[Excerpt {idx} | Source: {label}]\n{doc.page_content.strip()}")
        return "\n\n---\n\n".join(blocks), sources

    def answer_question(self, query: str, top_k: int = 3) -> dict:
        """Execute end-to-end Groq RAG: retrieve -> build prompt -> call Groq -> return grounded answer."""
        start_time = time.perf_counter()
        docs = self.retrieve(query, top_k=top_k)
        context_text, sources = self.format_context(docs)
        messages = build_rag_messages(context=context_text, question=query)

        client = get_groq_client()
        completion = client.chat.completions.create(
            model=self.groq_model,
            messages=messages,
            temperature=0.0,
            max_tokens=512,
        )
        answer = completion.choices[0].message.content.strip()
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "answer": answer,
            "sources": sources,
            "model": self.groq_model,
            "latency_ms": latency_ms,
        }


if __name__ == "__main__":
    # Quick CLI smoke test for Task 1 & Task 2
    logging.basicConfig(level=logging.INFO)
    sample_queries = [
        "Explain in 2 sentences why Groq LPU hardware delivers ultra-low inference latency.",
        "What is the primary benefit of serving an LLM behind a FastAPI REST endpoint?",
    ]
    for q in sample_queries:
        t0 = time.perf_counter()
        ans = groq_chat(q)
        ms = (time.perf_counter() - t0) * 1000
        print(f"\nQuery: {q}")
        print(f"Answer ({ms:.1f} ms): {ans}")
