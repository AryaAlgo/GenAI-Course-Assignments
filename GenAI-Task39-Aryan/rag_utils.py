"""Lightweight RAG & Multi-Provider LLM Utilities for Cloud Deployment (Assignment 39).

Designed for fast, zero-OOM deployment on both Streamlit Community Cloud and
Hugging Face Spaces free CPU tiers.
"""

import io
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_SAMPLE_PATH = Path(__file__).resolve().parent / "data" / "novatech_ai_guide.txt"

GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
]

OPENAI_MODELS = [
    "gpt-4o-mini",
    "gpt-4o",
]


def extract_text_from_file(filename: str, raw_bytes: bytes) -> List[Dict[str, str]]:
    """Extract text pages/sections from an uploaded PDF or TXT file."""
    safe_name = Path(filename).name
    ext = Path(safe_name).suffix.lower()

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = []
        for idx, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({"source": f"{safe_name} (Page {idx + 1})", "text": text})
        if not pages:
            raise ValueError(f"No readable text found in PDF '{safe_name}'.")
        return pages

    if ext in (".txt", ".md"):
        text = raw_bytes.decode("utf-8", errors="ignore").strip()
        if not text:
            raise ValueError(f"File '{safe_name}' is empty.")
        return [{"source": safe_name, "text": text}]

    raise ValueError(f"Unsupported file format '{ext}'. Please upload .pdf, .txt, or .md files.")


def chunk_documents(
    pages: List[Dict[str, str]],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[Dict[str, str]]:
    """Split extracted document text into overlapping chunks preserving source metadata."""
    chunks: List[Dict[str, str]] = []
    step = max(1, chunk_size - chunk_overlap)

    for item in pages:
        source = item["source"]
        text = re.sub(r"\n{3,}", "\n\n", item["text"]).strip()
        if len(text) <= chunk_size:
            chunks.append({"source": source, "text": text})
            continue

        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            # Snap cleanly to sentence/space boundary when possible
            if end < len(text):
                split_at = max(text.rfind(". ", start, end), text.rfind("\n", start, end))
                if split_at > start + chunk_size // 2:
                    end = split_at + 1
            piece = text[start:end].strip()
            if piece:
                chunks.append({"source": source, "text": piece})
            if end >= len(text):
                break
            next_start = max(start + 1, end - chunk_overlap)
            # Snap forward to the next whitespace boundary so chunks never start mid-word
            ws_pos = text.find(" ", next_start, end)
            start = (ws_pos + 1) if ws_pos != -1 else next_start

    return chunks


class LightweightDocumentRetriever:
    """Fast, memory-friendly TF-IDF cosine retriever (no GPU or heavy model downloads required)."""

    def __init__(self, chunks: List[Dict[str, str]]):
        if not chunks:
            raise ValueError("Cannot build retriever from empty chunk list.")
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, object]]:
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).ravel()
        top_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in top_indices:
            results.append({
                "source": self.chunks[idx]["source"],
                "text": self.chunks[idx]["text"],
                "score": round(float(scores[idx]), 4),
            })
        return results


def load_sample_retriever(sample_path: Path = DEFAULT_SAMPLE_PATH) -> Tuple[LightweightDocumentRetriever, int]:
    """Load the built-in sample knowledge document into a ready-to-query retriever."""
    raw = sample_path.read_bytes()
    pages = extract_text_from_file(sample_path.name, raw)
    chunks = chunk_documents(pages, chunk_size=500, chunk_overlap=100)
    return LightweightDocumentRetriever(chunks), len(chunks)


def generate_llm_response(
    question: str,
    provider: str,
    model_name: str,
    api_key: str,
    chat_history: List[Dict[str, str]],
    retrieved_chunks: Optional[List[Dict[str, object]]] = None,
    temperature: float = 0.2,
) -> str:
    """Invoke Groq or OpenAI via LangChain with optional RAG grounding & conversation history."""
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

    if provider == "Groq":
        from langchain_groq import ChatGroq

        llm = ChatGroq(
            model=model_name,
            api_key=api_key,
            temperature=temperature,
            max_retries=2,
        )
    elif provider == "OpenAI":
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            temperature=temperature,
            max_retries=2,
        )
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    if retrieved_chunks:
        context_block = "\n\n---\n\n".join(
            f"[Source: {c['source']}]\n{c['text']}" for c in retrieved_chunks
        )
        system_msg = (
            "You are NovaTech's Deployed GenAI Assistant. Answer the user's question strictly "
            "using the Retrieved Document Context below when document Q&A mode is active. "
            "If the answer is not in the context, reply clearly that it is not covered in the "
            "provided document. Cite the source label.\n\n"
            f"Retrieved Document Context:\n{context_block}"
        )
    else:
        system_msg = (
            "You are NovaTech's Deployed GenAI Assistant. Provide clear, accurate, "
            "and concise answers while maintaining conversational context."
        )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_prompt}"),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{question}"),
    ])

    lc_history = [
        HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
        for m in chat_history[-8:]
    ]

    chain = prompt | llm | StrOutputParser()
    return chain.invoke({
        "system_prompt": system_msg,
        "chat_history": lc_history,
        "question": question,
    }).strip()


def generate_offline_demo_response(
    question: str,
    retrieved_chunks: Optional[List[Dict[str, object]]] = None,
) -> str:
    """Graceful fallback when no API key is configured yet so deployed live URLs remain testable."""
    if retrieved_chunks and retrieved_chunks[0]["score"] > 0.05:
        top = retrieved_chunks[0]
        return (
            f"**[Demo Preview Mode — No API Key Configured Yet]**\n\n"
            f"Most relevant excerpt found in **`{top['source']}`** "
            f"(relevance score `{top['score']}`):\n\n"
            f"> {top['text']}\n\n"
            "*Tip: Add `GROQ_API_KEY` or `OPENAI_API_KEY` in platform Secrets or the sidebar to enable full generative LLM answers.*"
        )
    return (
        "**[Demo Preview Mode — No API Key Configured Yet]**\n\n"
        "The app is deployed and running cleanly! Add `GROQ_API_KEY` (free at console.groq.com) "
        "or `OPENAI_API_KEY` in your Streamlit Cloud / Hugging Face Spaces Secrets — or paste a key "
        "into the sidebar — to enable full LLM generation for: "
        f"*\"{question}\"*."
    )
