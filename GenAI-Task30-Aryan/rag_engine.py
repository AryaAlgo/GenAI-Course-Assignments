"""Modular ChatGroq RAG Backend Engine (Assignment 30).

Uses LangChain (`ChatGroq`), `PyPDFLoader` / `TextLoader`, `RecursiveCharacterTextSplitter`,
FAISS vector store, and `MessagesPlaceholder` for fast, grounded multi-turn document Q&A.
"""

import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Current Groq free/developer-tier production models (as of late 2026)
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
RECOMMENDED_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",  # Enterprise tier
]

RAG_SYSTEM_PROMPT = (
    "You are a fast, accurate Document Q&A Assistant powered by ChatGroq. "
    "Answer the user's question STRICTLY using the Retrieved Context provided below. "
    "Do NOT rely on outside knowledge or invent facts. "
    "If the answer is not present in the retrieved context, reply clearly with: "
    "\"I don't know — that information is not covered in the uploaded documents.\" "
    "Mention the source filename when answering.\n\n"
    "Retrieved Context:\n{context}"
)

CONTEXTUALIZE_SYSTEM_PROMPT = (
    "Given the conversation history and the latest user question, rewrite the latest "
    "question into a concise, standalone search query understandable without the chat history. "
    "Do NOT answer the question — return ONLY the standalone query."
)


def get_chat_groq(model_name: Optional[str] = None, temperature: float = 0.0) -> ChatGroq:
    """Task 1: Initialize ChatGroq using GROQ_API_KEY from environment variables."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not configured. Add it to your .env file or export it in your shell."
        )
    selected = model_name or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    return ChatGroq(
        model=selected,
        temperature=temperature,
        max_retries=2,
    )


def get_embeddings(backend: Optional[str] = None):
    """Task 4: Initialize embeddings (local HuggingFace default, or OpenAI / Ollama)."""
    selected = (backend or os.getenv("EMBEDDING_BACKEND", "huggingface")).strip().lower()

    if selected == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
        )
    if selected == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        )

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=os.getenv("HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )


def load_documents_from_directory(data_dir: str = "data"):
    """Task 3: Load all PDF and TXT documents from a local directory."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Directory not found: {data_dir}")

    loaders = [
        DirectoryLoader(data_dir, glob="**/*.pdf", loader_cls=PyPDFLoader),
        DirectoryLoader(
            data_dir,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        ),
    ]
    docs = []
    for loader in loaders:
        docs.extend(loader.load())
    if not docs:
        raise ValueError(f"No .pdf or .txt documents found inside '{data_dir}'.")
    return docs


def load_documents_from_uploaded_files(uploaded_files) -> Tuple[list, List[str]]:
    """Task 7 & 10: Dynamically load uploaded Streamlit PDF/TXT files into LangChain Documents."""
    docs = []
    loaded_names: List[str] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        for uf in uploaded_files:
            safe_name = Path(uf.name).name
            ext = Path(safe_name).suffix.lower()
            if ext not in (".pdf", ".txt"):
                raise ValueError(f"Unsupported file type '{ext}' for '{safe_name}'. Upload .pdf or .txt files.")

            tmp_path = os.path.join(tmp_dir, safe_name)
            with open(tmp_path, "wb") as out_f:
                out_f.write(uf.getvalue())

            if ext == ".pdf":
                file_docs = PyPDFLoader(tmp_path).load()
            else:
                file_docs = TextLoader(tmp_path, encoding="utf-8").load()

            # Replace temporary path with clean original filename in metadata
            for d in file_docs:
                d.metadata["source"] = safe_name
            docs.extend(file_docs)
            loaded_names.append(safe_name)

    if not docs:
        raise ValueError("Uploaded files did not contain any extractable text.")
    return docs, loaded_names


def split_documents(docs, chunk_size: int = 450, chunk_overlap: int = 90):
    """Task 3: Split documents into overlapping chunks using RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    if not chunks:
        raise ValueError("Document splitting produced 0 chunks. Verify the documents contain text.")
    return chunks


def format_retrieved_docs(docs) -> Tuple[str, List[Dict[str, str]]]:
    """Format retrieved chunks into a context string plus structured source metadata for UI display."""
    context_blocks = []
    sources_info: List[Dict[str, str]] = []

    for idx, doc in enumerate(docs, start=1):
        src = Path(doc.metadata.get("source", "uploaded_document")).name
        page = doc.metadata.get("page")
        label = f"{src} (page {page + 1})" if page is not None else src
        snippet = doc.page_content.strip()

        context_blocks.append(f"[Excerpt {idx} | Source: {label}]\n{snippet}")
        sources_info.append({
            "label": label,
            "snippet": snippet,
        })

    return "\n\n---\n\n".join(context_blocks), sources_info


class ChatGroqRAGEngine:
    """End-to-end ChatGroq + FAISS Conversational RAG Engine (Tasks 3–6, 8–10)."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        embedding_backend: Optional[str] = None,
        chunk_size: int = 450,
        chunk_overlap: int = 90,
        top_k: int = 4,
        temperature: float = 0.0,
        max_history_messages: int = 8,
    ):
        self.model_name = model_name or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        self.embedding_backend = embedding_backend or os.getenv("EMBEDDING_BACKEND", "huggingface")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.temperature = temperature
        self.max_history_messages = max_history_messages

        self.llm = get_chat_groq(model_name=self.model_name, temperature=self.temperature)
        self.embeddings = get_embeddings(backend=self.embedding_backend)

        self.vectorstore = None
        self.retriever = None
        self.chunk_count = 0
        self.indexed_files: List[str] = []

        # Task 5: Structured ChatPromptTemplate with context-only instructions + MessagesPlaceholder
        self.rag_prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{question}"),
        ])

        self.contextualize_prompt = ChatPromptTemplate.from_messages([
            ("system", CONTEXTUALIZE_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{question}"),
        ])

        self.contextualize_chain = self.contextualize_prompt | self.llm | StrOutputParser()
        self.answer_chain = self.rag_prompt | self.llm | StrOutputParser()

    def index_documents(self, docs, file_names: Optional[List[str]] = None) -> int:
        """Split documents, embed them, and build a fresh FAISS vector store + retriever."""
        chunks = split_documents(
            docs,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.top_k},
        )
        self.chunk_count = len(chunks)
        if file_names is not None:
            self.indexed_files = sorted(set(file_names))
        else:
            self.indexed_files = sorted({
                Path(d.metadata.get("source", "document")).name for d in docs
            })
        return self.chunk_count

    def index_from_directory(self, data_dir: str = "data") -> int:
        """Load and index all PDF/TXT files from a local folder."""
        docs = load_documents_from_directory(data_dir)
        return self.index_documents(docs)

    def index_from_uploaded_files(self, uploaded_files) -> int:
        """Load and index dynamically uploaded Streamlit PDF/TXT files."""
        docs, names = load_documents_from_uploaded_files(uploaded_files)
        return self.index_documents(docs, file_names=names)

    def _trim_history(self, chat_history: Optional[List[BaseMessage]]) -> List[BaseMessage]:
        """Keep the most recent N messages starting cleanly on a HumanMessage."""
        if not chat_history:
            return []
        recent = list(chat_history[-self.max_history_messages:])
        while recent and not isinstance(recent[0], HumanMessage):
            recent.pop(0)
        return recent

    def ask(
        self,
        question: str,
        chat_history: Optional[List[BaseMessage]] = None,
    ) -> dict:
        """Task 6 & 8: Retrieve chunks -> build prompt -> invoke ChatGroq -> return grounded answer."""
        if self.retriever is None:
            raise RuntimeError(
                "No documents indexed yet. Please upload PDF/TXT files or load sample documents first."
            )

        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("Question cannot be empty.")

        t0 = time.perf_counter()
        trimmed_history = self._trim_history(chat_history)

        # Rewrite follow-up queries using recent chat history so retrieval stays accurate
        if trimmed_history:
            standalone_query = self.contextualize_chain.invoke({
                "chat_history": trimmed_history,
                "question": cleaned_q,
            }).strip()
        else:
            standalone_query = cleaned_q

        retrieved_docs = self.retriever.invoke(standalone_query)
        context_text, sources_info = format_retrieved_docs(retrieved_docs)

        # LCEL Pipeline: Context + History + Question -> Prompt -> ChatGroq -> Answer
        rag_chain = (
            RunnableParallel({
                "context": RunnableLambda(lambda _: context_text),
                "chat_history": RunnableLambda(lambda _: trimmed_history),
                "question": RunnableLambda(lambda q: q),
            })
            | self.answer_chain
        )
        answer = rag_chain.invoke(cleaned_q)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "question": cleaned_q,
            "standalone_query": standalone_query,
            "answer": answer,
            "sources": sources_info,
            "latency_ms": latency_ms,
            "model": self.model_name,
        }
