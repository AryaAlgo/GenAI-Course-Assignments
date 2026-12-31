"""Conversational PDF Q&A RAG Chatbot with Message History & Trimming (Assignment 31).

Implements:
- Part 1: PDF ingestion (`PyPDFLoader` via `DirectoryLoader` & dynamic upload loader)
          + `RecursiveCharacterTextSplitter`
- Part 2: Embeddings (`HuggingFace` local default, `OpenAI`, or `Ollama`) + `FAISS` retriever
- Part 3: Grounded PDF-only `ChatPromptTemplate` with `MessagesPlaceholder` & "I don't know" fallback
- Part 4: History-aware query rewriting, conversational RAG chain, per-session `InMemoryChatMessageHistory`,
          and history trimming by message count OR token length (`trim_messages`)
- Part 6: Reusable `ConversationalPDFChatbot` class + interactive Terminal CLI
"""

import os
import tempfile
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    trim_messages,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PDF_RAG_SYSTEM_PROMPT = (
    "You are NovaTech's Conversational PDF Assistant. Answer the user's question ONLY "
    "using the Retrieved PDF Context provided below. Use the conversation history to "
    "understand follow-up questions (such as 'explain that more' or 'what about the previous topic?'), "
    "while keeping every factual claim strictly grounded in the retrieved PDF excerpts.\n"
    "If the answer is not found in the retrieved PDF context, reply clearly with: "
    "\"I don't know — that information is not covered in the provided PDF documents.\"\n"
    "Always cite the PDF filename and page number(s) used in your answer.\n\n"
    "Retrieved PDF Context:\n{context}"
)

CONTEXTUALIZE_SYSTEM_PROMPT = (
    "Given the conversation history and the latest user question, rewrite the latest question "
    "into a clear, standalone search query that can be understood without the chat history "
    "(resolve references like 'that', 'it', 'explain more', or 'the previous topic'). "
    "Do NOT answer the question — return ONLY the standalone search query."
)


def approximate_token_counter(messages: List[BaseMessage]) -> int:
    """Fast, provider-independent token counter (~4 chars/token + per-message overhead)."""
    total = 0
    for msg in messages:
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        total += max(1, len(content) // 4) + 4
    return total


def get_llm(provider: Optional[str] = None, temperature: float = 0.0):
    """Initialize a LangChain chat model (OpenAI default, Groq, or local Ollama)."""
    selected = (provider or os.getenv("LLM_PROVIDER", "openai")).strip().lower()

    if selected == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            temperature=temperature,
        )
    if selected == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3"),
            temperature=temperature,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=temperature,
    )


def get_embeddings(backend: Optional[str] = None):
    """Task 3: Initialize an embedding model (HuggingFace local default, OpenAI, or Ollama)."""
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


def load_pdfs_from_directory(data_dir: str = "data"):
    """Task 1: Load all PDF files inside data_dir page-by-page using PyPDFLoader."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"PDF directory not found: {data_dir}")

    loader = DirectoryLoader(data_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)
    pages = loader.load()
    if not pages:
        raise ValueError(f"No PDF documents found inside '{data_dir}'.")
    return pages


def load_pdfs_from_uploads(uploaded_files) -> Tuple[list, List[str]]:
    """Load dynamically uploaded Streamlit PDF files via PyPDFLoader while preserving filenames."""
    pages = []
    file_names: List[str] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        for uf in uploaded_files:
            safe_name = Path(uf.name).name
            if Path(safe_name).suffix.lower() != ".pdf":
                raise ValueError(f"Unsupported file '{safe_name}'. Please upload PDF files only.")

            tmp_path = os.path.join(tmp_dir, safe_name)
            with open(tmp_path, "wb") as out_f:
                out_f.write(uf.getvalue())

            pdf_pages = PyPDFLoader(tmp_path).load()
            for page_doc in pdf_pages:
                page_doc.metadata["source"] = safe_name
            pages.extend(pdf_pages)
            file_names.append(safe_name)

    if not pages:
        raise ValueError("Uploaded PDF files did not contain any extractable text.")
    return pages, file_names


def split_pdf_pages(pages, chunk_size: int = 500, chunk_overlap: int = 100):
    """Task 2: Split PDF pages into overlapping chunks with RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("Splitting produced 0 chunks. Verify the PDF contains readable text.")
    return chunks


def format_pdf_chunks(docs) -> Tuple[str, List[Dict[str, str]]]:
    """Format retrieved PDF chunks with exact filename and 1-indexed page citations."""
    blocks = []
    sources: List[Dict[str, str]] = []

    for idx, doc in enumerate(docs, start=1):
        src_name = Path(doc.metadata.get("source", "document.pdf")).name
        page_num = doc.metadata.get("page")
        label = f"{src_name} — Page {page_num + 1}" if page_num is not None else src_name
        snippet = doc.page_content.strip()

        blocks.append(f"[Excerpt {idx} | {label}]\n{snippet}")
        sources.append({"label": label, "snippet": snippet})

    return "\n\n---\n\n".join(blocks), sources


def trim_chat_history(
    messages: List[BaseMessage],
    mode: Literal["messages", "tokens"] = "messages",
    max_limit: int = 6,
) -> List[BaseMessage]:
    """Task 8: Trim oldest chat history messages by message count or approximate token budget."""
    if not messages:
        return []

    if mode == "messages":
        return trim_messages(
            messages,
            max_tokens=max_limit,
            strategy="last",
            token_counter=len,
            start_on="human",
            include_system=True,
            allow_partial=False,
        )

    return trim_messages(
        messages,
        max_tokens=max_limit,
        strategy="last",
        token_counter=approximate_token_counter,
        start_on="human",
        include_system=True,
        allow_partial=False,
    )


class ConversationalPDFChatbot:
    """Task 10: Complete Conversational PDF Q&A Chatbot with FAISS RAG & Message History."""

    def __init__(
        self,
        llm_provider: Optional[str] = None,
        embedding_backend: Optional[str] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        top_k: int = 4,
        trim_mode: Literal["messages", "tokens"] = "messages",
        trim_limit: int = 6,
        temperature: float = 0.0,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.trim_mode = trim_mode
        self.trim_limit = trim_limit

        self.llm = get_llm(provider=llm_provider, temperature=temperature)
        self.embeddings = get_embeddings(backend=embedding_backend)

        self.pages = []
        self.chunks = []
        self.indexed_files: List[str] = []
        self.vectorstore = None
        self.retriever = None
        self._sessions: Dict[str, InMemoryChatMessageHistory] = {}

        # Task 5: Conversational PDF RAG Prompt with MessagesPlaceholder
        self.rag_prompt = ChatPromptTemplate.from_messages([
            ("system", PDF_RAG_SYSTEM_PROMPT),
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

    def index_pages(self, pages, file_names: Optional[List[str]] = None) -> Tuple[int, int]:
        """Split PDF pages, embed chunks, and store them in FAISS."""
        self.pages = pages
        self.chunks = split_pdf_pages(
            pages,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        self.vectorstore = FAISS.from_documents(self.chunks, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.top_k},
        )
        if file_names is not None:
            self.indexed_files = sorted(set(file_names))
        else:
            self.indexed_files = sorted({
                Path(p.metadata.get("source", "document.pdf")).name for p in pages
            })
        return len(self.pages), len(self.chunks)

    def index_from_directory(self, data_dir: str = "data") -> Tuple[int, int]:
        """Load and index all PDFs inside data_dir."""
        pages = load_pdfs_from_directory(data_dir)
        return self.index_pages(pages)

    def index_from_uploads(self, uploaded_files) -> Tuple[int, int]:
        """Load and index dynamically uploaded PDF files."""
        pages, names = load_pdfs_from_uploads(uploaded_files)
        return self.index_pages(pages, file_names=names)

    def get_session_history(self, session_id: str = "default") -> InMemoryChatMessageHistory:
        """Return or create an InMemoryChatMessageHistory for session_id."""
        if session_id not in self._sessions:
            self._sessions[session_id] = InMemoryChatMessageHistory()
        return self._sessions[session_id]

    def reset_session(self, session_id: str = "default") -> None:
        """Clear stored conversation history for session_id."""
        if session_id in self._sessions:
            self._sessions[session_id].clear()

    def ask(self, question: str, session_id: str = "default") -> dict:
        """Tasks 6–8: Trim history -> rewrite follow-up -> retrieve PDF chunks -> answer -> update memory."""
        if self.retriever is None:
            raise RuntimeError("No PDF documents indexed yet. Index PDFs before asking questions.")

        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("Question cannot be empty.")

        session_history = self.get_session_history(session_id)
        full_messages = list(session_history.messages)
        trimmed_history = trim_chat_history(
            full_messages,
            mode=self.trim_mode,
            max_limit=self.trim_limit,
        )

        # Rewrite follow-up questions using trimmed conversation history for accurate PDF retrieval
        if trimmed_history:
            standalone_query = self.contextualize_chain.invoke({
                "chat_history": trimmed_history,
                "question": cleaned_q,
            }).strip()
        else:
            standalone_query = cleaned_q

        retrieved_docs = self.retriever.invoke(standalone_query)
        context_text, sources = format_pdf_chunks(retrieved_docs)

        # Task 6 Pipeline: Question -> Retriever -> PDF Context -> Prompt + Message History -> LLM -> Answer
        rag_chain = (
            RunnableParallel({
                "context": RunnableLambda(lambda _: context_text),
                "chat_history": RunnableLambda(lambda _: trimmed_history),
                "question": RunnableLambda(lambda q: q),
            })
            | self.answer_chain
        )
        answer = rag_chain.invoke(cleaned_q)

        # Task 7: Persist user & AI messages after every turn
        session_history.add_user_message(cleaned_q)
        session_history.add_ai_message(answer)

        return {
            "question": cleaned_q,
            "standalone_query": standalone_query,
            "answer": answer,
            "sources": sources,
            "history_used": len(trimmed_history),
            "history_trimmed": max(0, len(full_messages) - len(trimmed_history)),
            "history_total": len(session_history.messages),
            "approx_tokens_sent": approximate_token_counter(trimmed_history),
        }


if __name__ == "__main__":
    print("Initializing Conversational PDF Q&A Chatbot...")
    bot = ConversationalPDFChatbot(trim_mode="messages", trim_limit=6)
    n_pages, n_chunks = bot.index_from_directory("data")
    print(f"Ready! Loaded {n_pages} PDF pages -> {n_chunks} chunks across {bot.indexed_files}.")
    print("Type 'reset' to clear chat history or 'quit' to exit.\n")

    while True:
        user_q = input("You: ").strip()
        if user_q.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if user_q.lower() == "reset":
            bot.reset_session("cli")
            print("Conversation history cleared.\n")
            continue
        if not user_q:
            continue

        res = bot.ask(user_q, session_id="cli")
        src_labels = [s["label"] for s in res["sources"]]
        print(f"\nAssistant: {res['answer']}")
        print(
            f"  [Citations: {', '.join(src_labels)} | "
            f"History sent: {res['history_used']} msgs | Trimmed: {res['history_trimmed']}]\n"
        )
