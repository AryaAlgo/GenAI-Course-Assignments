"""PDF Query RAG System using LangChain & DataStax AstraDB (Assignment 37).

Implements:
- Task 2: AstraDB connection & verification using ASTRA_DB_APPLICATION_TOKEN & ASTRA_DB_API_ENDPOINT
- Task 3: PDF ingestion (`PyPDFLoader`) and chunking (`RecursiveCharacterTextSplitter`)
- Task 4: Embedding generation (HuggingFace / OpenAI), AstraDBVectorStore persistence & reconnect verification
- Task 5: End-to-end LCEL RAG pipeline: PDF -> Splitter -> Embeddings -> AstraDB -> Retriever -> LLM -> Answer
- Support for multi-turn session history (`MessagesPlaceholder`) for Streamlit `st.session_state`
"""

import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_astradb import AstraDBVectorStore
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DEFAULT_PDF_PATH = Path(__file__).resolve().parent / "data" / "novatech_ai_architecture_guide.pdf"
DEFAULT_COLLECTION_NAME = os.getenv("ASTRA_DB_COLLECTION", "novatech_pdf_rag_demo")

RAG_SYSTEM_PROMPT = (
    "You are NovaTech's Cloud PDF Q&A Assistant backed by DataStax AstraDB. "
    "Answer the user's question STRICTLY using the Retrieved PDF Context provided below. "
    "Do NOT rely on outside knowledge or fabricate facts.\n"
    "If the answer is not present in the retrieved PDF excerpts, reply clearly with: "
    "\"I'm sorry, that information is not covered in the indexed PDF document.\" "
    "Cite the PDF filename and page number(s) used in your response.\n\n"
    "Retrieved PDF Context:\n{context}"
)


def get_astra_credentials() -> Dict[str, Optional[str]]:
    """Load and validate DataStax AstraDB token, API endpoint, and optional namespace/keyspace."""
    token = os.getenv("ASTRA_DB_APPLICATION_TOKEN", "").strip()
    endpoint = os.getenv("ASTRA_DB_API_ENDPOINT", "").strip()
    namespace = os.getenv("ASTRA_DB_KEYSPACE", "").strip() or None

    if not token or not endpoint:
        raise ValueError(
            "Missing AstraDB credentials. Set ASTRA_DB_APPLICATION_TOKEN and "
            "ASTRA_DB_API_ENDPOINT in your `.env` file (see `.env.example`)."
        )

    return {
        "token": token,
        "api_endpoint": endpoint,
        "namespace": namespace,
    }


def verify_astradb_connection() -> Dict[str, object]:
    """Task 2: Verify live connectivity to DataStax AstraDB using astrapy DataAPIClient."""
    from astrapy import DataAPIClient

    creds = get_astra_credentials()
    client = DataAPIClient(creds["token"])
    db = client.get_database(creds["api_endpoint"], keyspace=creds["namespace"])
    collections = db.list_collection_names()
    return {
        "connected": True,
        "api_endpoint": creds["api_endpoint"],
        "keyspace": creds["namespace"] or "default_keyspace",
        "existing_collections": collections,
    }


def get_embeddings(backend: Optional[str] = None):
    """Task 4: Initialize HuggingFace (local default) or OpenAI embedding model."""
    selected = (backend or os.getenv("EMBEDDING_BACKEND", "huggingface")).strip().lower()

    if selected == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
        )

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=os.getenv("HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )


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


def load_and_split_pdf(
    pdf_path: str | Path = DEFAULT_PDF_PATH,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> Tuple[list, list]:
    """Task 3: Load a PDF file via PyPDFLoader and split into overlapping chunks."""
    path_obj = Path(pdf_path)
    if not path_obj.is_file():
        raise FileNotFoundError(f"PDF file not found: {path_obj}")

    pages = PyPDFLoader(str(path_obj)).load()
    for doc in pages:
        doc.metadata["source"] = path_obj.name

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError(f"No text chunks could be extracted from '{path_obj.name}'.")
    return pages, chunks


def load_and_split_uploaded_pdf(
    uploaded_file,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> Tuple[list, list]:
    """Load and split a Streamlit UploadedFile PDF cleanly while preserving original filename."""
    safe_name = Path(uploaded_file.name).name
    if Path(safe_name).suffix.lower() != ".pdf":
        raise ValueError(f"Unsupported file '{safe_name}'. Please upload a PDF file.")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / safe_name
        tmp_path.write_bytes(uploaded_file.getvalue())
        pages, chunks = load_and_split_pdf(
            tmp_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for doc in pages:
            doc.metadata["source"] = safe_name
        for chunk in chunks:
            chunk.metadata["source"] = safe_name
        return pages, chunks


def connect_astradb_vectorstore(
    embeddings,
    collection_name: Optional[str] = None,
) -> AstraDBVectorStore:
    """Task 2 & 4: Connect LangChain's AstraDBVectorStore to a DataStax AstraDB collection."""
    creds = get_astra_credentials()
    col_name = collection_name or os.getenv("ASTRA_DB_COLLECTION", DEFAULT_COLLECTION_NAME)

    kwargs = {
        "embedding": embeddings,
        "collection_name": col_name,
        "api_endpoint": creds["api_endpoint"],
        "token": creds["token"],
    }
    if creds["namespace"]:
        kwargs["namespace"] = creds["namespace"]

    return AstraDBVectorStore(**kwargs)


def format_pdf_context(docs) -> Tuple[str, List[Dict[str, str]]]:
    """Format retrieved AstraDB Document chunks with filename and 1-indexed page citations."""
    blocks = []
    sources: List[Dict[str, str]] = []
    for idx, doc in enumerate(docs, start=1):
        src = Path(doc.metadata.get("source", "document.pdf")).name
        page = doc.metadata.get("page")
        label = f"{src} — Page {page + 1}" if page is not None else src
        snippet = doc.page_content.strip()
        blocks.append(f"[Excerpt {idx} | {label}]\n{snippet}")
        sources.append({"label": label, "snippet": snippet})
    return "\n\n---\n\n".join(blocks), sources


class AstraDBPDFRAG:
    """Task 5: End-to-end PDF Query RAG pipeline backed by DataStax AstraDB."""

    def __init__(
        self,
        collection_name: Optional[str] = None,
        embedding_backend: Optional[str] = None,
        llm_provider: Optional[str] = None,
        top_k: int = 4,
        temperature: float = 0.0,
    ):
        self.collection_name = collection_name or os.getenv(
            "ASTRA_DB_COLLECTION", DEFAULT_COLLECTION_NAME
        )
        self.embedding_backend = (
            embedding_backend or os.getenv("EMBEDDING_BACKEND", "huggingface")
        ).strip().lower()
        self.llm_provider = (
            llm_provider or os.getenv("LLM_PROVIDER", "openai")
        ).strip().lower()
        self.top_k = top_k

        self.embeddings = get_embeddings(backend=self.embedding_backend)
        self.llm = get_llm(provider=self.llm_provider, temperature=temperature)
        self.vectorstore = connect_astradb_vectorstore(
            embeddings=self.embeddings,
            collection_name=self.collection_name,
        )
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.top_k},
        )

        self.rag_prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{question}"),
        ])
        self.answer_chain = self.rag_prompt | self.llm | StrOutputParser()

    def index_chunks(self, chunks: list, clear_existing: bool = True) -> int:
        """Task 4: Store document chunk embeddings in AstraDB (optionally clearing old chunks first)."""
        if clear_existing:
            self.vectorstore.clear()
        inserted_ids = self.vectorstore.add_documents(chunks)
        return len(inserted_ids)

    def verify_persistence(self, probe_query: str = "PDF chunking and vector indexing", k: int = 2) -> list:
        """Task 4.3: Reconnect with a fresh AstraDBVectorStore instance and verify persisted vectors."""
        fresh_store = connect_astradb_vectorstore(
            embeddings=self.embeddings,
            collection_name=self.collection_name,
        )
        return fresh_store.similarity_search_with_score(probe_query, k=k)

    def ask(
        self,
        question: str,
        chat_history: Optional[List[BaseMessage]] = None,
    ) -> dict:
        """Task 5: Retrieve relevant PDF chunks from AstraDB and generate a grounded LLM answer."""
        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("Question cannot be empty.")

        recent_history = list((chat_history or [])[-8:])
        retrieved_docs = self.retriever.invoke(cleaned_q)
        context_text, sources = format_pdf_context(retrieved_docs)

        rag_chain = (
            RunnableParallel({
                "context": RunnableLambda(lambda _: context_text),
                "chat_history": RunnableLambda(lambda _: recent_history),
                "question": RunnableLambda(lambda q: q),
            })
            | self.answer_chain
        )
        answer = rag_chain.invoke(cleaned_q)

        return {
            "question": cleaned_q,
            "answer": answer.strip(),
            "sources": sources,
            "collection": self.collection_name,
        }


if __name__ == "__main__":
    print("Verifying DataStax AstraDB connection...")
    info = verify_astradb_connection()
    print("Connected:", info)

    rag = AstraDBPDFRAG()
    pages, chunks = load_and_split_pdf()
    inserted = rag.index_chunks(chunks, clear_existing=True)
    print(f"Indexed {len(pages)} PDF pages -> {inserted} chunks into AstraDB collection '{rag.collection_name}'.\n")

    history: List[BaseMessage] = []
    print("Ask questions about the PDF (type 'quit' to exit):")
    while True:
        q = input("\nYou: ").strip()
        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        res = rag.ask(q, chat_history=history)
        print(f"Assistant: {res['answer']}")
        print("Citations:", [s["label"] for s in res["sources"]])
        history.append(HumanMessage(content=q))
        history.append(AIMessage(content=res["answer"]))
