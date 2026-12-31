"""End-to-End Switchable Similarity Search Pipeline (Assignment 22 - Task 10).

Pipeline: Documents -> Splitter -> Embeddings -> Vector Store -> Similarity Search
Supports switchable embedding backends (openai | huggingface | ollama)
and switchable vector stores (faiss | chroma).
"""

import os
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    CSVLoader,
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

os.environ.setdefault("USER_AGENT", "NovaTech-Knowledge-Search/1.0")


def load_documents(source_path="data", web_urls=None):
    """Load local .txt, .csv, .pdf files and optional public web URLs."""
    docs = []

    if source_path and os.path.isdir(source_path):
        loaders = [
            DirectoryLoader(
                source_path,
                glob="**/*.txt",
                loader_cls=TextLoader,
                loader_kwargs={"encoding": "utf-8"},
            ),
            DirectoryLoader(
                source_path,
                glob="**/*.csv",
                loader_cls=CSVLoader,
                loader_kwargs={"encoding": "utf-8"},
            ),
            DirectoryLoader(
                source_path,
                glob="**/*.pdf",
                loader_cls=PyPDFLoader,
            ),
        ]
        for loader in loaders:
            docs.extend(loader.load())
    elif source_path and os.path.isfile(source_path):
        ext = Path(source_path).suffix.lower()
        if ext == ".txt":
            docs.extend(TextLoader(source_path, encoding="utf-8").load())
        elif ext == ".csv":
            docs.extend(CSVLoader(file_path=source_path, encoding="utf-8").load())
        elif ext == ".pdf":
            docs.extend(PyPDFLoader(source_path).load())
        else:
            raise ValueError(f"Unsupported file type: {ext}")

    if web_urls:
        if isinstance(web_urls, str):
            web_urls = [web_urls]
        web_docs = WebBaseLoader(web_paths=tuple(web_urls)).load()
        for doc in web_docs:
            doc.page_content = re.sub(r"\s+", " ", doc.page_content).strip()
        docs.extend(web_docs)

    return docs


def split_documents(docs, chunk_size=400, chunk_overlap=80):
    """Split loaded documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def get_embedding_model(backend="huggingface", model_name=None):
    """Return a LangChain embedding model for the requested backend."""
    backend = backend.strip().lower()

    if backend == "openai":
        return OpenAIEmbeddings(model=model_name or "text-embedding-3-small")
    if backend in ("huggingface", "hf"):
        return HuggingFaceEmbeddings(
            model_name=model_name or "sentence-transformers/all-MiniLM-L6-v2"
        )
    if backend == "ollama":
        return OllamaEmbeddings(model=model_name or "nomic-embed-text")

    raise ValueError(
        f"Unsupported embedding backend '{backend}'. Choose from: openai, huggingface, ollama."
    )


def build_vector_store(
    chunks,
    embedding_model,
    store_type="faiss",
    persist_dir=None,
    collection_name="novatech_knowledge",
):
    """Index chunks into either FAISS or ChromaDB and persist to disk if requested."""
    store_type = store_type.strip().lower()

    if store_type == "faiss":
        vectorstore = FAISS.from_documents(chunks, embedding_model)
        if persist_dir:
            vectorstore.save_local(persist_dir)
        return vectorstore

    if store_type in ("chroma", "chromadb"):
        kwargs = {
            "documents": chunks,
            "embedding": embedding_model,
            "collection_name": collection_name,
        }
        if persist_dir:
            kwargs["persist_directory"] = persist_dir
        return Chroma.from_documents(**kwargs)

    raise ValueError(
        f"Unsupported vector store '{store_type}'. Choose from: faiss, chroma."
    )


class KnowledgeSearchPipeline:
    """Reusable end-to-end pipeline: Documents -> Splitter -> Embeddings -> Vector Store -> Search."""

    def __init__(
        self,
        embedding_backend="huggingface",
        vector_store_type="faiss",
        embedding_model_name=None,
        chunk_size=400,
        chunk_overlap=80,
        persist_dir=None,
        collection_name="novatech_knowledge",
    ):
        self.embedding_backend = embedding_backend
        self.vector_store_type = vector_store_type
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        self.embedding_model = get_embedding_model(
            backend=embedding_backend,
            model_name=embedding_model_name,
        )
        self.chunks = []
        self.vectorstore = None

    def ingest(self, source_path="data", web_urls=None):
        """Load, split, embed, and store documents."""
        docs = load_documents(source_path=source_path, web_urls=web_urls)
        self.chunks = split_documents(
            docs,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        self.vectorstore = build_vector_store(
            chunks=self.chunks,
            embedding_model=self.embedding_model,
            store_type=self.vector_store_type,
            persist_dir=self.persist_dir,
            collection_name=self.collection_name,
        )
        return len(self.chunks)

    def search(self, query, top_k=3):
        """Retrieve the top_k most semantically similar chunks for a query."""
        if self.vectorstore is None:
            raise RuntimeError("Pipeline has not ingested any documents yet. Call .ingest() first.")
        return self.vectorstore.similarity_search_with_score(query, k=top_k)


if __name__ == "__main__":
    # Quick CLI smoke demo using local Hugging Face embeddings + FAISS
    pipeline = KnowledgeSearchPipeline(
        embedding_backend="huggingface",
        vector_store_type="faiss",
        persist_dir="faiss_pipeline_index",
    )
    num_chunks = pipeline.ingest(source_path="data")
    print(f"Indexed {num_chunks} chunks into {pipeline.vector_store_type.upper()} ({pipeline.embedding_backend}).")

    sample_query = "What is the annual learning stipend for engineers?"
    results = pipeline.search(sample_query, top_k=3)
    print(f"\nQuery: {sample_query}")
    for rank, (doc, score) in enumerate(results, start=1):
        print(f"  {rank}. [score={score:.4f} | source={doc.metadata.get('source')}]")
        print(f"     {doc.page_content[:160].replace(chr(10), ' ')}...")
